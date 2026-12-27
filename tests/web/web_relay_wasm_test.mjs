import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import createRelay from "../../web/papersoccer-relay-wasm.js";

const release = new URL("../../bots/relay/", import.meta.url);
const source = await readFile(new URL("submission.cpp", release), "ascii");
const descriptor = JSON.parse(await readFile(new URL("submission.json", release), "utf8"));
const parityModule = process.env.PAPERSOCCER_RELAY_PARITY_MODULE;
const args = ["string", "number", "number"];

function decide(module, history, side, firstTurn) {
  return JSON.parse(module.ccall("ps_relay_decide", "string", args, [
    history, side, Number(firstTurn),
  ]));
}

// Count handovers rather than edges, using the public pitch geometry.
function turns(history) {
  const dx = [0, 1, 1, 1, 0, -1, -1, -1];
  const dy = [-1, -1, 0, 1, 1, 1, 0, -1];
  let x = 4;
  let y = 6;
  let count = 0;
  const marked = new Set([9 * y + x]);
  for (const d of history) {
    x += dx[d];
    y += dy[d];
    const wall = x === 0 || x === 8 || ((y === 1 || y === 11) && x !== 4);
    if (!wall && !marked.has(9 * y + x)) ++count;
    marked.add(9 * y + x);
  }
  return count;
}

const module = await createRelay();

test("the competition module initializes once and reproduces all 70 opening responses", () => {
  assert.equal(createHash("sha256").update(source).digest("hex"), descriptor.source_sha256);
  assert.equal(module._ps_relay_test_decide, undefined);
  assert.match(decide(module, "", 0, true).error, /load/);
  module.ccall("ps_relay_init", null, [], []);
  module.ccall("ps_relay_init", null, [], []);
  const book = source.slice(source.indexOf("std::string opening("), source.indexOf("std::string decide("));
  const positions = [...book.matchAll(/,([0-7]*)=([0-7]+)/g)];
  assert.equal(new Set(positions.map((entry) => entry[1])).size, 70);
  for (const [, history, directions] of positions) {
    const n = turns(history);
    assert.deepEqual(decide(module, history, n % 2, n < 2), {
      directions, book: true, budgetMs: 0, leaves: 0, expansions: 0,
    }, history);
  }
});

test("rejects malformed, terminal, unfinished and wrong-seat histories without corrupting the board", () => {
  for (const request of [
    ["8", 1, true], ["0".repeat(317), 0, false], ["04", 0, false],
    ["000000", 0, false], ["67472", 0, false], ["6", 0, true],
    ["", 0, false], ["", 2, true], ["6747", 0, true],
  ]) {
    assert.match(decide(module, ...request).error, /legal history/);
  }
  assert.equal(decide(module, "6747", 0, false).directions, "21");
});

test("the first and later competition clocks cover a complete turn, including rebounds", () => {
  for (const [history, side, firstTurn, budget] of [
    ["1", 1, true, 775], ["0244660002", 0, false, 160],
  ]) {
    const start = performance.now();
    const result = decide(module, history, side, firstTurn);
    const elapsed = performance.now() - start;
    assert.match(result.directions, /^[0-7]+$/);
    assert.equal(result.book, false);
    assert.equal(result.budgetMs, budget);
    assert.ok(result.leaves > 0 && result.expansions > 0);
    // Both positions have plentiful play. A fast host may fill Relay's
    // finite search arena even before the deadline.
    assert.ok(elapsed >= budget - 10 || result.leaves > 1_000_000);
  }
  // The earlier search counters must not leak into a book hit.
  assert.deepEqual(decide(module, "", 0, true), {
    directions: "6", book: true, budgetMs: 0, leaves: 0, expansions: 0,
  });
});

// The Emscripten CTest target supplies this build-only module. The ordinary
// downloadable module deliberately has no public work or clock override.
test("decoded model and all 24 fixed-work decisions agree with the native contest source",
  { skip: !parityModule && "Requires the Emscripten parity target" }, async () => {
    const cases = await readFile(new URL("tests/parity.cpp", release), "utf8");
    const fixture = cases.split("constexpr std::string_view positions[] = {")[1].split("};")[0];
    const histories = [...fixture.matchAll(/"([0-7]+)"/g)].map((match) => match[1]);
    assert.equal(histories.length, 12);
    const directory = await mkdtemp(path.join(tmpdir(), "relay-native-"));
    try {
      const reference = path.join(directory, "reference");
      const cpp = fileURLToPath(new URL("fixtures/relay_reference.cpp", import.meta.url));
      execFileSync(process.env.PAPERSOCCER_HOST_CXX || "c++",
        ["-std=c++20", "-O2", "-ffp-contract=off", cpp, "-o", reference]);
      const [weights, ...expected] = execFileSync(reference, [], {
        input: histories.join("\n") + "\n", encoding: "utf8",
      }).trim().split("\n");
      assert.equal(expected.length, 24);
      const factory = (await import(pathToFileURL(parityModule))).default;
      const engine = await factory();
      engine.ccall("ps_relay_init", null, [], []);
      assert.equal(engine.ccall("ps_relay_test_weights", "string", [], []), weights);
      function fixed(history, side, work, resume = false) {
        return JSON.parse(engine.ccall("ps_relay_test_decide", "string",
          [...args, "number", "number"],
          [history, side, Number(turns(history) < 2), work, Number(resume)]));
      }
      for (const row of expected) {
        const [history, side, work, answer, leaves, expansions, closed, value] = row.split(" ");
        const actual = fixed(history, +side, +work);
        assert.equal(actual.directions, answer, row);
        assert.equal(actual.leaves, +leaves, row);
        assert.equal(actual.expansions, +expansions, row);
        assert.equal(actual.closed, closed === "1", row);
        assert.ok(Math.abs(actual.value - Number(value)) < 1e-5, row);
      }
      // After 1/1, the search already investigated the opponent's 7.
      // A one-expansion continuation inherits those visits only when
      // this same worker keeps the tree across its two decisions.
      assert.equal(fixed("1", 1, 8192).directions, "1");
      const resumed = fixed("117", 1, 1, true);
      const restarted = fixed("117", 1, 1);
      assert.equal(resumed.expansions, 1);
      assert.equal(restarted.visits, 1);
      assert.ok(resumed.visits > restarted.visits);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });
