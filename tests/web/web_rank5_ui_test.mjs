import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const calls = [];
globalThis.createPaperSoccerModule = async function () {
  return {
    ccall(name, returnType, argumentTypes, argumentsList) {
      calls.push({ name, returnType, argumentTypes, argumentsList });
      if (name === "ps_start_game" || name === "ps_start_bot_replay") {
        return 1;
      }
      if (name === "ps_snapshot_json") {
        return JSON.stringify({ schema: "papersoccer.web-session.v1" });
      }
      if (name === "ps_bot_replay_snapshot_json") {
        return JSON.stringify({ schema: "papersoccer.bot-replay-session.v1" });
      }
      throw new Error("Unexpected mock C ABI call: " + name);
    },
  };
};

await import("../../web/game-engine.js");

const { BotKind, Player, ready } = globalThis.PaperSoccer;
const gameEngine = await ready;

function lastCall(name) {
  return calls.findLast((call) => call.name === name);
}

test("Rank5Derived maps to C ABI kind 4 with fixed deterministic work", () => {
  assert.equal(BotKind.Rank5Derived, "rank5Derived");

  gameEngine.startGame(
    "18446744073709551615",
    Player.Two,
    BotKind.Rank5Derived,
    1,
  );
  assert.deepEqual(
    lastCall("ps_start_game").argumentsList,
    ["0", 2, 4, 50000],
  );

  gameEngine.startBotReplay(
    { kind: BotKind.Rank5Derived },
    { kind: BotKind.Rank5Derived, seed: "999", iterations: 7 },
    0,
  );
  assert.deepEqual(
    lastCall("ps_start_bot_replay").argumentsList,
    ["0", 4, 50000, "0", 4, 50000, 0],
  );
});

test("the former Rank5 and Expert profiles share a descriptive selector", async () => {
  await import("../../web/opponents.js");
  const { resolveKind, displayName } = globalThis.PaperSoccerOpponents;
  const html = await readFile(new URL("../../web/index.html", import.meta.url), "utf8");
  assert.doesNotMatch(html, /Rank5DerivedBot|DeepTurnSearchBot/);
  assert.match(html, /name="difficulty" value="fast" checked/);
  assert.match(html, /name="difficulty" value="expert"/);
  assert.equal(resolveKind("rank5Derived", "standard", "fast", false), "rank5Derived");
  assert.equal(resolveKind("rank5Derived", "standard", "expert", true), "deepTurnSearch");
  assert.equal(displayName("Rank5DerivedBot"), "Full-Turn Alpha-Beta · Fast");
  assert.equal(displayName("DeepTurnSearchBot"), "Full-Turn Alpha-Beta · Expert");
  for (const prefix of ["replayOne", "replayTwo"]) {
    assert.ok(html.includes('id="' + prefix + 'Level"'));
  }
});

test("fixed profiles hide seed controls and keep per-edge diagnostics", async () => {
  const source = await readFile(new URL("../../web/app.js", import.meta.url), "utf8");
  assert.match(source, /botSeedField\.hidden = playUsesFixedProfile/);
  assert.match(source, /replayOneSeedField\.hidden = playerOneUsesFixedProfile/);
  assert.match(source, /replayTwoSeedField\.hidden = playerTwoUsesFixedProfile/);
  assert.match(source, /advancedSettings\.hidden = playUsesFixedProfile/);
  assert.match(source, /search\.searchType === "rank5Derived"/);
  assert.match(source, /search\.currentEdgeIndex \+ 1/);
});
