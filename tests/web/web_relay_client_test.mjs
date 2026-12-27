import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import vm from "node:vm";

const source = (name) => readFile(new URL("../../web/" + name, import.meta.url), "utf8");
const clientSource = await source("relay-client.js");
const workerSource = await source("relay-worker.js");
const kickoff = { sessionId: 7, revision: 0, history: "", side: 0, firstTurn: true };

function harness(protocol = "https:") {
  const workers = [];
  const timers = new Set();
  class Worker {
    messages = [];
    terminated = false;
    constructor(url) {
      assert.equal(url, "relay-worker.js");
      workers.push(this);
    }
    send(data) { this.onmessage({ data }); }
    postMessage(data) { this.messages.push(data); }
    terminate() { this.terminated = true; }
  }
  const window = {
    Worker,
    location: { protocol },
    setTimeout(callback, ms) {
      const handle = { callback, ms };
      timers.add(handle);
      return handle;
    },
    clearTimeout(handle) { timers.delete(handle); },
  };
  vm.runInNewContext(clientSource, { window });
  return { window, workers, timers, create: window.PaperSoccerRelay.create };
}

test("ordinary play has no Relay worker until requested, then one worker handles several turns", async () => {
  const app = harness();
  assert.equal(app.workers.length, 0);
  const client = app.create();
  const [worker] = app.workers;
  const first = client.decide({ ...kickoff, work: 1, budgetMs: 1 });
  await setImmediate();
  assert.equal(worker.messages.length, 0);
  worker.send({ type: "ready", memoryBytes: 83886080, initMs: 8 });
  assert.equal((await client.ready).memoryBytes, 83886080);
  await setImmediate();
  const [request] = worker.messages;
  assert.deepEqual({ ...request }, { ...kickoff, type: "decide", requestId: 1 });
  await assert.rejects(client.decide(kickoff), { code: "relay_busy" });
  const reply = { ...request, type: "move", directions: "6", book: true, budgetMs: 0 };
  worker.send(reply);
  assert.equal((await first).directions, "6");
  assert.equal(app.timers.size, 0);

  const next = client.decide({ ...kickoff, history: "6747", revision: 4, firstTurn: false });
  await setImmediate();
  worker.send(reply);
  const second = worker.messages[1];
  worker.send({ ...second, type: "move", directions: "21", book: true });
  const result = await next;
  assert.equal(result.sessionId, 7);
  assert.equal(result.revision, 4);
  assert.equal(result.directions, "21");
  assert.equal(app.workers.length, 1);
  client.dispose();
  assert.ok(worker.terminated);
});

test("disposal interrupts startup or search, rejects outstanding work and ignores late replies", async () => {
  for (const loading of [true, false]) {
    const app = harness();
    const client = app.create();
    const [worker] = app.workers;
    const late = worker.onmessage;
    if (!loading) worker.send({ type: "ready" });
    const pending = loading ? client.ready : client.decide(kickoff);
    await setImmediate();
    client.dispose();
    client.dispose();
    await assert.rejects(pending, { name: "AbortError", code: "relay_disposed" });
    late({ data: { type: "ready" } });
    late({ data: { type: "move", ...kickoff, requestId: 1, directions: "6" } });
    await assert.rejects(client.decide(kickoff), { code: "relay_disposed" });
    assert.ok(worker.terminated);
    assert.equal(app.timers.size, 0);
  }
});

test("direct files and unavailable workers reject readiness without a main-thread fallback", async () => {
  const file = harness("file:");
  await assert.rejects(file.create().ready, (error) =>
    error.code === "relay_local_file" && error.message.includes("hosted game"));
  assert.equal(file.workers.length, 0);
  const blocked = harness();
  blocked.window.Worker = class {
    constructor() { throw new Error("blocked"); }
  };
  await assert.rejects(blocked.create().ready, { code: "relay_unavailable" });
  assert.equal(blocked.timers.size, 0);
});

test("startup and decision watchdogs release a stuck worker", async () => {
  for (const loading of [true, false]) {
    const app = harness();
    const client = app.create();
    const [worker] = app.workers;
    if (!loading) worker.send({ type: "ready" });
    const pending = loading ? client.ready : client.decide(kickoff);
    await setImmediate();
    assert.equal(app.timers.size, 1);
    const [deadline] = app.timers;
    assert.equal(deadline.ms, loading ? 10000 : 3000);
    deadline.callback();
    await assert.rejects(pending, {
      code: loading ? "relay_load_timeout" : "relay_decision_timeout",
    });
    assert.equal(app.timers.size, 0);
    assert.ok(worker.terminated);
  }
});

test("invalid inputs and mismatched or malformed replies never become a move", async () => {
  for (const invalid of [{ revision: 1 }, { sessionId: 8 }, { directions: "" },
    { directions: "2\0" }, { directions: "8" }, { directions: "4".repeat(317) }]) {
    const app = harness();
    const client = app.create();
    const [worker] = app.workers;
    worker.send({ type: "ready" });
    for (const patch of [{ side: 2 }, { firstTurn: 1 }, { revision: -1 }, { history: "0/2" }]) {
      await assert.rejects(client.decide({ ...kickoff, ...patch }), { code: "relay_request" });
    }
    assert.equal(worker.messages.length, 0);
    const pending = client.decide(kickoff);
    await setImmediate();
    worker.send({ ...worker.messages[0], type: "move", directions: "6", ...invalid });
    await assert.rejects(pending, { code: "relay_response" });
    assert.ok(worker.terminated);
  }
});

test("startup error, worker crash and unreadable messages all reject and release resources", async () => {
  for (const failure of ["load", "error", "messageerror"]) {
    const app = harness();
    const client = app.create();
    const [worker] = app.workers;
    if (failure === "load") {
      worker.send({ type: "error", code: "relay_memory", message: "Insufficient memory" });
      await assert.rejects(client.ready, { code: "relay_memory" });
    } else {
      worker.send({ type: "ready" });
      const pending = client.decide(kickoff);
      await setImmediate();
      worker["on" + failure]({});
      await assert.rejects(pending, { code: "relay_worker" });
    }
    assert.equal(app.timers.size, 0);
    assert.ok(worker.terminated);
  }
});

function workerWith(factory) {
  const messages = [];
  const self = {
    importScripts(url) {
      assert.equal(url, "papersoccer-relay-wasm.js");
      if (!factory) throw new Error("network error");
      self.createPaperSoccerRelayModule = factory;
    },
    postMessage(message) { messages.push(message); },
  };
  vm.runInNewContext(workerSource, { self, performance });
  return { self, messages };
}

test("worker reports failed downloads, initialization and memory exhaustion once", async () => {
  for (const [factory, code] of [
    [null, "relay_load"],
    [async () => { throw new Error("unsupported Wasm"); }, "relay_load"],
    [async ({ onAbort }) => { onAbort("out of memory"); throw new Error("abort"); }, "relay_memory"],
  ]) {
    const { messages } = workerWith(factory);
    await setImmediate();
    assert.equal(messages.length, 1);
    assert.equal(messages[0].code, code);
  }
});

test("worker initializes the actual module once, preserves request IDs and handles a book sequence", async () => {
  const create = (await import("../../web/papersoccer-relay-wasm.js")).default;
  const engine = await create();
  const calls = [];
  const { self, messages } = workerWith(async () => ({
    ccall(name, ...args) {
      calls.push(name);
      return engine.ccall(name, ...args);
    },
  }));
  await setImmediate();
  assert.equal(messages.shift().type, "ready");
  for (const [history, directions] of [["", "6"], ["67", "4"], ["6747", "21"]]) {
    const requestId = history.length + 1;
    self.onmessage({ data: {
      ...kickoff, type: "decide", requestId, revision: history.length, history,
      firstTurn: !history,
    } });
    const reply = messages.shift();
    assert.equal(reply.type, "move");
    assert.equal(reply.requestId, requestId);
    assert.equal(reply.sessionId, kickoff.sessionId);
    assert.equal(reply.revision, history.length);
    assert.equal(reply.directions, directions);
    assert.equal(reply.book, true);
    assert.equal(reply.budgetMs, 0);
    assert.ok(reply.elapsedMs >= 0);
  }
  assert.equal(calls.filter((name) => name === "ps_relay_init").length, 1);
});
