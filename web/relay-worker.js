(function (worker) {
  "use strict";

  let engine;
  let failed = false;

  function fail(error) {
    if (failed) return;
    failed = true;
    const memory = error instanceof RangeError ||
      /memory|allocation|out of bounds|oom/i.test(String(error));
    const code = memory ? "relay_memory" : engine ? "relay_search" : "relay_load";
    const message = memory
      ? "Relay could not allocate enough memory. Close other tabs and retry or choose another opponent."
      : engine ? "Relay could not complete its turn. Please retry."
        : "Relay could not load its game engine. Retry or choose another opponent.";
    worker.postMessage({ type: "error", code, message });
  }

  worker.onmessage = ({ data }) => {
    if (failed) return;
    if (!engine || data?.type !== "decide" || typeof data.history !== "string" ||
        data.history.length > 316 || /[^0-7]/.test(data.history) ||
        (data.side !== 0 && data.side !== 1) || typeof data.firstTurn !== "boolean") {
      fail(new Error("Invalid Relay request"));
      return;
    }
    try {
      const start = performance.now();
      const move = JSON.parse(engine.ccall("ps_relay_decide", "string",
        ["string", "number", "number"], [data.history, data.side, Number(data.firstTurn)]));
      const elapsedMs = performance.now() - start;
      if (move.error) {
        worker.postMessage({ type: "error", code: "relay_request", message: move.error });
        return;
      }
      worker.postMessage({
        type: "move", requestId: data.requestId, sessionId: data.sessionId,
        revision: data.revision, ...move, elapsedMs,
        memoryBytes: engine.ccall("ps_relay_memory_bytes", "number", [], []),
      });
    } catch (error) {
      fail(error);
    }
  };

  async function load() {
    const start = performance.now();
    worker.importScripts("papersoccer-relay-wasm.js");
    const module = await worker.createPaperSoccerRelayModule({ onAbort: fail });
    module.ccall("ps_relay_init", null, [], []);
    const memoryBytes = module.ccall("ps_relay_memory_bytes", "number", [], []);
    if (failed) return;
    engine = module;
    worker.postMessage({ type: "ready", memoryBytes, initMs: performance.now() - start });
  }

  load().catch(fail);
})(self);
