(function (root) {
  "use strict";

  // These are failure watchdogs. Only Relay's own clock controls search.
  const LOAD_TIMEOUT_MS = 10000;
  const DECISION_TIMEOUT_MS = 3000;

  function failure(code, message) {
    return Object.assign(new Error(message), { code });
  }

  function create() {
    let worker;
    let timer;
    let closed;
    let pending;
    let nextId = 0;
    let resolveReady;
    let rejectReady;
    const ready = new Promise((resolve, reject) => {
      resolveReady = resolve;
      rejectReady = reject;
    });

    function stop(error) {
      if (closed) return;
      closed = error;
      root.clearTimeout(timer);
      if (worker) {
        worker.onmessage = worker.onerror = worker.onmessageerror = null;
        worker.terminate();
        worker = null;
      }
      rejectReady(error);
      if (pending) {
        pending.reject(error);
        pending = null;
      }
    }

    function receive({ data }) {
      if (closed) return;
      if (data?.type === "error") {
        stop(failure(data.code, data.message));
        return;
      }
      if (data?.type === "ready" && resolveReady) {
        root.clearTimeout(timer);
        resolveReady({ memoryBytes: data.memoryBytes, initMs: data.initMs });
        resolveReady = null;
        return;
      }
      // Old messages must never settle the next decision, even if an undo
      // has taken the board back to the same sequence of directions.
      if (!pending || data?.requestId !== pending.id) return;
      const { sessionId, revision } = pending;
      if (data.type !== "move" || data.sessionId !== sessionId || data.revision !== revision ||
          typeof data.directions !== "string" || !data.directions.length ||
          data.directions.length > 316 || /[^0-7]/.test(data.directions)) {
        stop(failure("relay_response", "Relay returned an invalid response."));
        return;
      }
      root.clearTimeout(timer);
      pending.resolve({
        sessionId, revision, directions: data.directions, book: data.book,
        budgetMs: data.budgetMs, leaves: data.leaves, expansions: data.expansions,
        elapsedMs: data.elapsedMs, memoryBytes: data.memoryBytes,
      });
      pending = null;
    }

    async function decide({ sessionId, revision, side, history, firstTurn }) {
      if (closed) throw closed;
      if (!Number.isSafeInteger(sessionId) || sessionId < 0 ||
          !Number.isSafeInteger(revision) || revision < 0 ||
          (side !== 0 && side !== 1) || typeof firstTurn !== "boolean" ||
          typeof history !== "string" || history.length > 316 || /[^0-7]/.test(history)) {
        throw failure("relay_request", "Invalid Relay turn request.");
      }
      await ready;
      if (closed) throw closed;
      if (pending) throw failure("relay_busy", "Relay is already thinking.");
      return new Promise((resolve, reject) => {
        pending = { id: ++nextId, sessionId, revision, resolve, reject };
        timer = root.setTimeout(() => {
          stop(failure("relay_decision_timeout", "Relay stopped responding. Please retry."));
        }, DECISION_TIMEOUT_MS);
        try {
          worker.postMessage({
            type: "decide", requestId: pending.id, sessionId, revision, side, history, firstTurn,
          });
        } catch {
          stop(failure("relay_worker", "Could not send this turn to Relay."));
        }
      });
    }

    function dispose() {
      // Termination interrupts a synchronous Wasm call. A cancel message
      // alone would have to wait until the search returned to the event loop.
      stop(Object.assign(failure("relay_disposed", "Relay was stopped."), { name: "AbortError" }));
    }

    const client = Object.freeze({ ready, decide, dispose });
    if (root.location?.protocol === "file:") {
      stop(failure("relay_local_file",
        "Relay needs a web worker. Open the hosted game or serve this folder over HTTP to play Relay."));
      return client;
    }
    try {
      worker = new root.Worker("relay-worker.js");
      worker.onmessage = receive;
      worker.onerror = (event) => {
        event.preventDefault?.();
        stop(failure("relay_worker", "Relay's background worker failed. Retry or choose another opponent."));
      };
      worker.onmessageerror = () => {
        stop(failure("relay_worker", "Could not read the response from Relay."));
      };
      timer = root.setTimeout(() => {
        stop(failure("relay_load_timeout", "Relay took too long to load. Retry or choose another opponent."));
      }, LOAD_TIMEOUT_MS);
    } catch {
      stop(failure("relay_unavailable", "This browser could not start Relay's background worker."));
    }
    return client;
  }

  root.PaperSoccerRelay = Object.freeze({ create });
})(typeof window !== "undefined" ? window : globalThis);
