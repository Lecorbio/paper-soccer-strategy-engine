import assert from "node:assert/strict";
import test from "node:test";
import { captureJsonDownload, loadDemo, runBrowserSmoke } from "./browser_smoke.mjs";

// Keep Chrome's real Worker, Wasm module and decisions. Capture one genuine
// response so we can deliver it after an undo without racing the CPU.
function observeRelay() {
  const trace = globalThis.__relayTrace = {
    requests: [], responses: [], terminated: 0, holdNext: false,
  };
  globalThis.Worker = class extends Worker {
    constructor(url, options) {
      super(url, options);
      this.isRelay = new URL(url, location.href).pathname.endsWith("/relay-worker.js");
      if (!this.isRelay) return;
      this.addEventListener("message", (event) => {
        if (event.data.type !== "move") return;
        const { directions, budgetMs, book } = event.data;
        trace.responses.push({ directions, budgetMs, book });
        if (trace.holdNext) {
          trace.holdNext = false;
          event.stopImmediatePropagation();
          const receive = this.onmessage;
          trace.deliver = () => receive.call(this, event);
        }
      }, { capture: true });
    }

    postMessage(data, ...args) {
      if (this.isRelay && data.type === "decide") {
        const { side, history, firstTurn } = data;
        trace.requests.push({ side, history, firstTurn });
      }
      return super.postMessage(data, ...args);
    }

    terminate() {
      if (this.isRelay) trace.terminated += 1;
      super.terminate();
    }
  };
}

const snapshot = (page) => page.evaluate("PaperSoccer.ready.then(engine => engine.snapshot())");
const roster = (page) => page.evaluate(
  "Array.from(document.querySelectorAll('#opponentList input'), input => input.value).sort()",
);

async function waitForHuman(page, count) {
  const result = await page.waitFor(
    "document.querySelector('#setupError').textContent || " +
    "(document.querySelector('#statusLabel').textContent === 'Game stopped' && " +
    "document.querySelector('#moveLabel').textContent) || " +
    "(document.querySelectorAll('#moveList .move-row').length === " + count +
    " && document.querySelectorAll('#boardTargets button').length > 0)",
    "Expected legal human moves after " + count + " edges.", 15000,
  );
  assert.equal(result, true);
  return snapshot(page);
}

// Hit the visible pitch, including its CSS stacking and pointer behavior.
async function clickBoard(page, destination) {
  const selector = '#boardTargets [data-point="' + destination + '"]';
  const point = await page.evaluate(`(() => {
    const target = document.querySelector(${JSON.stringify(selector)});
    target.scrollIntoView({ block: "center", behavior: "instant" });
    const rect = target.getBoundingClientRect();
    const x = rect.x + rect.width / 2;
    const y = rect.y + rect.height / 2;
    if (document.elementFromPoint(x, y) !== target) throw new Error("Blocked board target");
    return { x, y };
  })()`);
  for (const type of ["mousePressed", "mouseReleased"]) {
    await page.send("Input.dispatchMouseEvent", { type, ...point, button: "left", clickCount: 1 });
    if (type === "mousePressed") {
      // A late layout notification must not replace the target under the pointer.
      await page.evaluate("window.dispatchEvent(new Event('resize')); true");
    }
  }
}

async function checkSetup(page) {
  assert.deepEqual(await roster(page),
    ["alphaBeta", "jacekInspired", "mcts", "random", "rank5Derived"]);
  assert.equal(await page.evaluate("document.querySelector('#rulesStamp').textContent"), "Standard");
  assert.equal(await page.evaluate("document.querySelector('#opponentList :checked').value"), "random");
  await page.click("#newGameButton");
  await waitForHuman(page, 0);
  await clickBoard(page, "3,6");
  await waitForHuman(page, 2);
  await checkPauseAfterUndo(page);
  await page.click("#changeSettingsButton");
  await page.click("input[name=opponent][value=rank5Derived]");
  assert.equal(await page.evaluate("document.querySelector('#difficultyField').hidden"), false);
  for (const [level, kind, nodes] of [
    ["fast", "Rank5DerivedBot", 50000], ["expert", "DeepTurnSearchBot", 400000],
  ]) {
    await page.click("input[name=difficulty][value=" + level + "]");
    await page.click("#newGameButton");
    const game = await waitForHuman(page, 0);
    assert.equal(game.replay.schema, "papersoccer.replay.v2");
    assert.equal(game.replay.players.two.kind, kind);
    assert.equal(game.replay.players.two.maxNodes, nodes);
    assert.match(await page.evaluate("document.querySelector('#matchHeading').textContent"),
      new RegExp(level, "i"));
    await page.click("#changeSettingsButton");
  }

  await page.click("input[name=rules][value=codingame]");
  assert.deepEqual(await roster(page), ["alphaBeta", "mcts", "random", "relay"]);
  assert.equal(await page.evaluate("document.querySelector('#rulesStamp').textContent"), "CodinGame");
  assert.equal(await page.evaluate("document.querySelector('#opponentList :checked').value"), "relay");
  assert.equal(await page.evaluate("document.querySelector('#difficultyField').hidden"), true);
  assert.equal(await page.evaluate("document.querySelector('#advancedSettings').hidden"), true);
  assert.match(await page.evaluate("document.querySelector('#relayNote').innerText"), /775 ms.*160 ms/s);

  // A stale Standard selection must not start a match, even if submitted
  // directly through the form after its matching option disappeared.
  const paused = await snapshot(page);
  const rejection = await page.evaluate(() => {
    const selected = document.querySelector("#opponentList :checked");
    const previous = selected.value;
    selected.value = "jacekInspired";
    document.querySelector("#gameSetup").requestSubmit();
    selected.value = previous;
    return document.querySelector("#setupError").textContent;
  });
  assert.match(rejection, /choose an opponent/i);
  assert.deepEqual(await snapshot(page), paused);
  await page.click("input[name=order][value=two]");
  return paused;
}

async function checkPauseAfterUndo(page) {
  await page.click("#undoMoveButton");
  const paused = await snapshot(page);
  assert.equal(paused.replay.moves.length, 1);
  assert.equal(paused.state.toMove, "two");
  assert.equal(await page.evaluate("document.querySelector('#resumeBotButton').hidden"), false);
  const requests = await page.evaluate("__relayTrace.requests.length");
  await page.click("#changeSettingsButton");
  await page.click("input[name=order][value=two]");
  await page.click("#returnToMatch");
  assert.equal(await page.evaluate("document.querySelector('#resumeBotButton').hidden"), false,
    "Back to game must leave the undone bot turn paused.");
  assert.deepEqual(await snapshot(page), paused);
  assert.equal(await page.evaluate("__relayTrace.requests.length"), requests);
  await page.click("#resumeBotButton");
  await waitForHuman(page, 2);
}

async function checkLocalRecovery(page, paused) {
  for (let attempt = 0; attempt < 2; attempt += 1) {
    await page.click("#newGameButton");
    await page.waitFor(
      "!document.querySelector('#hostedGameLink').hidden && " +
      "document.querySelector('#newGameButton').textContent === 'Retry'",
      "A local file should explain how to open the hosted game and allow retry.", 5000,
    );
    assert.match(await page.evaluate("document.querySelector('#setupError').textContent"),
      /web worker|hosted game|HTTP/i);
    assert.deepEqual(await snapshot(page), paused);
    assert.equal(await page.evaluate("document.querySelector('#opponentList :checked').value"), "relay");
    assert.equal(await page.evaluate("document.querySelector('#setupFields').disabled"), false);
  }
  await page.click("#returnToMatch");
  assert.deepEqual(await waitForHuman(page, 0), paused);
  assert.equal(await page.evaluate("document.querySelector('#rulesStamp').textContent"), "Standard");
  await page.click("#changeSettingsButton");
  await page.click("input[name=rules][value=codingame]");
  await page.click("input[name=opponent][value=alphaBeta]");
  await page.click("input[name=order][value=one]");
  await page.click("#newGameButton");
  const alternate = await waitForHuman(page, 0);
  assert.equal(alternate.replay.schema, "papersoccer.replay.v3");
  assert.equal(alternate.replay.players.two.kind, "AlphaBetaBot");
  assert.equal(await page.evaluate("document.querySelector('#hostedGameLink').hidden"), true);
}

async function checkRelayOpening(page, paused) {
  // Cancel in the same event loop turn, before even a cached worker can load.
  assert.equal(await page.evaluate(() => {
    document.querySelector("#newGameButton").click();
    const cancel = document.querySelector("#cancelLoadButton");
    const loading = !cancel.hidden && document.querySelector("#setupFields").disabled;
    cancel.click();
    return loading && !document.querySelector("#setupFields").disabled;
  }), true);
  assert.deepEqual(await snapshot(page), paused);
  await page.click("#newGameButton");
  const opening = await waitForHuman(page, 1);
  assert.equal(opening.humanPlayer, "two");
  assert.deepEqual(opening.replay.players.one, { kind: "Relay", firstTurnMs: 775, laterTurnMs: 160 });
  assert.deepEqual(opening.state.ball, { x: 3, y: 6 });
  assert.deepEqual(opening.replay.rules, {
    width: 8, height: 10, goalRule: "ownGoalsAllowed", blockedRule: "moverLoses",
  });
  await clickBoard(page, "2,5");
  const south = await waitForHuman(page, 3);
  assert.deepEqual(south.state.ball, { x: 2, y: 6 });

  // Watch the first frame of the two-edge reply. Undo there to exercise
  // the interval where the engine has committed more than the board shows.
  await page.evaluate(() => {
    const list = document.querySelector("#moveList");
    const observer = new MutationObserver(() => {
      if (list.querySelectorAll(".move-row").length !== 5) return;
      observer.disconnect();
      globalThis.__bounce = {
        board: document.querySelector("#boardDescription").textContent,
        exportDisabled: document.querySelector("#exportGameButton").disabled,
      };
      document.querySelector("#undoMoveButton").click();
    });
    observer.observe(list, { childList: true });
  });
  await page.click('#moveChoices [data-point="1,5"]');
  await page.waitFor(
    "globalThis.__bounce && !document.querySelector('#resumeBotButton').hidden",
    "Undo during a rebound should pause at the start of Relay's turn.", 10000,
  );
  const bounce = await page.evaluate("globalThis.__bounce");
  assert.match(bounce.board, /row 5, column 2/);
  assert.equal(bounce.exportDisabled, true);
  const undone = await snapshot(page);
  assert.equal(undone.replay.moves.length, 4);
  assert.deepEqual(undone.state.ball, { x: 1, y: 5 });
  assert.equal(undone.state.toMove, "one");
  await page.click("#resumeBotButton");
  const final = await waitForHuman(page, 6);
  assert.deepEqual(final.state.ball, { x: 3, y: 4 });
  assert.deepEqual(final.replay.moves.slice(-2).map((move) => move.extraTurn), [true, false]);
  assert.equal(await page.evaluate("document.querySelector('#exportGameButton').disabled"), false);
  const { filename, contents } = await captureJsonDownload(page, "#exportGameButton");
  assert.match(filename, /codingame-relay\.json$/);
  assert.equal(contents.schema, "papersoccer.human-match.v1");
  assert.deepEqual(contents.replay, final.replay);
  assert.deepEqual(contents.botConfiguration, opening.replay.players.one);
  assert.deepEqual(await page.evaluate("__relayTrace.responses.map(move => move.directions)"),
    ["6", "4", "21", "21"]);
  assert.deepEqual(await page.evaluate("__relayTrace.requests.map(move => move.firstTurn)"),
    [true, false, false, false]);
}

async function checkCancelledReply(page) {
  await page.click("#changeSettingsButton");
  await page.click("input[name=order][value=one]");
  await page.click("#newGameButton");
  const kickoff = await waitForHuman(page, 0);
  assert.equal(kickoff.replay.players.two.kind, "Relay");
  const stops = await page.evaluate("__relayTrace.holdNext = true; __relayTrace.terminated");
  await clickBoard(page, "3,6");
  await page.waitFor("typeof __relayTrace.deliver === 'function'",
    "The second player did not send its real opening reply.", 10000);
  assert.deepEqual(await page.evaluate("__relayTrace.requests.at(-1)"),
    { history: "6", side: 1, firstTurn: true });
  assert.equal((await snapshot(page)).replay.moves.length, 1);
  await page.click("#undoMoveButton");
  const restored = await waitForHuman(page, 0);
  assert.equal(await page.evaluate("__relayTrace.terminated"), stops + 1);
  assert.deepEqual(restored.state, kickoff.state);
  await page.evaluate("__relayTrace.deliver(); new Promise(resolve => requestAnimationFrame(() => resolve(true)))");
  assert.deepEqual(await snapshot(page), restored, "A stale reply changed the board after undo.");
  await clickBoard(page, "3,6");
  const replayed = await waitForHuman(page, 2);
  assert.deepEqual(replayed.state.ball, { x: 2, y: 7 });
  assert.deepEqual(await page.evaluate("__relayTrace.responses.at(-1)"),
    { directions: "5", budgetMs: 0, book: true });
  await checkPauseAfterUndo(page);
}

async function checkTimedReply(page, destination, history, target) {
  const count = await page.evaluate("__relayTrace.responses.length");
  await clickBoard(page, destination);
  await page.waitFor("__relayTrace.responses.length > " + count,
    "The worker did not answer a move outside the opening table.", 10000);
  const reply = await page.evaluate("__relayTrace.responses.at(-1)");
  assert.equal(reply.book, false);
  assert.equal(reply.budgetMs, target);
  assert.deepEqual(await page.evaluate("__relayTrace.requests.at(-1)"),
    { history, side: 1, firstTurn: target === 775 });
  const result = await waitForHuman(page, history.length + reply.directions.length);
  assert.equal(result.state.toMove, "one");
  assert.match(await page.evaluate("document.querySelector('#searchVisits').textContent"),
    /Timed search/);
}

test("live setup, both Relay seats, rebound undo, stale replies and direct-file recovery", async () => {
  await runBrowserSmoke(async (page, { url, directFile }) => {
    const dialogs = await loadDemo(page, url, "(" + observeRelay.toString() + ")()");
    const paused = await checkSetup(page);
    if (directFile) {
      await checkLocalRecovery(page, paused);
    } else {
      await checkRelayOpening(page, paused);
      await checkCancelledReply(page);
      // A prepared first reply consumes Relay's first turn. A new match
      // outside the opening table gives it the full first-turn budget.
      await checkTimedReply(page, "1,6", "657", 160);
      await page.click("#changeSettingsButton");
      await page.click("#newGameButton");
      await waitForHuman(page, 0);
      await checkTimedReply(page, "5,5", "1", 775);
    }
    assert.deepEqual(await page.evaluate("globalThis.__browserSmokeErrors"), []);
    assert.deepEqual(dialogs, []);
  });
});

test("Relay link, responsive controls and preserving per-opponent choices", async () => {
  await runBrowserSmoke(async (page, { url, directFile }) => {
    if (directFile) return;
    const link = new URL(url);
    link.searchParams.set("opponent", "relay");
    const dialogs = await loadDemo(page, link.href);
    const chosen = () => page.evaluate("document.querySelector('#opponentList :checked').value");
    assert.equal(await chosen(), "relay");
    assert.equal(await page.evaluate("performance.getEntriesByType('resource').some(r => r.name.includes('relay-wasm') || r.name.includes('relay-worker'))"), false);
    await page.click("input[name=rules][value=standard]");
    assert.equal(await chosen(), "random");
    await page.click("input[name=opponent][value=mcts]");
    await page.click("#advancedSettings summary");
    await page.evaluate(() => { document.querySelector("#botIterationsInput").value = "1250"; });
    await page.click("input[name=opponent][value=rank5Derived]");
    await page.click("input[name=difficulty][value=expert]");
    await page.click("input[name=rules][value=codingame]");
    assert.equal(await chosen(), "relay");

    for (const width of [320, 390, 812, 1280, 1440]) {
      await page.send("Emulation.setDeviceMetricsOverride", {
        width, height: 820, deviceScaleFactor: 1, mobile: false,
      });
      const issues = await page.evaluate(() => {
        const issues = [];
        if (document.documentElement.scrollWidth > innerWidth) issues.push("page overflow");
        for (const box of document.querySelectorAll("#opponentList label, .segments label, #newGameButton")) {
          if (!box.clientWidth) continue;
          if (box.scrollWidth > box.clientWidth + 1) issues.push("clipped " + box.textContent);
        }
        const start = document.querySelector("#newGameButton");
        start.scrollIntoView({ block: "nearest", behavior: "instant" });
        const rect = start.getBoundingClientRect();
        for (const x of [rect.left + 5, rect.right - 5]) {
          if (document.elementFromPoint(x, rect.bottom - 5) !== start) issues.push("blocked start");
        }
        return issues;
      });
      assert.deepEqual(issues, [], "match setup at " + width + "px");
    }
    await page.click("input[name=rules][value=standard]");
    assert.equal(await chosen(), "rank5Derived");
    assert.equal(await page.evaluate("document.querySelector('[name=difficulty]:checked').value"), "expert");
    await page.click("input[name=opponent][value=mcts]");
    assert.equal(await page.evaluate("document.querySelector('#botIterationsInput').value"), "1250");
    assert.deepEqual(dialogs, []);
    assert.deepEqual(await page.evaluate("__browserSmokeErrors"), []);
  });
});
