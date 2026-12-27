import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { captureJsonDownload, loadDemo, REPOSITORY, runBrowserSmoke, setReplayFile } from "./browser_smoke.mjs";

const CALIBRATION_LOCK = path.join(
  REPOSITORY,
  "benchmarks/game_review_gate/game_review_calibration_lock.hpp",
);
// The checked-in pre-selection artifact intentionally refuses review sessions.
// Presence of the validation-derived lock turns this into a mandatory smoke.
const LOCKED = existsSync(CALIBRATION_LOCK);
const EXPECTED_POSSESSIONS = 9;
const TERMINAL_REPLAY = Object.freeze({
  schema: "papersoccer.replay.v2",
  rules: { width: 8, height: 10 },
  players: {
    one: { kind: "RandomBot", seed: "17" },
    two: { kind: "RandomBot", seed: "18" },
  },
  start: { x: 4, y: 6 },
  status: "wonByOne",
  winner: "one",
  truncated: false,
  moves: [
    { ply: 1, player: "one", from: { x: 4, y: 6 }, to: { x: 4, y: 5 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 2, player: "two", from: { x: 4, y: 5 }, to: { x: 4, y: 4 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 3, player: "one", from: { x: 4, y: 4 }, to: { x: 4, y: 3 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 4, player: "two", from: { x: 4, y: 3 }, to: { x: 4, y: 2 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 5, player: "one", from: { x: 4, y: 2 }, to: { x: 4, y: 1 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 6, player: "two", from: { x: 4, y: 1 }, to: { x: 3, y: 2 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 7, player: "one", from: { x: 3, y: 2 }, to: { x: 2, y: 3 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 8, player: "two", from: { x: 2, y: 3 }, to: { x: 3, y: 3 }, extraTurn: false, statusAfter: "inProgress" },
    { ply: 9, player: "one", from: { x: 3, y: 3 }, to: { x: 4, y: 2 }, extraTurn: true, statusAfter: "inProgress" },
    { ply: 10, player: "one", from: { x: 4, y: 2 }, to: { x: 3, y: 1 }, extraTurn: true, statusAfter: "inProgress" },
    { ply: 11, player: "one", from: { x: 3, y: 1 }, to: { x: 4, y: 0 }, extraTurn: false, statusAfter: "wonByOne" },
  ],
});

async function checkRejectedImport(page, replayPath, dialogs, originalSha) {
  await page.click("#closeReviewButton");
  // This passes shape checks and reaches the C++ validator. Its first
  // recorded player is wrong, so the displayed Standard game must survive.
  const invalid = {
    ...TERMINAL_REPLAY,
    schema: "papersoccer.replay.v3",
    rules: { width: 8, height: 10, goalRule: "ownGoalsAllowed", blockedRule: "moverLoses" },
    moves: TERMINAL_REPLAY.moves.map((move, i) => i ? move : { ...move, player: "two" }),
  };
  const badPath = path.join(path.dirname(replayPath), "wrong-contest-player.json");
  await writeFile(badPath, JSON.stringify(invalid));
  await setReplayFile(page, badPath);
  await page.waitFor(
    "document.querySelector('#fileInput').value === '' && " +
      "document.querySelector('#replayGenerationStatus').textContent === ''",
    "The invalid contest replay did not finish validation.", 10000,
  );
  assert.equal(dialogs.length, 1);
  assert.match(dialogs.pop(), /wrong player to move/i);
  assert.equal(await page.evaluate("document.querySelector('#rulesStamp').textContent"), "Standard");
  assert.equal(await page.evaluate("document.querySelector('#plyLabel').textContent"), "Move 1 of 11");

  // Observe the synchronous transition into analysis even if Fast finishes
  // before the next DevTools poll.
  const restarted = await page.evaluate(() => {
    document.querySelector("#reviewGameButton").click();
    return !document.querySelector("#cancelReviewButton").hidden;
  });
  assert.equal(restarted, true, "Reopen must rebuild the displaced Standard review.");
  await page.waitFor(
    "document.querySelector('#reviewProgressText').textContent.includes('Fast preview complete')",
    "The retained Standard replay did not finish a fresh review.",
  );
  assert.equal(await page.evaluate(
    "document.querySelector('#gameReviewPanel').dataset.sourceReplaySha256",
  ), originalSha);
  await page.click("#tryLineButton");
  await page.waitFor(
    "!document.querySelector('#leaveTryLineButton').hidden && " +
      "document.querySelector('#moveChoices .move-choice') !== null",
    "Try this line lost the Standard session after a rejected import.", 10000,
  );
  assert.match(await page.evaluate("document.querySelector('#boardDescription').textContent"),
    /Ball at row 6, column 4/u);
}

async function exerciseScenario(page, url, replayPath, expectedTransport, forceWorkerFailure) {
  const forceWorker = forceWorkerFailure ? `
    globalThis.__browserSmokeForcedWorkerAttempts = 0;
    globalThis.Worker = class ForcedGameReviewWorkerFailure {
      constructor() {
        globalThis.__browserSmokeForcedWorkerAttempts += 1;
        throw new Error("forced file fallback for browser smoke test");
      }
    };
  ` : "";
  const dialogs = await loadDemo(page, url, forceWorker);
  assert.equal(
    await page.evaluate("globalThis.PaperSoccerGameReviewGate?.schema"),
    "papersoccer.game-review-gate-web.v1",
    "the frozen gate identity script must load in both browser transports",
  );
  await page.click("#replayModeButton");
  await setReplayFile(page, replayPath);
  await page.waitFor(
    "document.querySelector('#replayGenerationStatus')?.textContent.includes('ready for review')",
    "The imported terminal replay was not validated.",
    30000,
  );
  assert.deepEqual(dialogs, [], "the replay import must not open an error dialog");

  await page.waitFor(
    `document.querySelector('#reviewTransportNotice')?.textContent.includes(${JSON.stringify(expectedTransport)})`,
    `Game Review did not use the expected ${expectedTransport} transport.`,
    30000,
  );
  if (forceWorkerFailure) {
    assert.ok(
      await page.evaluate("globalThis.__browserSmokeForcedWorkerAttempts"),
      "the file:// scenario must actually reject Worker construction",
    );
  }

  await page.click("#reviewGameButton");
  await page.waitFor(
    "document.querySelector('#reviewProgressText')?.textContent.includes('Fast preview complete')",
    "Fast Game Review did not complete.",
  );
  assert.equal(
    await page.evaluate("document.querySelectorAll('#possessionTimeline .possession-badge').length"),
    EXPECTED_POSSESSIONS,
    "the terminal rebound action must remain one possession badge",
  );
  assert.equal(
    await page.evaluate("document.querySelector('#exportReviewButton').disabled"),
    false,
  );

  const beforeSandbox = (await captureJsonDownload(page, "#exportReviewButton")).contents;
  const liveSourceShaBefore = await page.evaluate(
    "document.querySelector('#gameReviewPanel').dataset.sourceReplaySha256",
  );
  assert.equal(liveSourceShaBefore, beforeSandbox.replaySha256);

  await page.click("#possessionTimeline .possession-badge:last-child");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 11 of 11",
  );
  await page.click("#prevButton");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 10 of 11",
    "each rebound edge must remain selectable in review mode",
  );
  assert.equal(
    await page.evaluate("document.querySelector('#possessionTimeline .possession-badge[aria-current=\"step\"]').textContent"),
    String(EXPECTED_POSSESSIONS),
    "edge navigation inside a rebound action must retain its possession grade",
  );
  await page.click("#prevButton");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 9 of 11",
  );
  await page.click("#nextButton");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 10 of 11",
    "edge-by-edge Next navigation must remain available in review mode",
  );
  await page.click("#possessionTimeline .possession-badge:first-child");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 1 of 11",
  );

  await page.click("#tryLineButton");
  await page.waitFor(
    "!document.querySelector('#leaveTryLineButton').hidden && " +
      "document.querySelector('#moveChoices .move-choice') !== null",
    "The try-line sandbox did not open at the reviewed boundary.",
    30000,
  );
  const boundaryDescription = await page.evaluate(
    "document.querySelector('#boardDescription').textContent",
  );
  assert.match(boundaryDescription, /Ball at row 6, column 4/u);
  assert.match(boundaryDescription, /source replay has not been changed/iu);
  assert.ok(
    await page.evaluate("document.querySelectorAll('#moveChoices .move-choice').length"),
    "the boundary-start sandbox must expose at least one legal edge",
  );
  await page.click("#moveChoices .move-choice:first-child");
  await page.waitFor(
    "!document.querySelector('#boardDescription').textContent.includes('Ball at row 6, column 4') && " +
      "document.querySelector('#moveChoices .move-choice') !== null",
    "The authoritative sandbox did not apply its legal edge.",
    30000,
  );
  assert.doesNotMatch(
    await page.evaluate("document.querySelector('#boardDescription').textContent"),
    /Ball at row 6, column 4/u,
    "the sandbox ball must advance after its legal edge",
  );
  assert.equal(
    await page.evaluate("document.querySelectorAll('#moveList .move-row').length"),
    TERMINAL_REPLAY.moves.length,
    "the sandbox must not replace the source replay's move list",
  );

  const afterSandbox = (await captureJsonDownload(page, "#exportReviewButton")).contents;
  const liveSourceShaAfter = await page.evaluate(
    "document.querySelector('#gameReviewPanel').dataset.sourceReplaySha256",
  );
  assert.equal(beforeSandbox.schema, "papersoccer.game-review.v1");
  assert.deepEqual(beforeSandbox.sourceReplay, TERMINAL_REPLAY);
  assert.deepEqual(afterSandbox.sourceReplay, TERMINAL_REPLAY);
  assert.equal(afterSandbox.replaySha256, beforeSandbox.replaySha256);
  assert.equal(
    liveSourceShaAfter,
    liveSourceShaBefore,
    "the live viewer's exact source replay identity must remain unchanged",
  );
  assert.equal(
    JSON.stringify(afterSandbox.sourceReplay),
    JSON.stringify(beforeSandbox.sourceReplay),
    "the sandbox must leave the exact source replay JSON unchanged",
  );

  await page.click("#leaveTryLineButton");
  assert.equal(
    await page.evaluate("document.querySelector('#plyLabel').textContent"),
    "Move 1 of 11",
    "leaving the sandbox must restore the original edge selection",
  );
  await checkRejectedImport(page, replayPath, dialogs, liveSourceShaBefore);
  assert.deepEqual(
    await page.evaluate("globalThis.__browserSmokeErrors"),
    [],
    "the browser scenario must not raise an unhandled page error",
  );
  assert.deepEqual(dialogs, [], "the browser scenario must not open an error dialog");
}

test("Game Review works in hosted Worker and direct-file fallback browsers", {
  skip: LOCKED ? false :
    "validation-fitted calibration is not locked yet; the browser smoke becomes mandatory with the lock",
}, async () => {
  await runBrowserSmoke(async (page, { temporary, url, directFile }) => {
    const replayPath = path.join(temporary, "short-terminal-replay.json");
    await writeFile(replayPath, JSON.stringify(TERMINAL_REPLAY, null, 2) + "\n");
    await exerciseScenario(
      page, url, replayPath,
      directFile ? "Direct-file fallback" : "separate browser worker",
      directFile,
    );
  });
});
