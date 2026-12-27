import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { loadDemo, runBrowserSmoke, setReplayFile } from "./browser_smoke.mjs";

// Player 2 rebounds off the top wall and scores into their own net.
// The last edge is legal only under CodinGame rules.
function contestReplay() {
  const points = [[4, 6], [4, 5], [4, 4], [4, 3], [4, 2], [4, 1], [3, 1], [4, 0]]
    .map(([x, y]) => ({ x, y }));
  return {
    schema: "papersoccer.replay.v3",
    rules: { width: 8, height: 10, goalRule: "ownGoalsAllowed", blockedRule: "moverLoses" },
    players: {
      one: { kind: "Human" },
      two: { kind: "Relay", firstTurnMs: 775, laterTurnMs: 160 },
    },
    start: points[0],
    status: "wonByOne",
    winner: "one",
    truncated: false,
    moves: points.slice(1).map((to, i) => ({
      ply: i + 1,
      player: i === 6 || i % 2 === 1 ? "two" : "one",
      from: points[i],
      to,
      extraTurn: i === 5,
      statusAfter: i === 6 ? "wonByOne" : "inProgress",
    })),
  };
}

function replayView(page) {
  return page.evaluate(`({
    position: document.querySelector("#plyRange").value,
    selected: document.querySelector("#moveList [aria-current=step]")?.textContent,
    history: Array.from(document.querySelectorAll("#moveList .move-row"), row => row.textContent),
    description: document.querySelector("#boardDescription").textContent,
    status: document.querySelector("#statusLabel").textContent,
  })`);
}

async function checkVariation(page, ball, status, canUndo) {
  await page.waitFor(`
    document.querySelector("#boardDescription").textContent.includes("Ball at ${ball}.") &&
    document.querySelector("#statusLabel").textContent === "${status}" &&
    document.querySelector("#branchReturn").getClientRects().length > 0 &&
    document.querySelector("#branchUndo").disabled === ${!canUndo}
  `, `Expected a variation at ${ball} with status ${status}.`, 10000);
  assert.equal(await page.evaluate(
    "document.querySelector('#reviewGameButton').hidden && document.querySelector('#gameReviewPanel').hidden",
  ), true);
}

test("CodinGame replay variations in hosted and direct-file browsers", async () => {
  await runBrowserSmoke(async (page, { temporary, url, directFile }) => {
    const dialogs = await loadDemo(page, url, directFile ? "globalThis.Worker = undefined;" : "");
    const fixture = contestReplay();
    const filename = path.join(temporary, "rebound-own-goal.json");
    await writeFile(filename, JSON.stringify(fixture));
    await page.click("#replayModeButton");
    await setReplayFile(page, filename);
    await page.waitFor(
      "document.querySelector('#branchButton').getClientRects().length > 0",
      "A validated CodinGame replay should offer Play from here.", 30000,
    );
    assert.deepEqual(dialogs, []);
    assert.match(await page.evaluate("document.querySelector('#reviewTransportNotice').textContent"),
      directFile ? /Direct-file fallback/u : /separate browser worker/u);
    assert.equal(await page.evaluate("document.querySelector('#reviewGameButton').hidden"), true);

    await page.click("#moveList .move-row:last-child");
    assert.equal(await page.evaluate("document.querySelector('#branchButton').disabled"), true);
    await page.click("#prevButton");
    const original = await replayView(page);
    assert.equal(original.position, "6");
    assert.match(original.selected, /Extra turn/u);
    await page.click("#branchButton");
    await checkVariation(page, "r1 c3", "Player 2 to move", false);
    for (const selector of ["#moveChoices .move-choice", "#boardTargets .board-target"]) {
      const visible = await page.evaluate(`
        Array.from(document.querySelectorAll("${selector}"))
          .filter(button => button.getClientRects().length && !button.disabled)
          .map(button => button.dataset.point).sort()
      `);
      assert.deepEqual(visible, ["2,2", "3,2", "4,0", "4,2"]);
    }

    await page.click('#moveChoices [data-point="2,2"]');
    await checkVariation(page, "r2 c2", "Player 1 to move", true);
    await page.click("#branchUndo");
    await checkVariation(page, "r1 c3", "Player 2 to move", false);
    await page.click('#boardTargets [data-point="4,0"]');
    await checkVariation(page, "r0 c4", "Player 1 won", true);
    assert.deepEqual((await replayView(page)).history, original.history);
    await page.click("#branchReturn");
    assert.deepEqual(await replayView(page), original);
    assert.equal(await page.evaluate("document.activeElement.id"), "branchButton");

    // Reject a bad suffix even if the currently selected prefix is valid.
    fixture.moves.at(-1).statusAfter = "wonByTwo";
    const invalid = path.join(temporary, "wrong-outcome.json");
    await writeFile(invalid, JSON.stringify(fixture));
    await setReplayFile(page, invalid);
    await page.waitFor(
      "document.querySelector('#fileInput').value === '' && " +
        "document.querySelector('#replayGenerationStatus').textContent === ''",
      "The invalid replay did not finish validation.", 10000,
    );
    assert.equal(dialogs.length, 1);
    assert.match(dialogs[0], /inconsistent statusAfter/u);
    assert.deepEqual(await replayView(page), original);
    await page.click("#branchButton");
    await checkVariation(page, "r1 c3", "Player 2 to move", false);
    await page.click("#branchReturn");
    assert.deepEqual(await replayView(page), original);
    assert.deepEqual(await page.evaluate("globalThis.__browserSmokeErrors"), []);
  });
});
