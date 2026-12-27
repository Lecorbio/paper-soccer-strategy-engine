import assert from "node:assert/strict";
import test from "node:test";

import "../../web/opponents.js";
import "../../web/app-support.js";

const { displayName, resolveKind, relayRequest } = globalThis.PaperSoccerOpponents;
const { humanMatchFilename } = globalThis.PaperSoccerWebSupport;

test("the selected algorithm is legal for the actual rules, regardless of remembered difficulty", () => {
  for (const rules of ["standard", "codingame"]) {
    for (const key of ["random", "mcts", "alphaBeta"]) {
      assert.equal(resolveKind(key, rules, "expert", true), key);
    }
  }
  assert.equal(resolveKind("relay", "codingame", "fast", false), "relay");
  assert.equal(resolveKind("jacekInspired", "standard", "fast", true), "jacekInspired");
  for (const key of ["jacekInspired", "rank5Derived", "deepTurnSearch"]) {
    assert.throws(() => resolveKind(key, "codingame", "expert", true), /opponent/);
  }
  assert.throws(() => resolveKind("relay", "standard", "fast", true), /opponent/);
  assert.throws(() => resolveKind("random", "unknown", "fast", true), /opponent/);
});

test("play and saved game labels identify each algorithm consistently", () => {
  for (const [live, stored, label] of [
    ["random", "RandomBot", "Random Moves"],
    ["mcts", "MctsBot", "Monte Carlo Tree Search"],
    ["alphaBeta", "AlphaBetaBot", "Classic Alpha-Beta"],
    ["jacekInspired", "JacekInspiredBot", "Neural Alpha-Beta"],
    ["rank5Derived", "Rank5DerivedBot", "Full-Turn Alpha-Beta · Fast"],
    ["deepTurnSearch", "DeepTurnSearchBot", "Full-Turn Alpha-Beta · Expert"],
    ["relay", "Relay", "Neural Best-First Minimax · Relay"],
  ]) {
    assert.equal(displayName(live), label);
    assert.equal(displayName(stored), label);
  }
  assert.equal(humanMatchFilename({ kind: "Relay" }), "papersoccer-codingame-relay.json");
});

test("Relay histories use the original clock even after an instant book turn", () => {
  const snapshot = { humanPlayer: "two", sessionId: 7, revision: 3, replay: { moves: [] } };
  assert.deepEqual(relayRequest(snapshot),
    { sessionId: 7, revision: 3, firstTurn: true, side: 0, history: "" });
  const a = { x: 4, y: 6 }, b = { x: 3, y: 6 }, c = { x: 2, y: 5 };
  snapshot.replay.moves.push({ from: a, to: b, player: "one" });
  snapshot.humanPlayer = "one";
  assert.deepEqual(relayRequest(snapshot),
    { sessionId: 7, revision: 3, firstTurn: true, side: 1, history: "6" });
  snapshot.humanPlayer = "two";
  snapshot.replay.moves.push({ from: b, to: c, player: "two" });
  assert.deepEqual(relayRequest(snapshot),
    { sessionId: 7, revision: 3, firstTurn: false, side: 0, history: "67" });
  snapshot.replay.moves.length = 0;
  assert.equal(relayRequest(snapshot).firstTurn, true);
});

test("the eight directions run clockwise from north, and a jump is never encoded", () => {
  const from = { x: 1, y: 1 };
  const moves = [[1,0],[2,0],[2,1],[2,2],[1,2],[0,2],[0,1],[0,0]].map(
    ([x,y]) => ({ player: "one", from, to: { x, y } }),
  );
  const snapshot = { humanPlayer: "one", replay: { moves } };
  assert.equal(relayRequest(snapshot).history, "01234567");
  moves.push({ from, to: { x: 3, y: 1 } });
  assert.throws(() => relayRequest(snapshot), /Invalid move/);
});
