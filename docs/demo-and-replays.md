# Demo, CLI, and replays

The [live GitHub Pages demo](https://lecorbio.github.io/paper-soccer-strategy-engine/)
is a static browser application backed by the same C++ rules and bot code as
the native tools. It supports human-versus-bot games, takebacks, diagnostics,
bot-versus-bot replay generation, and imported replay inspection.
The shared site navigation also opens the static
**[Leaderboard](https://lecorbio.github.io/paper-soccer-strategy-engine/leaderboard/)**
and **[Benchmarks](https://lecorbio.github.io/paper-soccer-strategy-engine/benchmarks/)**
pages without loading the gameplay module on either results page.

## Run the browser locally

Open [the hosted game](https://lecorbio.github.io/paper-soccer-strategy-engine/)
or serve the static files from the repository root. No compiler is needed.

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

Open [localhost](http://127.0.0.1:8000/) in a modern browser. You can also open
`web/index.html` directly for the six original players, replay import, manual
exploration and Standard Game Review. Relay needs an HTTP or HTTPS page and
a browser with WebAssembly SIMD and worker support.

## Play against a bot

Select **Play vs bot**, choose the rules, then pick an opponent. You can
[open the Relay setup directly](https://lecorbio.github.io/paper-soccer-strategy-engine/?opponent=relay).
The game waits for you to choose **Start game**.

| Rule | Standard | CodinGame |
| --- | --- | --- |
| Own goal | You cannot enter your own goal. | You can score against yourself and lose. |
| No legal moves remain | The player due to move loses. | The player who made the last move loses. |
| After a match | Game Review and recommended lines | Replay and manual exploration |

**Move first** puts you at Player 1 attacking the top goal. **Move second**
lets the bot open and gives you the bottom goal to attack. Choose a highlighted
destination on the board or use its corresponding keyboard button. A ↻ marks
a rebound where the same player continues, unless the match has ended.

| Opponent | Rules | What to expect |
| --- | --- | --- |
| [Random Moves](../bots/random/README.md) | Both | The default player picks any legal edge. Its seed controls repeatability. |
| [Monte Carlo Tree Search](../bots/mcts/README.md) | Both | Compares simulated games. Adjust the seed and simulations per move. |
| [Classic Alpha-Beta](../bots/engine_alpha_beta/README.md) | Both | Scores positions with hand-written rules. Search depth counts changes of possession. |
| [Neural Alpha-Beta](../bots/jacek_inspired/README.md) | Standard | Uses a learned score with the same depth control. |
| [Full-Turn Alpha-Beta](../bots/rank5_derived/README.md) | Standard | Fast searches up to 50,000 nodes, [Expert](../bots/deep_turn_search/README.md) up to 400,000. |
| [Neural Best-First Minimax · Relay](../bots/relay/strategy.md) | CodinGame | Searches complete rebound paths using its trained network, opening book and competition clock. |

Fast and Expert appear under one algorithm. Their saved identities remain
`Rank5DerivedBot` and `DeepTurnSearchBot`, respectively. See the [Fast profile
comparison](algorithms.md#rank5derivedbot) and [Expert study](../benchmarks/game_review_gate/REPORT.md).
Classic and Neural Alpha-Beta record the chosen seed as metadata. Their
deterministic searches use the depth setting.

### Playing Relay

The [first-place result](../results/relay/2026-12-27/README.md) was recorded
on 27 December 2026. A separate worker loads the submitted program when you
start. It targets 775 ms on its first turn and 160 ms on each later turn.
A prepared move can return immediately and counts as a turn. Drawing the
resulting chain takes additional time. Different devices may search different
numbers of positions in the same interval.

If Relay fails to load, retry or choose another opponent. **Back to game**
keeps your previous position. No other bot takes over a failed search.

## Takebacks and exports

**Undo move** takes back one edge. **Undo Relay turn** takes back its entire
decision, even during the animation. After undoing a bot move, select
**Continue bot** to resume. Changing settings and returning preserves the pause.

**Change settings** pauses play. Choose **Back to game** to resume or start a
new match. **Export game** saves the rules, sides, opponent configuration,
recorded moves and available diagnostics in a `papersoccer.human-match.v1`
file. An unfinished game is marked as a partial replay. The recorded moves
are the authority for a timed game.

## Review a finished game

**Standard.** Choose **Review game** for a finished game or a validated
Standard replay. Existing `papersoccer.replay.v1` and `papersoccer.replay.v2`
files still open. A `papersoccer.game-review.v1` export can reopen its saved
analysis.

**CodinGame.** Choose **Explore replay** when the game ends, or open a saved
game in **Watch replay**. Pause at a position, including a rebound partway
through a turn. **Play from here** creates a temporary variation. Move either
side, undo steps within the variation and select **Return to replay** to
restore the original move. A finished position cannot start a variation.

Website CodinGame games use `papersoccer.replay.v3` with `goalRule` set to
`ownGoalsAllowed` and `blockedRule` set to `moverLoses`. The rules engine
validates each move. Grades and recommendations are available only in Standard.
The website accepts its own replay and human-match files. Raw referee
transcripts use a separate format.

### Standard analysis

Import preparation checks the schema and standard 8x10 start, then the analysis
bridge replays every edge through the authoritative C++ `Match`. A wrong ply,
player, source point, rebound declaration, intermediate status, winner, or
truncation declaration rejects the import. Older replay formats keep their original coordinates and identities.

The review controls provide:

- **Fast preview**, the fixed depth-32, 50,000-node `fast-50k` profile;
- **Deep refinement**, which produces Fast first and then analyzes with the
  selected depth-32, 400,000-node `deep-400k` profile;
- possession-level progress and cancellation between synchronous searches;
- one badge per complete possession while the ordinary edge controls remain
  available;
- distinct played and recommended rebound paths plus the first-divergence
  marker;
- grade, estimated loss, borderline or confidence state, proof status, depth,
  node, cache, and oracle diagnostics; and
- **Try this line**, which asks the authoritative C++ rules engine to fork at
  the possession boundary and validate the complete recommendation on a
  separate reversible state. The recommendation appears as a ghost path; you
  choose legal edges from the boundary, can follow or deviate from it, and then
  continue while controlling either side. Closing the sandbox returns to the
  immutable original replay.

Cancellation may become visible only after the current synchronous search
finishes. A new or closed session invalidates old session IDs, so late worker
results cannot overwrite the current review. Hosted pages use a classic worker
with its own analysis Wasm instance. If that path fails under `file://`, a
second main-thread module performs one possession search per event-loop task.

The summary deliberately contains grade counts, best-action rate, and the
largest estimated loss. It has no win-probability graph and no invented overall
accuracy number. `ProvenWin` and `ProvenLoss` come from the exact endgame oracle;
all other labels are deterministic estimates tied to the named search profile
and its own validation calibration.

**Export review** writes `papersoccer.game-review.v1`. It contains an unchanged
copy of the source replay, its canonical JSON SHA-256, analyzer, search,
calibration, oracle, and ranked-source identities, and deterministic
per-possession played and recommended actions, divergence, grade, loss,
borderline state, proof, and search diagnostics. `confidenceState` is one of
`exact`, `deterministic-estimate`, `borderline-estimate`, or `unclear`;
borderline remains a threshold warning, not a confidence interval. Wall-clock
timing is omitted from this deterministic export. Reimport verifies the replay
hash before using the analysis data.

## Watch or generate a replay

Select **Watch replay**. Use **Open existing** for saved games in either
ruleset. To generate a Standard bot match, expand **Standard match settings**
and select each player's algorithm and settings, then choose **Generate replay**.
Full-Turn Alpha-Beta has independent Fast and Expert choices for each side.

Generation advances one edge at a time so controls and diagnostics can update
between searches. It stops after 512 plies if no winner has been reached,
reports progress during longer matches, and opens the result directly in the
viewer.

The browser remains a presentation layer. C++ owns state, legal moves,
rebounds, winners, bot RNG, and history. JavaScript owns canvas drawing,
controls, accessibility, timers, and animation. See
[Architecture](architecture.md#browser-and-analysis-boundaries) for the command/snapshot
boundary.

## Native replay exporter

After a native build, generate a deterministic RandomBot-versus-RandomBot
replay:

```bash
mkdir -p results
./build/native/papersoccer_replay_export 12345 512 > results/replay.json
```

Arguments are optional:

- `base-seed` defaults to `RandomBot::default_seed()`;
- `max-plies` defaults to `512`.

The exporter intentionally remains a RandomBot-versus-RandomBot tool. Adding
search bots to the CLI and browser did not change its arguments, player
metadata, or replay schema.

It writes `papersoccer.replay.v2`. Points use the engine's zero-based board
coordinates. The viewer also accepts legacy `papersoccer.replay.v1` and shifts
every v1 point one row down (`y + 1`) during import, preserving the old visual
geometry.

Raw local replays and human-match exports belong under the ignored `results/`
directory unless deliberately selected as a small regression fixture.

## Terminal CLI

Build the native project, then run:

```bash
./build/native/papersoccer_cli
```

Commands during a game are:

- `<index>`: play the displayed legal move;
- `b`: print the ASCII board;
- `a`: toggle automatic board printing;
- `h`: show help;
- `q`: quit.

The CLI prints the board automatically by default. It supports human, seeded
RandomBot, MCTS, alpha-beta, Jacek-inspired, and offline Jacek replay BFM
controllers. It prompts for the normal-demo or CodinGame rule profile before
creating the game. `JacekInspiredBot` remains normal-demo-only;
`JacekReplayBfmBot` is CodinGame-only and additionally asks for its external
checkpoint path, seed, 980 ms default time budget, and 1,000,000-node default
tree bound. The supported pairings are:

1. Human versus Human
2. Human versus any supported bot
3. RandomBot versus RandomBot, MCTS, alpha-beta, Jacek-inspired, or Jacek
   replay BFM
4. MCTS versus MCTS, alpha-beta, Jacek-inspired, or Jacek replay BFM
5. Alpha-beta versus Alpha-beta, Jacek-inspired, or Jacek replay BFM
6. Jacek-inspired versus Jacek-inspired
7. Jacek replay BFM versus itself

Mixed-controller modes ask which side uses which controller. RandomBot and
MCTS modes ask for base seeds; MCTS also asks for a per-move iteration budget,
defaulting to 2,000. Alpha-beta modes default to possession depth 6 and 100,000
nodes. Jacek-inspired modes default to depth 6 and 20,000 nodes because every
leaf evaluates the compact network.

Player One uses the selected base seed and Player Two uses `base_seed + 1`.
After each search move the CLI prints the relevant deterministic counters:
MCTS tree work and reuse, alpha-beta depth/pruning/transpositions, or the neural
model hash and neural-search counters. Root scores are explicitly
Player-One-oriented and reported as unavailable if the first iteration did not
complete. Wall-clock timings are measured by the arena and browser diagnostics,
not by the terminal CLI.

The browser offers Rank5Derived as a fixed demo profile; the current terminal
menu does not expose it.

## Coordinates in text and UI

Engine examples use `Point{x, y}`. The CLI and renderer display
`(row, column)`, equivalent to `(y, x)`. The initial engine point `(4,6)` is
therefore displayed as `(6,4)`. All coordinates are zero-based.

For the complete board and rebound contract, see
[Rules and algorithms](algorithms.md#rules-contract).
