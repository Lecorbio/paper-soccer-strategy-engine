# Relay

[**Standalone C++20 bot**](submission.cpp) · [Leaderboard and replays](../../../../results/relay/2026-12-27/README.md) · [Experiments](EXPERIMENTS.md) · [Search and training code](../../research/relay/README.md)

Paste the entire source into the C++ editor for [Paper soccer](https://www.codingame.com/ide/puzzle/paper-soccer).
The network is embedded in the program. No files, packages or model download
are needed at game time.

## Results

![CodinGame Paper Soccer, rank 1 of 263](../../../../results/relay/2026-12-27/leaderboard.jpg)

Lecorbio finished **#1 of 263** with a rating of **46.62**, ahead of
jacek at 46.34. All 90 calibration games had finished when these standings
were recorded on 27 December 2026 at 02:57 UTC. This was submission
`42121201`. Arena positions change as more games finish.

![Standings showing Lecorbio first, jacek second and Yizhi1026 third](../../../../results/relay/2026-12-27/standings.jpg)

| Seat | Wins | Losses | Win rate |
| --- | ---: | ---: | ---: |
| First, attacking north | 37 | 9 | 80.4% |
| Second, attacking south | 38 | 6 | 86.4% |
| **Total** | **75** | **15** | **83.3%** |

The local referee confirmed the winner from the moves in 82 games.
Relay scored 54 goals, blocked the other player 10 times and won three
games through opponents' own goals. Five invalid turns and three timeouts
by opponents accounted for the other eight wins. Relay had no invalid
turns or timeouts. See the [arena record](../../../../results/relay/2026-12-27/arena.json).

Relay went 4–3 against jacek and 6–0 against Yizhi1026. Compare its
[55-turn win from kickoff](https://www.codingame.com/share-replay/954113890)
with its [52-turn win as the second player](https://www.codingame.com/share-replay/954108089).
In a [60-turn game against Zylo](https://www.codingame.com/share-replay/954108941),
the opponent ran out of legal moves.

The 99,984-byte source matched a fresh copy from the editor before
submission. [The descriptor](submission.json) records the local SHA-256.
CodinGame identifies the submitted program by its submission ID.

## Decisions on the pitch

A turn can include a long chain of mandatory rebounds. Relay searches a
whole turn as one action, keeping the player unchanged through rebounds.
It first looks for a legal scoring trail. At a handover, it checks whether
the other side can score immediately or has any safe landing available.

See [turn 46 against jacek](../../../../results/relay/2026-12-27/README.md#one-turn-19-rebounds)
for an example. Relay chose a single turn spanning 20 edges.

### Search and reply selection

A best-first search evaluates promising continuations with a small network.
A position with many replies starts with 32 choices and grows to 96, 288
and finally 864 as the search revisits it. The root can consider up to 1,500.
Finding a winning reply can settle a position early. A set of losing
replies only proves a loss if the search exhausted the legal alternatives.

The value network uses 6,301 possible inputs, with one active row per
drawn edge and one per vertex. A vertex row depends on the number of fresh
landings needed to reach it and its remaining degree.

Different rebound paths can deliver the ball to the same point. With at
least twelve candidate turns, the search favors landings that it has
yet to explore. It keeps the paths separate because they remove different
edges from the board.

When choosing what to examine next, the bot blends the current value
with the mean of earlier estimates. Proofs retain their full value.

The search keeps a reply subtree when the ball and all remaining
edges match a position explored on the previous turn. It can widen the
new root further before selecting the next move.

### Incremental evaluation

When two trails reach the same point during expansion, Relay keeps
the first trail's sum of vertex features. For another route it changes
only the features along either trail or at points whose distance changed.
It still includes every new edge before evaluating the position.

The program checks for AVX2 before running its 32-byte vector path
on x86-64. The 16-byte fallback uses the same quantized weights and
feature indices. Floating-point addition order can change the last
digits of the result.

### Opening preparation

Relay opens to the west. A table of 70 early positions covers the
kickoff and selected replies. Each entry matches the sequence of directions
from the starting point, including rebounds. Preparation involved long
searches by several versions of the engine and tests in local matches.
The same table applies to every opponent.

### Network architecture

The model scores both the position and its horizontal reflection using
the same 40 hidden channels. Its next layer combines the two orientations
with 16 units each, followed by one shared scalar output. Learned weights
use per-feature and per-channel precision. The bot reconstructs both sets
of sparse sums from a single compressed model at startup. When search has
examined only part of the legal reply set, the backup retains a fraction
of the value estimate to avoid treating a weak sample as conclusive.

## Verify the submitted file

Run these commands from the repository root.

```sh
node submissions/codingame/tools/generate_submission.mjs relay --check
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2 --target \
  papersoccer_codingame_relay_submission \
  papersoccer_codingame_relay_submission_test
ctest --test-dir build/native -R 'codingame_relay_' --output-on-failure
```

The tests compare edge legality, rebounds, terminal status and turn
distances with the engine, check complete turns in both seats, and exercise
widening and timeout rollback on a position with over 512 legal actions.
Regression cases cover replies from the previous search, landing-point
selection, a prepared two-edge continuation and incremental evaluation
in both orientations. Two protocol checks exercise the platform's initial
inputs. The search targets 775 ms on the first decision and 160 ms on later
decisions, leaving headroom under the 1,000 ms and 200 ms limits.

The [research guide](../../research/relay/README.md) explains how to work
with the network and how offline evaluation contributed to training.
