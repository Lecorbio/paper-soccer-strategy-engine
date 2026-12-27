# Relay arena runs

These are completed CodinGame calibrations for Lecorbio on 26 and
27 December 2026 UTC. The [live leaderboard](https://www.codingame.com/multiplayer/bot-programming/paper-soccer/leaderboard)
changes as the other players submit. The [arena record](../../../../results/relay/2026-12-27/arena.json)
identifies the exact source included in this directory.

| Submission | Main change | Wins | Losses | Rating | Rank |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42119629 | October [alpha-beta source](../quantized_alpha_beta/submission.cpp) as a control | 55 | 35 | 34.44 | 21 |
| 42119931 | Early Relay search and self-play model | 53 | 37 | 37.20 | 16 |
| 42120066 | 40-channel model with offline supervision | 68 | 22 | 43.69 | 5 |
| 42120203 | Shared weights across reflected positions | 69 | 21 | 43.37 | 5 |
| 42120412 | West kickoff and early replies | 67 | 23 | 44.96 | 3 |
| 42120535 | Cached tactical regions, new replies and timing | 65 | 25 | 44.02 | 4 |
| 42120737 | Landing diversity, value smoothing, subtree reuse and 32 prepared positions | 78 | 14 | 47.13 | 2 |
| 42120891 | Incremental vertex sums and 45 prepared positions | 72 | 18 | 45.37 | 2 |
| 42120969 | Stronger exploration at the root and 54 prepared positions | 75 | 15 | 45.45 | 2 |
| 42121088 | Vectorized neural outputs and retuned search weights | 73 | 17 | 44.68 | 2 |
| 42121145 | Expanded the opening table to 68 positions and reserved 40 ms | 75 | 16 | 45.88 | 2 |
| **42121201** | **Threefold widening, a larger final reply set and 70 prepared positions** | **75** | **15** | **46.62** | **1** |

Ratings depend on the opponents. Some openings repeated many times in
a single calibration. The match totals include opponents who timed out
or played invalid moves. The local referee checked replayed actions,
terminal status and winners separately for each of the top-five runs.

Submission 42121088 had one [timeout on turn 25](https://www.codingame.com/share-replay/954054723).
The same position produced a legal response in 256 independent local
rechecks across Clang and GCC at 172 and 160 ms. The cause of the remote
timeout remains uncertain. Subsequent experiments reserved 40 ms of the
200 ms response limit for timing variation.

The next entry, 42121145, played 91 games without a forfeit. It won six
of eight games against jacek, including a [41-turn win from kickoff](https://www.codingame.com/share-replay/954085138)
and a [52-turn win from the second seat](https://www.codingame.com/share-replay/954081460).
It also lost five of nine games to Yizhi1026. A favorable matchup against
the leader alone did not secure first place.

The winning version went 4–3 against the runner-up and 6–0 against
the third-place player, Yizhi1026. It widened from 32 to 96, 288 and
864 replies, giving more weight to the search result after reaching
the final stage. It also tried new responses to straight attacks.
The [final standings](../../../../results/relay/2026-12-27/standings.jpg) show the 0.28-point margin.

## What changed in local matches

Each comparison replayed the same starting position with the two players
swapping seats. The local tests below bypassed the prepared openings and
started after randomized complete turns. Positive search budgets count
evaluated handovers. Timed runs gave both players the indicated number of
milliseconds per decision.

| Change under test | Budget | Wins | Win rate |
| --- | --- | ---: | ---: |
| Prioritize distinct landings over similar routes | 22 ms | 424 of 800 | 53.0% |
| Reuse a matching reply subtree | 22,500 handovers | 275 of 480 | 57.3% |
| Reuse a matching reply subtree | 36 ms | 507 of 1,000 | 50.7% |
| Combine reuse and smoothing on top of landing diversity | 38,000 handovers | 366 of 624 | 58.7% |
| Give promising unexamined moves more search time | 27 ms | 316 of 584 | 54.1% |
| Search from 42120969 against the search from 42120737 | 34 ms | 562 of 1,030 | 54.6% |

The two subtree tests illustrate why elapsed time matters. Reusing deep
branches helped when both players could examine the same number of new
positions. The timed sample showed little difference. Changes that looked
promising also faced separate tests with the platform clock.

The last comparison used 515 distinct seeds. The newer search won 284
games as the first player and 278 as the second. Its approximate 95%
interval, using the variation across the paired results, was 51.5% to
57.7%. The older version had the higher rating in the arena. The starting
positions, opponents and per-move budgets differed between the two tests.

## Incremental evaluation

Two routes to the same point can leave different edges and vertex degrees.
Within one expansion, a cached sum can be corrected by subtracting old
rows and adding the new ones. Only vertices on either trail or in a changed
distance band can differ. The evaluation still includes every new edge.

An unranked comparison gave each implementation 77 ms on the same board,
alternating which ran first. Across 47 decisions in two practice games
the original search examined 1,323,518 handovers and the incremental
version examined 1,506,494, a 13.8% increase. Local fixed-work checks
compared the integer sums directly and the moves in two compiler builds.
The speed difference varied by architecture. See the [research guide](../../research/relay/README.md)
for the model format and local comparison commands.

## Vectorized evaluation

The AVX2 integer implementation processed 1,609,272 handovers against
1,529,436 for its 16-byte counterpart across 51 decisions. Extending
the wider path to the dense layer increased throughput by another 20.1%
in a separate 50-decision comparison. Both used the same alternating
77 ms budgets. The dense layer adds floating-point values in a different
order. In a separate check on the contest servers, the largest absolute
score change across 825,402 evaluations was less than 0.000001.
