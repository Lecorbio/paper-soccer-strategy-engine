[Relay](README.md) · [Decision process](strategy.md) · [Paired match runner](how-to.md#compare-two-players)

# What changed between Relay submissions

Relay went from 16th to first in eleven submissions. An earlier
alpha-beta player provided a separate control. Three kinds of evidence
help explain the progression. The arena measured performance against
the field. Paired local games compared changes from common positions.
Timed practice games measured how many handovers a search could examine.

## Arena runs

These were completed CodinGame calibrations for Lecorbio on 26 and
27 December 2026 UTC. The [December record](../../results/relay/2026-12-27/README.md)
contains the standings and public replays. The [arena metadata](../../results/relay/2026-12-27/arena.json)
identifies the final source. The [live leaderboard](https://www.codingame.com/multiplayer/bot-programming/paper-soccer/leaderboard)
changes as other players submit.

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

The highest rating in the series, 47.13, earned second place. The
winning entry scored 46.62 against a later field. Matchups changed,
some starting lines recurred, and several versions changed more than
one thing at once. These observations cannot isolate the effect of
an individual change.

The game counts are the platform's totals at completion, including
forfeits. Two entries went past 90 games. For each top-five run the local
referee checked replayed actions, terminal status and winners. In the
last run, 82 games ended on the board and eight opponents forfeited.

## Timing and opening preparation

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
The [final standings](../../results/relay/2026-12-27/standings.jpg) show
the 0.28-point margin. The winning program completed all 90 games
without an invalid turn or timeout.

## What changed in local matches

Each pair used the same starting position with the players swapping
seats. The [runner](training/match.cpp) bypasses the opening table and
starts after randomized complete turns. A fixed number of handovers
tests how the algorithm spends search work. An equal time budget also
accounts for the cost of each evaluation.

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

## Throughput on the same board

Each practice comparison ran both implementations on the same position,
alternating which ran first and giving each 77 ms. The rows below come
from separate comparisons, so their percentage gains should be read
individually.

| Change | Decisions | Earlier handovers | Revised handovers | Gain |
| --- | ---: | ---: | ---: | ---: |
| Reuse vertex sums at repeated landings | 47 | 1,323,518 | 1,506,494 | 13.8% |
| Widen integer operations from 16 to 32 bytes on AVX2 | 51 | 1,529,436 | 1,609,272 | 5.2% |
| Vectorize the dense outputs on AVX2 | 50 | 1,740,860 | 2,090,859 | 20.1% |

Two trails ending on the same point can remove different edges. For
the first change, [the search](src/search.hpp) stores a vertex sum for
one route and corrects it for the next. It still includes every new
edge. [Turn 46](strategy.md#one-landing-two-positions) illustrates why
reusing the entire position score would be unsafe. Local fixed-work
checks compared the integer sums directly and the moves in two compiler
builds.

The [dense layer](src/packed.hpp) can add floating-point values in a
different order. A separate comparison on the contest servers checked
825,402 evaluations. Every absolute score change was below 0.000001.
The speed difference varied by architecture. The contest player checks
for AVX2 at runtime and retains a 16-byte fallback.

## Repeating the checks

Use the [how-to guide](how-to.md) to compile the release or compare two
compatible builds on fresh paired seeds. The [training guide](training/README.md)
records the December fit and the [calibration guide](training/calibration/README.md)
covers quantization and decoder checks. The archived results describe
their original participants, positions and clocks. A new match run is
a separate measurement.
