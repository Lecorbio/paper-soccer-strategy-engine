# Relay

[**Play Relay**](https://lecorbio.github.io/paper-soccer-strategy-engine/?opponent=relay) · [Contest source](submission.cpp) · [Strategy](strategy.md) · [Build and play](how-to.md) · [Training](training/README.md) · [Experiments](EXPERIMENTS.md)

Relay finished **first of 263 players** on CodinGame Paper Soccer on
27 December 2026. Playing as Lecorbio, it won 75 of 90 games and scored
46.62, 0.28 points ahead of jacek. The [dated match record](../../results/relay/2026-12-27/README.md)
contains the standings, replays and results from both seats.

## Two trails to the same point

On [turn 46 against jacek](https://www.codingame.com/share-replay/954108089),
Relay could reach the same intersection in three edges or twenty. It took
the long route. That left its opponent five reachable fresh intersections
instead of seventeen. Six turns later, Relay scored.

[See the two routes](strategy.md#one-landing-two-positions) and
[check the numbers from the pitch diagram](how-to.md#reconstruct-turn-46).
The distinction drives Relay's search. Each action includes every mandatory
rebound, and paths that end at the same spot can leave very different games.

## Run the winning bot

On the [website](https://lecorbio.github.io/paper-soccer-strategy-engine/?opponent=relay),
choose a side and start the game. Relay uses the submitted C++ search, embedded
weights and opening book in a background worker. Its clock covers the entire
turn. An instant prepared move counts as a turn. Hardware affects how many
positions it can search, so browser games can differ from the recorded run.

Paste all of [submission.cpp](submission.cpp) into the C++ editor for
[Paper Soccer](https://www.codingame.com/ide/puzzle/paper-soccer), or
compile it from the repository root with a C++20 compiler such as Clang
or GCC. The source includes the model and the opening table.

```sh
mkdir -p build/relay
clang++ -O3 -std=c++20 bots/relay/submission.cpp -o build/relay/contest
printf '0\n0 -\n' | build/relay/contest
```

The expected reply is `6`, a step west. The [how-to guide](how-to.md)
shows the two-player protocol, how to extract the network and how to
compare two builds.

| Goal | Start here |
| --- | --- |
| Understand a decision | [Strategy](strategy.md) and [the readable search](src/search.hpp) |
| Modify the player while keeping its weights | [Extract the embedded model](how-to.md#extract-the-embedded-model) |
| Fit a different network | [Self-play and training](training/README.md) and [symmetric calibration](training/calibration/README.md) |
| Compare changes and interpret the results | [Local matches](how-to.md#compare-two-players) and [experiment history](EXPERIMENTS.md) |
| Check the December result | [Arena record](../../results/relay/2026-12-27/arena.json) and [standings](../../results/relay/2026-12-27/standings.jpg) |

## Verify the submitted file

The 99,984-byte source matched a fresh copy from the editor before
submission. CodinGame identifies that entry by ID `42121201`. The
[descriptor](submission.json) records the local SHA-256. Keep the two
files together when verifying the release.

```sh
node submissions/codingame/tools/generate_submission.mjs relay --check
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2 --target \
  papersoccer_codingame_relay_submission \
  papersoccer_codingame_relay_submission_test
ctest --test-dir build/native -R 'codingame_relay_' --output-on-failure
```

The checker verifies the standalone file's size, local includes and digest.
The [regression suite](submission_test.cpp) compares board legality and
turn distances with the independent engine. It also checks reply reuse,
widening, timeout rollback, repeated landings, both player orientations
and a prepared two-edge continuation. The protocol checks exercise both
starting seats.

The readable [source](src/) and [training tools](training/) support new
experiments. Use the archived contest source when exact file identity
matters.

The [comparison test](tests/parity.py) checks the decoded weights and all 70
opening entries against the submitted program. It runs both implementations on
12 positions at two fixed search budgets, comparing the move, value, work
done and proof status. Fixed budgets keep CPU speed out of the comparison.
The [release test](tests/test_release.py) ties the program and both screenshots
to the dated record.
