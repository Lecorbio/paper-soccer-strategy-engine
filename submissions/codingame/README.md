# CodinGame bots

Standalone C++20 bots for [Paper Soccer on CodinGame](https://www.codingame.com/multiplayer/bot-programming/paper-soccer),
from complete-turn alpha-beta search to neural tree search and exact rebound
proofs. Each bot has its own source, tests, and design notes.

Start with **[Relay](../../bots/relay/README.md)**, which finished calibration at
**[rank 1 of 263](../../results/relay/2026-12-27/README.md)** on **27 December 2026**. It uses progressive widening and a
compact network trained on self-play positions. Its
[research tools](../../bots/relay/training/README.md) include a native match runner,
training and model compression.

[Quantized alpha-beta](../../bots/quantized_alpha_beta/README.md) reached
**[rank 2 of 212 players](../../results/quantized_alpha_beta/2026-10-09/README.md)** on **9 October 2026**.
Its [standalone source](../../bots/quantized_alpha_beta/submission.cpp)
is 99,032 ASCII characters and uses a four-bit value network with complete-turn
alpha-beta search. The earlier
[27 September record](../../results/quantized_alpha_beta/2026-09-27/README.md)
contains the same source. These results are dated observations. Ratings and
positions change as more games finish.

**[Browse all 25 bots](../../bots/README.md)** ·
**[Local comparison results](../../benchmarks/codingame_leaderboard/README.md)** ·
**[Generation and protocol tools](tools/README.md)**

## Layout

| Location | Purpose |
| --- | --- |
| [bots/](../../bots/README.md) | Find a standalone program, its tests and strategy notes. |
| [results/](../../results/README.md) | Look up a competition result by bot and date. |
| [tools/](tools/README.md) | Check a submission or validate the contest protocol. |
| [promotion/](promotion/README.md) | Inspect preserved comparison inputs. Use the [current checker](tools/README.md#frozen-promotion-contract-validation) for this checkout. |
| [research/focused-network/](research/focused-network/template.cpp) | Study the original shared network experiment template. |

Most bots pair maintained implementation files with a generated
`submission.cpp`. Quantized alpha-beta and Relay preserve exact standalone
snapshots with source identity checks. See the
[bot directory guide](../../bots/README.md#working-with-a-bot) for the distinction.

## Build and test

Run these commands from the repository root after the
[project setup](../../docs/development.md#build-and-test):

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2 --target \
  papersoccer_codingame_relay_submission papersoccer_codingame_relay_submission_test
ctest --test-dir build/native -R codingame_relay_ --output-on-failure
```

Each bot page gives its own focused checks. For the complete project suite,
run `PAPERSOCCER_BUILD_JOBS=2 ./scripts/build-and-test.sh`.

## Reading the results

The [bot catalog](../../bots/README.md) distinguishes historical platform ranks,
local match results, and experiments that did not pass their comparison gates.
The frozen local leaderboard compares 22 bots under the same contest rules.
Relay, Quantized alpha-beta and Compact value minimax build separately
outside that roster. Adding a bot to the project does not add a result to the
frozen tournament.

The browser's `Rank5DerivedBot` is an adapter of the historical replay-guided
alpha-beta bot. Its rules and work limits differ from CodinGame, so platform
ranks do not transfer to the demo.

## Historical evidence

Source snapshots, frozen reports, seeds, and recorded game identities retain
their original bytes. Bot-specific records are linked from each bot page;
cross-tool research records remain at their original paths. The
[history guide](../../docs/history.md) explains those boundaries, and the
[campaign catalog](../../docs/campaigns.md) records completed work.
