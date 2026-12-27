# Finding files after the cleanup

[Project home](../README.md) · [Bots](../bots/README.md) · [Results](../results/README.md) · [Research](archive/README.md)

Start with the bot’s name to find its implementation. Start with the date to
verify a competition result. A bot can have several dated results even when
the submitted program stayed the same.

## Where files moved

| Former location | Current location |
| --- | --- |
| `submissions/codingame/bots/<id>/` | [bots/](../bots/README.md), with the original contest IDs |
| `src/bots/alpha_beta/` | [bots/engine_alpha_beta/](../bots/engine_alpha_beta/README.md). [bots/alpha_beta/](../bots/alpha_beta/README.md) is the contest player. |
| Other players under `src/bots/` | [Engine bots](../bots/README.md#engine-bots), with their native tests in `tests/` inside each bot folder |
| DeepTurnSearch player in `src/analysis/` | [bots/deep_turn_search/](../bots/deep_turn_search/README.md). The analyzer remains in `src/analysis/`. |
| Shared factory and tactical primitives in `src/bots/` | [src/engine/](../src/engine/bot.cpp) |
| `submissions/codingame/research/relay/` | [Readable engine](../bots/relay/how-to.md), [training tools](../bots/relay/training/README.md) and [calibration](../bots/relay/training/calibration/README.md) |
| `docs/results/relay/` | [Relay on 27 December 2026](../results/relay/2026-12-27/README.md) |
| Standings under `quantized_alpha_beta/` | [27 September 2026](../results/quantized_alpha_beta/2026-09-27/README.md) and [9 October 2026](../results/quantized_alpha_beta/2026-10-09/README.md) |
| `docs/bots/` | Each bot’s overview or strategy guide, linked from the [catalog](../bots/README.md) |
| `benchmarks/game_review_gate/results/` | [Game Review phase summaries](../benchmarks/game_review_gate/phases/) with original JSON and source identities |
| Completed studies under `docs/` | [Research archive by subject](archive/README.md) |

For a bookmark that names an old file, open the
[public tree before the move](https://github.com/Lecorbio/paper-soccer-strategy-engine/tree/a3ffe1eb64a69446b89fdeb9e644882e485e2731)
and follow the original path. That version contains the December leaderboard.
The [full Relay implementation](../bots/relay/README.md) is in the current tree.

## Working with historical evidence

Use the [competition index](../results/README.md) for platform results.
Local benchmarks have their own rules, roster and scoring. The original
[22-bot tournament](../benchmarks/codingame_leaderboard/README.md) keeps
all 990 games and its original source hashes.

Some historical records include filenames in the data they verify. The
readers translate known old paths when locating today’s files. The promotion
checker reconstructs a temporary input directory so the original validator
can still compare those artifacts byte for byte. Run it from the project root.

```sh
python3 submissions/codingame/tools/check_promotion.py --bot all_depth_proof
```

[Versioned research programs](tooling.md) and [historical collections](history.md)
stay at their recorded paths when other studies verify their source or import
them by name. Keep the original inputs and their recorded identifiers together.
For new work, follow [Adding a bot](../bots/README.md#adding-a-bot) and
[Adding an observation](../results/README.md#adding-an-observation).
