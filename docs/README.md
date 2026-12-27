# Paper Soccer guides

[Project home](../README.md) · [Bot catalog](../bots/README.md) · [Competition results](../results/README.md)

## Play and understand the game

- [Play and review a game](demo-and-replays.md) in the browser or terminal.
- [Rules and algorithms](algorithms.md) explains rebounds, complete turns, scoring and endgames.
- [Architecture](architecture.md) follows the rules engine from C++ to the browser.

## Study a bot

Start with [Relay’s 19-rebound turn](../bots/relay/strategy.md).
You can [run the winner](../bots/relay/how-to.md), inspect its
[search code](../bots/relay/src/search.hpp) or [train a new model](../bots/relay/training/README.md).

- [Bot catalog](../bots/README.md) lists the 25 standalone contest programs and seven engine players.
- [CodinGame guide](../submissions/codingame/README.md) covers the protocol, generation and build checks.
- [Model guide](../models/README.md) describes the shared checkpoints and input features.

## Results

| Question | Evidence |
| --- | --- |
| Where did each bot place? | [Competition records by date](../results/README.md), including [Relay’s first place on 27 December 2026](../results/relay/2026-12-27/README.md) |
| How did bots compare locally? | [990 contest games](../benchmarks/codingame_leaderboard/README.md) and [4,800 games with demo rules](../benchmarks/flagship_study/REPORT.md) |
| How was Game Review evaluated? | [Calibration and acceptance report](../benchmarks/game_review_gate/REPORT.md) |
| Which ideas worked? | [Research archive](archive/README.md), [experiment catalog](campaigns.md) and [earlier engine comparisons](archive/engine-experiments.md) |

## Development

- [Build and test](development.md) explains the usual workflow and focused checks.
- [Test directory](../tests/README.md) maps checks to the code they cover.
- [Reproducibility](reproducibility.md) covers exact toolchains and benchmark commands.
- [Tooling guide](tooling.md) groups training and evaluation programs by purpose.
- [Historical evidence](history.md) explains how source and record identities are verified.
- [Repository changes](migration.md) maps old paths to the current layout.
