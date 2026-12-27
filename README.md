# Paper Soccer Strategy Engine

[![CI and Pages](https://github.com/Lecorbio/paper-soccer-strategy-engine/actions/workflows/pages.yml/badge.svg)](https://github.com/Lecorbio/paper-soccer-strategy-engine/actions/workflows/pages.yml)
[![MIT License](https://img.shields.io/github/license/Lecorbio/paper-soccer-strategy-engine)](LICENSE)

A C++20 engine for paper soccer. A rebound keeps the ball in play, so a single
turn can cross the pitch several times. Play against the engine, step through
its decisions, or run matches between bots.

**[Play in your browser](https://lecorbio.github.io/paper-soccer-strategy-engine/)**
· **[Browse the bots](bots/README.md)**
· **[Compare results](results/README.md)**
· **[Read the guides](docs/README.md)**

## 🏆 First on CodinGame · 27 December 2026

[**Relay**](bots/relay/README.md) ranked **1st of 263** in Paper Soccer.
Playing as Lecorbio, it won **75 of 90 games** and scored **46.62**,
finishing 0.28 points ahead of jacek.

<p align="center">
  <a href="results/relay/2026-12-27/README.md"><img src="results/relay/2026-12-27/standings.jpg" alt="CodinGame Paper Soccer on 27 December 2026. Lecorbio leads with 46.62, followed by jacek at 46.34, Yizhi1026 at 43.83 and Miek93 at 43.26." width="700"></a>
</p>

<p align="center">
  <a href="https://lecorbio.github.io/paper-soccer-strategy-engine/?opponent=relay"><strong>Play Relay</strong></a> ·
  <a href="bots/relay/submission.cpp"><strong>Winning C++ program</strong></a> ·
  <a href="bots/relay/strategy.md">How Relay plays</a> ·
  <a href="results/relay/2026-12-27/README.md">Standings and replays</a>
</p>

On [turn 46 against jacek](https://www.codingame.com/share-replay/954108089),
Relay took 19 rebounds to reach a point it could have reached in three steps.
[See how the longer route cut off replies](bots/relay/strategy.md#one-landing-two-positions).

## Explore the project

| I want to… | Start here |
| --- | --- |
| Play or review a game | [Demo and replay guide](docs/demo-and-replays.md) |
| Run a bot | [25 standalone entries and seven engine players](bots/README.md) |
| Train a model | [Relay’s self-play and training examples](bots/relay/training/README.md) |
| Check a competition result | [Dated standings and source records](results/README.md) |
| Compare bots on the same openings | [Local tournaments and benchmarks](benchmarks/README.md) |
| Understand the engine | [Rules and algorithms](docs/algorithms.md) · [Architecture](docs/architecture.md) |
| Find an earlier experiment | [Research archive](docs/archive/README.md) · [Repository changes](docs/migration.md) |

## Build and play

Use CMake 3.20 or newer and a C++20 compiler from the repository root.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target papersoccer_cli papersoccer_tests -j2
ctest --test-dir build/native -R '^papersoccer_tests$' --output-on-failure
./build/native/papersoccer_cli
```

For local play, open [web/index.html](web/index.html) or [serve the site over HTTP](docs/demo-and-replays.md#run-the-browser-locally) to enable Relay.

<details>
<summary>Preview the browser and move history</summary>

![Paper Soccer board, move history and search diagnostics](docs/assets/expert-game.png)

</details>

For the full suite, follow [development setup](docs/development.md#build-and-test).
The [reproducibility guide](docs/reproducibility.md) covers toolchains and generated artifacts.

## License

Source and documentation are available under the [MIT License](LICENSE).
See [NOTICE](NOTICE.md) for third-party attribution and artifact licenses.
