# Paper Soccer Strategy Engine

[![CI and Pages](https://github.com/Lecorbio/paper-soccer-strategy-engine/actions/workflows/pages.yml/badge.svg)](https://github.com/Lecorbio/paper-soccer-strategy-engine/actions/workflows/pages.yml)
[![MIT License](https://img.shields.io/github/license/Lecorbio/paper-soccer-strategy-engine)](LICENSE)

Play paper soccer in the browser, follow a C++20 engine through a chain of
rebounds, or pit standalone CodinGame bots against each other.

**[Play the demo](https://lecorbio.github.io/paper-soccer-strategy-engine/)**
· **[Explore the bots](submissions/codingame/bots/README.md)**
· **[Compare dated results](results/README.md)**
· **[Read the documentation](docs/README.md)**

## 🏆 First place on CodinGame

[**Relay**](results/relay/2026-12-27/README.md) ranked **1st of 263** in Paper Soccer
on 27 December 2026. Playing as **Lecorbio**, it won **75 of 90 games** (83.3%)
and edged out jacek by **0.28 points**.

<p align="center">
  <a href="results/relay/2026-12-27/README.md"><img src="results/relay/2026-12-27/standings.jpg" alt="CodinGame Paper Soccer standings on 27 December 2026. Lecorbio leads with 46.62, followed by jacek with 46.34, Yizhi1026 with 43.83 and Miek93 with 43.26." width="700"></a>
</p>

<p align="center">
  <a href="results/relay/2026-12-27/README.md"><strong>Leaderboard and match record</strong></a> ·
  <a href="https://www.codingame.com/share-replay/954108089">Watch Relay beat the runner-up</a> ·
  <a href="results/relay/2026-12-27/README.md#from-21st-to-first">From 21st to first</a>
</p>

## Play and review a game

[Open the demo](https://lecorbio.github.io/paper-soccer-strategy-engine/)
to play against the engine. Step back through the move history to see which
turns it considered and where the evaluation changed.

![Paper Soccer match with the board, move history, and search diagnostics](docs/assets/expert-game.png)

## Inside the engine

Paper soccer adds a twist to ordinary turn-based search: touching a used vertex
or the boundary keeps possession. A single turn can therefore contain a long
sequence of rebounds. The engine searches those complete turns while one shared
rules implementation handles legal moves, goals, and blocked positions.

- **Search:** possession-aware alpha-beta, Monte Carlo tree search, neural
  evaluation, and exact endgame solving.
- **Game Review:** replay validation, complete-turn alternatives, and estimated
  decision quality with separate fast and deep analysis.
- **Contest bots:** 25 standalone implementations, including learned evaluators,
  proof search, and move-ordering experiments.
- **Evaluation:** deterministic openings, color-swapped matches, bounded process
  execution, and reproducible benchmark reports.

```mermaid
flowchart LR
    Native[CLI and arena] --> Core[C++ rules and game state]
    Browser[Browser game] --> Wasm[WebAssembly bridge]
    Wasm --> Core
    Core --> Search[Search and evaluation]
    Contest[Standalone bots] --> Referee[Native contest referee]
    Referee --> Core
    Referee --> Results[Match reports]
```

The browser and native tools share the same engine. Contest matches run the
actual standalone programs through a referee configured for CodinGame rules. See the
[architecture](docs/architecture.md) for the boundaries and
[algorithms](docs/algorithms.md) for the search details.

## Build and play

For the native engine, install CMake 3.20+ and a C++20 compiler:

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target papersoccer_cli papersoccer_tests -j2
ctest --test-dir build/native -R '^papersoccer_tests$' --output-on-failure
./build/native/papersoccer_cli
```

The checked-in WebAssembly modules also let you open `web/index.html` directly
in a browser. The [demo and replay guide](docs/demo-and-replays.md) covers play,
review, and replay export.

The full development suite also needs Node.js 18+, Python 3.12–3.14, Chrome or
Chromium, and the pinned research dependency:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-research.txt
PAPERSOCCER_BUILD_JOBS=2 ./scripts/build-and-test.sh
```

See [development](docs/development.md) for focused checks and
[reproducibility](docs/reproducibility.md) for toolchains and generated artifacts.

## Results

| Comparison | Recorded result |
| --- | --- |
| [Relay on CodinGame](results/relay/2026-12-27/README.md) | Rank 1 of 263 on 27 December 2026. [Standalone bot](submissions/codingame/bots/relay/README.md) |
| [Quantized alpha-beta on CodinGame](submissions/codingame/bots/quantized_alpha_beta/README.md) | Rank 2 of 212 on 9 October 2026. |
| [Four-bot study](benchmarks/flagship_study/REPORT.md) | 4,800 games from 2,400 color-swapped opening pairs under demo rules. |
| [Local contest leaderboard](benchmarks/codingame_leaderboard/README.md) | 990 protocol-faithful games across a frozen 22-bot roster. |
| [Game Review evaluation](benchmarks/game_review_gate/REPORT.md) | Selected the deep 400k-node analysis profile with native and WebAssembly checks. |

Platform ranks are dated observations. The local leaderboard uses its own
frozen roster and scoring model. Completed
training experiments, including negative results, are indexed in the
[research archive](docs/archive/README.md).

## Find your way around

| Directory | Contents |
| --- | --- |
| `include/`, `src/` | C++ rules, search, bots, match runners, and browser bridges. |
| `submissions/codingame/bots/` | Standalone contest bots and their tests. |
| `tests/`, `cmake/` | Test suites and build configuration. |
| `tools/`, `scripts/` | Training, data validation, and build tools. |
| `models/`, `benchmarks/` | Model records, benchmark data, and reports. |
| `web/` | Static browser game, review interface, and result pages. |
| `docs/` | Engine guides, development instructions, and research history. |
| `results/` | Local experiment output and selected historical records. |

The [documentation index](docs/README.md) provides four starting points:
**Engine**, **Bots**, **Results**, and **Development**.

## License

Source and documentation are available under the [MIT License](LICENSE).
See [NOTICE](NOTICE.md) for third-party attribution and artifact licenses.
