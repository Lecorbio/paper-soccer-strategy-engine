[Relay](README.md) · [Strategy](strategy.md) · [Training](training/README.md)

# Run and inspect Relay

Run the examples from the repository root in one shell. They use Bash,
Python 3 and a C++20 compiler supporting 128-bit integers and vector
extensions. GCC and Clang work. The bot itself needs only its compiled
executable. Use a fresh output directory so a previous `weights.hpp`
cannot shadow the model you intend to use.

## Play a few turns

```bash
r=bots/relay
out=build/relay-example
mkdir -p "$out"
clang++ -O3 -std=c++20 "$r/submission.cpp" -o "$out/contest"
printf '0\n0 -\n1 7\n1 7\n' | "$out/contest"
```

The opening table makes this example deterministic. Expect three lines.

```text
6
4
21
```

The first token, `0`, assigns Relay the kickoff and the north goal as
its target. The pair `0 -` means the opponent has yet to move. Each
`1 7` then reports one edge northwest by the opponent. The bot updates
its own board after printing each reply, so send only the opponent's last
turn. The final reply `21` means east followed by northeast, all in one
turn. The [direction table](strategy.md#what-counts-as-one-action)
covers every digit.

To play the other seat, send `1` first and supply the opponent's kickoff.
This example reports a westward opening and gets `5` in reply.

```bash
printf '1\n1 6\n' | "$out/contest"
```

## Extract the embedded model

Use the [snapshot tool](src/snapshot.py) to experiment with the same
weights. It checks the SHA-256 of `submission.cpp` against
[submission.json](submission.json) before writing an include file.
This step uses Python's standard library. The network stays local to the
build directory.

```bash
python3 "$r/src/snapshot.py" "$out"
grep -E '^(using Model|par=)' "$out/weights.hpp"
clang++ -O3 -std=c++20 -DRELAY_STATS -I"$r/src" -I"$out" \
  "$r/src/main.cpp" -o "$out/readable"
printf '0\n0 -\n1 7\n1 7\n' | "$out/readable"
```

The extracted header contains the original encoded network, its scale
factors and the search parameters loaded by `init`. For submission
`42121201` the two lines above are

```text
using Model=Packed<40,32>;
par={0.22f,0.253f,0.11f,864,1500};
```

The fields set exploration, the initial bonus for an unvisited action,
the weight of visits in the final choice, the maximum non-root width
and the root width. [The decoder](src/packed.hpp) reconstructs the
integer rows and dense weights in memory. `weights.hpp` is a C++ header.
The [trainer](training/README.md) accepts floating-point checkpoints.

The opening above should still print `6`, `4` and `21`. To exercise search,
try an opening outside the prepared table.

```bash
printf '1\n1 1\n' | "$out/readable"
```

Standard output contains only the turn. With `-DRELAY_STATS`, standard
error also shows handovers considered (`n`), expansions (`exp`), root
value (`score`), retained root children (`width`) and tree size (`search`).
Opening hits bypass the search and these diagnostics. Different CPUs
can examine different numbers of positions before the deadline.

To inspect another compatible Relay release, pass `--release DIR` to the
snapshot tool. That directory must contain both `submission.cpp` and its
matching descriptor. The [verification commands](README.md#verify-the-submitted-file)
check the exact contest artifact. Rebuilding the readable engine preserves
the extracted payload while allowing source formatting and diagnostic
code to differ.

## Compare two players

[The match runner](training/match.cpp) compiles two standalone Relay
sources into one executable. The example uses the same player twice with
different budgets. Set `b` to an experimental standalone source to test a
change.

```bash
a="$PWD/$r/submission.cpp"
b="$a"
clang++ -O3 -std=c++20 -DFIRST="\"$a\"" -DSECOND="\"$b\"" \
  "$r/training/match.cpp" -o "$out/match"
"$out/match" 5000 2000 12 71000 > "$out/games.txt"
wc -l "$out/games.txt"
```

There should be 24 games. The first two arguments set the work budgets
for A and B. Positive values request that many handovers per decision.
A search can finish an expansion past its budget or stop earlier on a
proof. Negative values select milliseconds, so `-20 -20` gives both
players 20 ms. The last two arguments set the pair count and starting
seed.

Each row contains the seed, A's seat (`0` first, `1` second), A's win
indicator, the turn count and a slash-separated game. The runner picks
two to nine random opening turns, stopping early to avoid immediate wins,
and swaps seats on the same prefix. It calls `Search::play` directly,
bypassing the opening book. Treat the pair as the sampling unit when
estimating uncertainty.

### Check the protocol and clock

The [independent referee](../../src/codingame/main.cpp) validates
complete turns. It can also run the two executables as separate processes
and report a forfeit for an invalid response or a timeout.

```bash
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --parallel 2 --target papersoccer_codingame_referee
ref=build/native/papersoccer_codingame_referee
"$ref" --validate-transcript '6/7/4/7/21' --allow-incomplete
"$ref" --player-one "$out/contest" --player-two "$out/readable" \
  --player-one-id original --player-two-id readable > "$out/game.json"
```

The transcript check should accept five actions and six edges. Inspect
`outcome` in `game.json` for the match's winner and termination reason.
One local game exercises the protocol. Use multiple paired games to
assess strength.

## Reconstruct turn 46

The [public diagram](../../results/relay/2026-12-27/turn-46.svg) contains
the old trail in gray and the chosen trail in green. This example reads
their coordinates locally. It undoes the rotation by mapping an upward
step in the diagram to east on the board, and a rightward step to south.
The grid spacing in the SVG is 40 units.

```bash
diagram=results/relay/2026-12-27/turn-46.svg
python3 - "$diagram" <<'PY' > "$out/trails.txt"
from sys import argv
from xml.etree import ElementTree

paths = ElementTree.parse(argv[1]).findall(".//{*}polyline")
steps = [(0,-1), (1,-1), (1,0), (1,1), (0,1), (-1,1), (-1,0), (-1,-1)]
for line in (paths[0], next(p for p in paths if p.get("stroke") == "#55e8b3")):
    points = [tuple(map(int, p.split(","))) for p in line.get("points").split()]
    print("".join(str(steps.index(((y-v)//40, (u-x)//40)))
                  for (x,y), (u,v) in zip(points, points[1:])))
PY
```

Now build a small reader with [Relay's board](src/board.hpp). It replays
the first 104 edges, counts handovers and checks both candidate turns from
identical copies of the board. A reachable fresh point appears in distance
band one and has yet to be marked. The cheapest northward route is the
first band containing any point of the north goal.

```bash
clang++ -O2 -std=c++20 -I"$r/src" -x c++ - -o "$out/turn46" <<'CPP'
#include "board.hpp"
using namespace relay;
int main() {
  Board start;
  std::string prefix, played;
  if (!(std::cin >> prefix >> played)) return 1;
  int turns = 0;
  for (char c : prefix) {
    int d = c - '0';
    if (unsigned(d) >= 8 || !(start.open[start.p] >> d & 1)) return 2;
    turns += !start.bounce(start.p + jump[d]);
    start.push(d);
    if (goal(start.p) >= 0 || !start.open[start.p]) return 3;
  }
  if (turns != 45 || start.used != 104) return 4;
  for (const auto& route : {std::string("534"), played}) {
    Board b = start;
    if (!b.play(route)) return 5;
    auto layers = b.distances();
    int d = 0;
    while (d < 7 && !(layers[d] & north)) ++d;
    std::cout << route << "  " << b.p % 9 << ',' << b.p / 9 << "  "
              << pop(layers[1] & ~(b.marked | nets)) << "  " << d << '\n';
  }
}
CPP
"$out/turn46" < "$out/trails.txt"
```

The four columns are the trail, landing, number of reachable fresh points
and fresh-point distance to the north goal.

```text
534  5,10  17  1
32177750146335574423  5,10  5  3
```

[Read why this matters to the search](strategy.md#one-landing-two-positions).
