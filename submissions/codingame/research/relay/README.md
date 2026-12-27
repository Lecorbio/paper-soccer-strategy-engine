# Relay development

The [ranked source](../../bots/relay/submission.cpp) is a self-contained
C++20 program. Keep that file and its [recorded digest](../../bots/relay/submission.json)
together. The files here are for experimenting with the player, fitting a
new model and evaluating changes.

## Play with the shipped weights

From the repository root, extract the model from the verified submission
and compile it with the readable engine. The model stays in a local build
directory. This path does not need NumPy or training data.

```bash
r=submissions/codingame/research/relay
out=build/relay-example
mkdir -p "$out"
python3 "$r/snapshot.py" "$out"
clang++ -O3 -std=c++20 -I"$r" -I"$out" "$r/main.cpp" -o "$out/relay"
printf '0\n0\n-\n' | "$out/relay"
```

The program prints one legal kickoff direction. With `-DRELAY_STATS`,
the development build also writes search diagnostics to standard error.
For the exact contest artifact, compile the standalone file directly.

## Engine

| File | Responsibility |
| --- | --- |
| [board.hpp](board.hpp) | Eight directed edge masks, reversible moves, shortest shots and distances in handovers |
| [value.hpp](value.hpp) | Mover-relative feature indexing, reflection and floating-point activations |
| [search.hpp](search.hpp) | Complete-turn enumeration, minimax backup, tactical proofs and the deadline |
| [packed.hpp](packed.hpp) | Sparse integer evaluation and model decoding for the standard network |
| [speed/packed.hpp](speed/packed.hpp) | Calibrated decoder and shared weights across horizontal reflections |
| [main.cpp](main.cpp) | CodinGame input and output |

An evaluation cache checks all four independent edge masks, the ball and
the side on a hash hit. During expansion a repeated edge set can represent
several different orders of the same loop. The generator skips such
duplicates, preserving the original traversal order when widening. The
search rolls back an incomplete batch on timeout. A completed scoring line
outranks any heuristic estimate.

On the next decision the engine replays previously explored replies to its
last move. When the side, ball and remaining edges match, it can reuse the
corresponding subtree. A partial reply set can expand to the full root
budget. The search periodically frees space for new nodes by starting a
fresh tree. When comparing variants, keep the same search object between
moves of one game so each player can benefit from its earlier work.

## Local games

The fast [match runner](match.cpp) takes two self-contained Relay source
files at compile time. It plays both colors of every seed. Its first two
arguments specify work per decision for each bot. Positive values give a
leaf budget and negative values give milliseconds. The last two arguments
select the number of pairs and the starting seed.

```bash
bot="$PWD/submissions/codingame/bots/relay/submission.cpp"
clang++ -O3 -std=c++20 -DFIRST="\"$bot\"" -DSECOND="\"$bot\"" \
  "$r/match.cpp" -o "$out/match"
"$out/match" 5000 2000 12 71000 > "$out/games.txt"
```

The runner starts each pair after two to nine randomized turns, subject to
an early exit for immediate scoring chances. It calls the search directly,
so prepared openings have no effect on these comparisons.
Each row gives the seed, which bot played first (0 for A or 1 for B),
whether A won, the turn count and the moves. Use the independent
[contest referee](../../../../src/codingame/main.cpp) for process-level
timing, protocol and forfeit checks. Always report the budget and group the
two results for a shared opening when estimating uncertainty.

## Fit a new value model

A C++20 compiler and the repository's [Python requirements](../../../../requirements-research.txt)
suffice for the workflow below. Use a fresh output directory for each run.
The small run is a pipeline check. The ranked experiments used millions of
positions and independent streams for validation.

```bash
clang++ -O3 -std=c++20 "$r/selfplay.cpp" -o "$out/play"
clang++ -O3 -std=c++20 -DH1=40 "$r/train.cpp" -o "$out/train"
"$out/play" single "$out/train.dat" 100 2000 10031
"$out/play" single "$out/valid.dat" 20 2000 20063
"$out/train" - "$out/model.bin" 3 0.0007 0 9124566 single \
  "$out/valid.dat" "$out/train.dat"
```

Each 56-byte [record](training.hpp) stores a position, side, turn number
and targets. In single mode, self-play combines search values, a trace
of later decisions, final outcomes and alternative moves. In groups mode
it stores a root and up to three candidate handovers. Training on the
difference between sibling values helps distinguish moves with close scores.

The training arguments select the starting checkpoint (`-` for a new
model), destination, epochs, learning rate, quantization step (0 for
floating point), seed, mode, validation stream and training streams.
Use `groups:1.6` for a relative loss weight of 1.6 on grouped records.
With `groups:0.9:0.9`, the second coefficient adds a ranking term. It
compares the predicted and target differences for each pair of alternatives,
applying `tanh(5 × gap)` to both. Passing a second coefficient, even zero,
also enables an exponential average of the floating weights. Every 64
optimizer updates, the current parameters receive a weight of 0.02 in that
average. Use a quantization step of zero in this mode.

The trainer compares checkpoints using validation error on positions and
on sibling differences. With a positive ranking coefficient, it also adds
0.4 times the fraction of reversed pairs among target gaps larger than 0.02.
The best checkpoint goes to the requested path. The final raw and averaged
versions have the suffixes `.last` and `.ema`. Different builds, CPU targets
and clock limits can change games. The frozen submission is the authority
for the published result.

## Offline supervision

The December experiments generated positions and alternative actions
locally. An independent [reader](teacher.hpp) used Jacek Dermont's public
[QtPaperSoccer model](https://github.com/jdermont/QtPaperSoccer/blob/256ce57c76aefa2410884452342343fe8c951e58/src/256_32_32_net4)
as an offline evaluation function. It scored both horizontal orientations
of a position. Training blended the average with Relay's own search labels.
The competition model started from independently initialized parameters.
No upstream model file, opponent identity or recorded game transcript is
required by the submitted bot.

The optional reader takes the 6,564,992-byte little-endian float32 file
`256_32_32_net4` from revision `256ce57c76aefa2410884452342343fe8c951e58`.
Its SHA-256 is `1e27bfbf9712f09ee2683d769d0ecc7a7de1044f3e1a48d68001e9ddeed7f04b`.
See [NOTICE](../../../../NOTICE.md). To score a local stream with that model,
set `teacher` to its path. This example uses a 92% reference weight.

```bash
clang++ -O3 -std=c++20 "$r/label.cpp" -o "$out/label"
"$out/label" "$teacher" "$out/train.dat" "$out/labelled.dat" 0.92
```

### December training run

The 40-channel model used a series of grouped self-play datasets. The
final fit continued from a checkpoint trained to rank alternatives. Six
new streams with a 92% reference weight and three earlier streams with
an 86% weight provided 3,998,601 records. A separate stream of 429,933
records was reserved for validation. The final seven epochs used seed
`124667`, initial learning rate `0.00011` and `groups:0.9:0.9`.
The selected floating checkpoint had SHA-256
`0f1fe4cdfa95fc9073eb08c78de2b1ad1bc750ae4689d5e5f2534e54e423f9c4`.

The calibrator settings were
`--positions 100000 --layout 740 442 0.36 0.6 0.014`. These settings describe the experiment.
The original training streams are local build outputs. To reproduce
inference with the published weights, use [snapshot.py](snapshot.py).

## Model size

The standard [exporter](export.py) packs a 40 × 32 network. The optional
`--counts` argument takes a feature census of 6,301 little-endian uint64
values and omits unused inputs. Without a census even a small training run
can exceed the site's source limit. After the single-mode example, build
the census and export a complete player as follows.

```bash
clang++ -O3 -std=c++20 -I"$r" "$r/speed/features.cpp" -o "$out/features"
"$out/features" "$out/train.idx" 2 "$out/counts" "$out/train.dat"
python3 "$r/export.py" "$out/model.bin" "$out/ordinary.cpp" --counts "$out/counts"
clang++ -O3 -std=c++20 "$out/ordinary.cpp" -o "$out/ordinary"
printf '0\n0\n-\n' | "$out/ordinary"
```

For a larger fit, include every training stream in the census. Rows absent
from the census are set to zero in the deployed model.

To train a reflection-invariant alternative, compile the trainer with
`-DRELAY_MIRROR`. The two orientations share their
first-layer parameters and two sets of 16 coefficients. Use the
[calibration workflow](speed/README.md) for this model. The two formats
use different decoders. Both include the network in the generated C++,
enforce the source-size limit and check accumulation bounds.
