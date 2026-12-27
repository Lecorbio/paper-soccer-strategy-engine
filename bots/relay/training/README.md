[Relay](../README.md) · [Strategy](../strategy.md) · [Symmetric calibration](calibration/README.md)

# Train a Relay value model

To run the published model, [extract its weights](../how-to.md#extract-the-embedded-model).
Training is only needed to fit a different player. The examples below
exercise the full path from local games to a single C++ file.

| Task | Tools |
| --- | --- |
| Generate positions with the actual contest player | [selfplay.cpp](selfplay.cpp) and [training.hpp](training.hpp) |
| Add optional reference evaluations | [label.cpp](label.cpp) and [teacher.hpp](teacher.hpp) |
| Fit a checkpoint | [train.cpp](train.cpp) |
| Export a simple single-orientation network | [export.py](export.py) and [plain decoder](../src/plain_packed.hpp) |
| Fit and export the same architecture as the winning network | [Calibration guide](calibration/README.md) and [symmetric decoder](../src/packed.hpp) |
| Compare standalone players | [match.cpp](match.cpp) and [paired-game instructions](../how-to.md#compare-two-players) |

## A first training run

Use Bash from the repository root, a C++20 compiler and a Python
environment with the [pinned research dependency](../../../requirements-research.txt).
Choose a fresh output directory for each run. Self-play refuses to overwrite
existing streams.

```bash
r=bots/relay
t="$r/training"
out=build/relay-single
mkdir -p "$out"
clang++ -O3 -std=c++20 "$t/selfplay.cpp" -o "$out/play"
clang++ -O3 -std=c++20 -I"$r/src" -DH1=40 "$t/train.cpp" -o "$out/train"
"$out/play" single "$out/train.dat" 100 2000 10031
"$out/play" single "$out/valid.dat" 20 2000 20063
"$out/train" - "$out/model.bin" 3 0.0007 0 9124566 single \
  "$out/valid.dat" "$out/train.dat"
```

The self-play arguments select the recording mode, output file, number
of games, work per decision and seed. The generator varies exploration
and opening choices. It includes [the standalone player](../submission.cpp)
at compile time. To use a different compatible Relay player, define
`RELAY_ACTOR` as a quoted source path when compiling `selfplay.cpp`.

The trainer uses minibatch AdamW. The arguments above ask for a new
initialization (`-`), a destination, three epochs, initial learning rate
0.0007, floating-point training (quantization step zero), seed 9124566,
and individual samples. Supply the validation file first, followed by
one or more training files. Separate seeds keep the data streams
independent. Identical positions, especially near kickoff, can still occur.

### Export and run the player

A feature census records how often each of the 6,301 input rows occurs.
The exporter can omit rows with zero counts. Include all training streams
so that a row seen only in a later stream is retained.

```bash
clang++ -O3 -std=c++20 -I"$r/src" "$t/calibration/features.cpp" -o "$out/features"
"$out/features" "$out/train.idx" 2 "$out/counts" "$out/train.dat"
python3 "$t/export.py" "$out/model.bin" "$out/ordinary.cpp" --counts "$out/counts"
clang++ -O3 -std=c++20 "$out/ordinary.cpp" -o "$out/ordinary"
printf '0\n0 -\n' | "$out/ordinary"
```

Here `2` keeps every second position in the index. The census still
covers every position and its reflection. It contains 6,301 little-endian
64-bit counts. The reported byte count applies to the complete source.
A different training run can exceed the 99,999-byte limit. The exporter
checks the size before writing the file.

The kickoff answer `6` exercises the opening table. For evidence about
the fitted network, [compare players](../how-to.md#compare-two-players)
from varied positions. This short run is intended to check the pipeline.

## Reading the training data

Each [56-byte record](training.hpp) stores five words of occupied edges,
the ball index, side, turn number, a signed result or group marker, and
three float32 values for the estimate, training target and weight.
Use matching native layouts when moving binary streams between machines.

- **Single positions.** Search scores, later decisions and final outcomes
  contribute to the target. An exploratory choice reduces confidence in
  the later trace. Some alternative moves get separate, lower-weight rows.
- **Groups.** A root is followed by up to three candidate handovers.
  The root's marker gives the group size including the root. The following
  records carry `-1`, `-2` and `-3` in order. The children all use the
  receiver's perspective, so their values can be compared directly.
  Keep a group together when splitting data.

The [mirror training example](calibration/README.md#from-local-games-to-a-single-file)
uses `-DRELAY_MIRROR` and `groups:0.9:0.9`. In grouped mode the first
coefficient weights errors relative to the sibling mean. An optional
second coefficient weights disagreements in pairwise order. The trainer
applies `tanh(5 × gap)` to each predicted and target difference. Close
decisions can therefore affect learning even when all alternatives have
similar absolute scores.

Providing the second coefficient, even zero, also enables exponential
averaging. Every 64 optimizer updates the new parameters contribute 2%
to the running average. Use a zero quantization step in this mode.
Validation compares the raw and averaged parameters using position
error plus sibling-difference error. With a positive ranking coefficient
it adds 0.4 times the fraction of reversed pairs among target gaps above
0.02 in magnitude. The selected checkpoint goes to the requested path,
with final raw and averaged versions in `.last` and `.ema` when applicable.

## Optional offline supervision

The December experiments used Jacek Dermont's public
[QtPaperSoccer model](https://github.com/jdermont/QtPaperSoccer/blob/256ce57c76aefa2410884452342343fe8c951e58/src/256_32_32_net4)
to evaluate locally generated positions. [The adapter](teacher.hpp)
converts the graph numbering and attacking direction. [The labeler](label.cpp)
averages scores for both horizontal orientations and blends the result
with Relay's own target. Relay's network started from independently
initialized parameters. The submitted program runs entirely on its own
weights. See [NOTICE](../../../NOTICE.md) for attribution.

If you have the upstream `256_32_32_net4` file, set `teacher` to its
path. The reference file is 6,564,992 bytes of little-endian float32
data from revision `256ce57c76aefa2410884452342343fe8c951e58`. Its SHA-256
is `1e27bfbf9712f09ee2683d769d0ecc7a7de1044f3e1a48d68001e9ddeed7f04b`.

```bash
clang++ -O3 -std=c++20 -I"$r/src" "$t/label.cpp" -o "$out/label"
"$out/label" "$teacher" "$out/train.dat" "$out/labelled.dat" 0.92
```

This creates a separate stream with a 92% reference contribution. The
original stream is unchanged. For a supervised experiment, apply the
same labeling procedure to the independent validation stream.

## December training run

The contest network shared 40 input channels across horizontal reflections.
Its final fit continued from a checkpoint already trained to rank alternatives.

| Setting | Recorded value |
| --- | --- |
| Training data | 3,998,601 records across six streams with 92% reference weight and three earlier streams with 86% |
| Validation data | 429,933 records in a separate stream |
| Final training | Seven epochs, seed `124667`, initial learning rate `0.00011`, `groups:0.9:0.9` |
| Floating checkpoint SHA-256 | `0f1fe4cdfa95fc9073eb08c78de2b1ad1bc750ae4689d5e5f2534e54e423f9c4` |
| Calibration | `--positions 100000 --layout 740 442 0.36 0.6 0.014` |

These settings document how the network was made. The original training
streams and initial checkpoint for the last fit were local experiment
outputs. A fresh run will produce a different network. The public
[submission](../submission.cpp) contains the deployed integer weights and
search settings needed to reproduce inference.
