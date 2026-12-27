[Relay](../../README.md) · [Training guide](../README.md) · [How the network works](../../strategy.md#what-the-network-sees)

# Calibrate a symmetric Relay network

The winning player shares its learned input weights across horizontal
reflections. Calibration converts a floating checkpoint into the
integers used by the [decoder](../../src/packed.hpp). The fitter
allocates finer steps to common features and influential channels. It
uses the covariance between rows that appear together and refines the
weights using the sensitivity of the output to each channel.

## Quick check

Run the examples in one Bash shell from the repository root with a
C++20 compiler and the [research dependency](../../../../requirements-research.txt)
available to `python3`.

```bash
r=bots/relay
t="$r/training"
c="$t/calibration"
python3 "$c/smoke.py"
```

This builds four synthetic models, verifies their decoded weights, checks
horizontal reflection and confirms that the exporter rejects an unsafe
integer accumulator. It needs no game data.

## From local games to a single file

Choose an empty output directory. This example trains a small model on
grouped positions. The shipped actor generates the games. Its own
network is separate from the newly initialized model that learns from
those positions.

```bash
work=build/relay-fit
mkdir -p "$work"
clang++ -O3 -std=c++20 "$t/selfplay.cpp" -o "$work/play"
clang++ -O3 -std=c++20 -I"$r/src" -DRELAY_MIRROR -DH1=40 \
  "$t/train.cpp" -o "$work/train"
"$work/play" groups "$work/train.dat" 100 2000 81277
"$work/play" groups "$work/valid.dat" 20 2000 71266
"$work/train" - "$work/model.bin" 3 0.0005 0 9124566 groups:0.9:0.9 \
  "$work/valid.dat" "$work/train.dat"
```

The [trainer](../train.cpp) stores `6301 × H + 32 × H + 16` little-endian
float32 values in `model.bin`. The first layer is input-major. Two sets
of 16 coefficients for each of the `H` channels combine the reflected
and original sums. Sixteen shared output coefficients produce the score.
The calibrator accepts widths of 24, 32, 40, 48 or 64.

### Choose the integer representation

```bash
params='0.22f,0.253f,0.11f,864,1500'
python3 "$c/prepare.py" "$work/data" --stride 4 \
  --train "$work/train.dat" --validation "$work/valid.dat"
python3 "$c/calibrate.py" "$work/model.bin" "$work/selected" \
  --data "$work/data" --params "$params" --quick
```

[Preparation](prepare.py) builds the native helpers and records which
features occur in the training positions. Use the directory you just
generated, since calibration loads the compiled kernels from it. Supply
all training streams after `--train`. Keep validation separate.

[Calibration](calibrate.py) compares decoded scores to the floating
checkpoint's predictions. It ignores the game labels. The `--quick`
flag selects one precision layout. Omit it to explore multiple layouts,
or use `--layout UNIT MEDIAN ALPHA GAMMA REG` for a recorded layout.
The approximate target is 97,500 characters. The exporter rejects a
program above 99,999 ASCII characters.

The example supplies the contest search parameters explicitly. The
readable-source exporter otherwise defaults to an unvisited bonus of
0.23 and a non-root width of 512. The winning program used 0.253 and
864. A new model can change the best search settings.

## Verify the result

```bash
selected="$(cd "$work" && pwd)/selected.cpp"
clang++ -O3 -std=c++20 -DCOMPILED="\"$selected\"" \
  "$c/verify.cpp" -o "$work/verify"
"$work/verify" "$work/selected.bin"
clang++ -O3 -std=c++20 -DCOMPILED="\"$selected\"" \
  "$c/accuracy.cpp" -o "$work/accuracy"
"$work/accuracy" "$work/valid.dat"
```

[The verifier](verify.cpp) checks the decoded weights against a padded
copy and compares both reflections of random positions.
[The accuracy check](accuracy.cpp) measures position error,
sibling-difference error and the fraction of reversed pairs among
target gaps above 0.02 in magnitude. It needs a grouped stream.
Use [paired games](../../how-to.md#compare-two-players) to measure
the effect on playing strength.

| Output | Use |
| --- | --- |
| `selected.cpp` | Standalone player with this model and search |
| `selected.hpp` | Embedded model and initialization code |
| `selected.json` | Width, scaling, size, calibration error and source digest |
| `selected.bin` | Reconstructed weights with 16 extra padding floats for export |
| `selected.shifts` | Per-row and per-channel precision choices |

Keep `model.bin` if you intend to resume training. The padded
`selected.bin` is for verification and repacking.

## Repack after changing the search

The [exporter](export.py) can combine the selected weights with the
current readable sources. Use the scale and width from the JSON report.

```bash
read -r unit width < <(python3 -c \
  'import json,sys; d=json.load(open(sys.argv[1])); print(d["unit"],d["width"])' \
  "$work/selected.json")
python3 "$c/export.py" "$work/selected.bin" "$work/repacked.cpp" \
  --unit "$unit" --dims "$width" 32 --shifts "$work/selected.shifts" \
  --params "$params" --copy "$work/repacked.bin"
cmp "$work/selected.bin" "$work/repacked.bin"
```

To keep an existing compatible engine byte-for-byte, pass its standalone
source to `--sources` during calibration or export. This replaces only
the model block and keeps the original search settings unless `--params`
overrides them. The decoder and dimensions must match. With the same
weights and engine the following comparison should be silent.

```bash
python3 "$c/export.py" "$work/selected.bin" "$work/restored.cpp" \
  --unit "$unit" --dims "$width" 32 --shifts "$work/selected.shifts" \
  --sources "$work/selected.cpp"
cmp "$work/selected.cpp" "$work/restored.cpp"
```

For the December submission, use [the snapshot workflow](../../how-to.md#extract-the-embedded-model)
to recover the recorded payload. The readable engine and the compact
competition source differ in formatting and local names.
