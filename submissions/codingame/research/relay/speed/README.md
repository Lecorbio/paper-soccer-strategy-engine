# Calibrating a symmetric Relay network

The [trainer](../train.cpp) can fit a network that gives the same value to
a position and its horizontal reflection. Both orientations share the
input weights. The second layer combines the two sparse sums, then a
shared set of 16 coefficients produces the final score.

The integer model assigns smaller quantization steps to frequently used
inputs and channels that have more influence on the output. The fitter
uses the covariance between co-occurring features, then refines the weights
using each channel's effect on the output. It includes contributions from
both reflections.

## Quick check

From the repository root, use a C++20 compiler and Python with the
[research dependencies](../../../../../requirements-research.txt).
This smoke test builds four synthetic models, verifies their decoded
weights, checks reflection invariance and rejects a model that could
overflow its integer accumulator.

```bash
r=submissions/codingame/research/relay
python3 "$r/speed/smoke.py"
```

## From local games to a single file

A small example exercises the pipeline. Choose an empty output directory.
For larger runs, use multiple training streams with different seeds and
keep the validation stream separate.

```bash
work=build/relay-fit
mkdir -p "$work"
clang++ -O3 -std=c++20 "$r/selfplay.cpp" -o "$work/play"
clang++ -O3 -std=c++20 -DRELAY_MIRROR -DH1=40 "$r/train.cpp" -o "$work/train"
"$work/play" groups "$work/train.dat" 100 2000 81277
"$work/play" groups "$work/valid.dat" 20 2000 71266
"$work/train" - "$work/model.bin" 3 0.0005 0 9124566 groups:0.9:0.9 \
  "$work/valid.dat" "$work/train.dat"

python3 "$r/speed/prepare.py" "$work/data" --stride 4 \
  --train "$work/train.dat" --validation "$work/valid.dat"
python3 "$r/speed/calibrate.py" "$work/model.bin" "$work/selected" \
  --data "$work/data" --quick
```

Preparation builds native feature and optimization helpers. Use a
directory generated locally by this step. Calibration ignores the target
scores, comparing the decoded network with its own floating checkpoint.
It supports widths of 24, 32, 40, 48 or 64. The unpadded training file
holds `6301 × width + 32 × width + 16` little-endian float32 values.
The first layer is input-major. The second layer stores two sets of
16 coefficients per input channel.

The default mode compares several precision layouts. Use `--quick` for one
layout or `--layout` with the recorded unit, median, alpha, gamma and
regularization in that order. The default approximate target is 97,500
characters. The exporter rejects candidates above 99,999 ASCII characters.
The metadata records the actual size, settings and validation error.

## Verify the result

```bash
clang++ -O3 -std=c++20 -DCOMPILED="\"$PWD/$work/selected.cpp\"" \
  "$r/speed/verify.cpp" -o "$work/verify"
"$work/verify" "$work/selected.bin"
clang++ -O3 -std=c++20 -DCOMPILED="\"$PWD/$work/selected.cpp\"" \
  "$r/speed/accuracy.cpp" -o "$work/accuracy"
"$work/accuracy" "$work/valid.dat"
```

The verifier checks every decoded weight against the padded copy and tests
reflection invariance. The accuracy program uses grouped records and
measures squared error, error in sibling value differences and the
fraction of reversed comparisons with a target gap above 0.02.
Evaluate playing strength separately with paired games.

Each output prefix contains the standalone C++ file, the generated model
header, a JSON report, the decoded weights with 16 extra padding floats,
and the precision shifts. Rebuild the model after a search change using
the saved unit and width from the JSON report.

```bash
read -r unit width < <(python3 -c \
  'import json,sys; d=json.load(open(sys.argv[1])); print(d["unit"],d["width"])' \
  "$work/selected.json")
python3 "$r/speed/export.py" "$work/selected.bin" "$work/repacked.cpp" \
  --unit "$unit" --dims "$width" 32 --shifts "$work/selected.shifts" \
  --copy "$work/repacked.bin"
cmp "$work/selected.bin" "$work/repacked.bin"
```

By default the exporter builds the search from the readable engine files.
The historical competition file may use different local names and formatting
to fit the site limit. To keep an existing engine unchanged, pass a compatible
standalone Relay file to `--sources` in the calibration or export command.
This keeps the bytes outside the embedded model and preserves the search
settings unless `--params` overrides them. The decoder and dimensions must
match. This round trip with the small example checks the entire program.

```bash
python3 "$r/speed/export.py" "$work/selected.bin" "$work/restored.cpp" \
  --unit "$unit" --dims "$width" 32 --shifts "$work/selected.shifts" \
  --sources "$work/selected.cpp"
cmp "$work/selected.cpp" "$work/restored.cpp"
```
