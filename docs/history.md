# Historical evidence

The current guides organize the repository; frozen records describe what was
actually run. Do not rewrite an old result to fit a newer implementation or
interpret a diagnostic as a passing qualification.

## Recorded public results

[Relay](../results/relay/2026-12-27/README.md) reached **rank 1 of 263** on 27 December 2026
with 75 wins in 90 games. The [rank display](../results/relay/2026-12-27/leaderboard.jpg)
records the field size. The [standings](../results/relay/2026-12-27/standings.jpg) show the
top four players and their ratings. The [arena record](../results/relay/2026-12-27/arena.json)
ties both images and the source digest to submission `42121201`.

[Quantized alpha-beta](../results/quantized_alpha_beta/2026-10-09/README.md)
records **rank 2 of 212 players** on 9 October 2026. It includes the
exact standalone source, a crop of the archived leaderboard status screenshot,
and public provenance metadata. The source SHA-256 is
`78e731a81ce7cc702a200d0832a6c75e967a11b12452051724ab1387c226e4b8`.

The same bytes were released at rank 3/211 on [27 September 2026](../results/quantized_alpha_beta/2026-09-27/README.md). The later snapshot
does not replace that calibration record or establish new formal qualification.
The September calibration includes published move sequences. Private campaign
files and raw captures stay outside the repository.

## Where evidence lives

- `benchmarks/` contains curated reports, compact data, and reproducibility tools.
- [Bots](../bots/README.md) holds the contest programs, engine implementations
  and design notes. [Shared tools](../submissions/codingame/tools/README.md)
  handle generation and validation. Each rank belongs to the exact submitted file.
- [Results](../results/README.md) indexes dated arena records and preserved
  research collections. Most local output is ignored.
- Detached historical worktrees preserve local models, source snapshots,
  environments, and binaries at paths referenced by receipts.
- A verified private cleanup bundle preserves every pre-cleanup branch tip and
  detached commit. Unfinished hybrid work has separate staged, unstaged, and
  untracked backups; it was not integrated into active source.

The [campaign catalog](campaigns.md) is the starting point for each result and
its implementation guide. Published metrics and hashes can be inspected in a
fresh clone; full numerical reproduction may require retained local inputs.

## Frozen flagship-study v3 links

The [v3 failure record](../benchmarks/flagship_study/V3_VALIDATION_FAILURE.md)
is itself hash-bound by the v4 study manifest. Three original relative links
refer to large predecessor datasets removed from the active checkout. Their
original bytes remain in the published `flagship-study-v4-record` snapshot:

- [Development data](https://github.com/Lecorbio/paper-soccer-strategy-engine/blob/db163d4d44570cb5acac8a7de953d4a31a0346ac/benchmarks/flagship_study/superseded/v3-data/development.json)
- [Validation data](https://github.com/Lecorbio/paper-soccer-strategy-engine/blob/db163d4d44570cb5acac8a7de953d4a31a0346ac/benchmarks/flagship_study/superseded/v3-data/validation.json)
- [Runtime projection](https://github.com/Lecorbio/paper-soccer-strategy-engine/blob/db163d4d44570cb5acac8a7de953d4a31a0346ac/benchmarks/flagship_study/superseded/v3-data/runtime_projection.json)

These are predecessor evidence, not v4 test inputs or new results. The report
retains its exact original bytes. The documentation checker recognizes only
these three exact source/target pairs while the source hash remains unchanged;
all other local links and maintained Markdown anchors must resolve normally.

## Continue from main

Historical branch names in a frozen protocol are evidence identifiers, not a
list of active branches. Use the recorded source commit for an audit and a
new source/input plan for a new experiment. A completed-run metadata check does
not claim a fresh numerical replay. See [development](development.md) and the
[rebuild lifecycle](archive/replay/rebuild.md#completed-runs-and-explicit-replay).
