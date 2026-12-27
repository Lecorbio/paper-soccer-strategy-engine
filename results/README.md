# Competition results

[Project home](../README.md) · [Bot catalog](../submissions/codingame/bots/README.md) · [Live CodinGame leaderboard](https://www.codingame.com/multiplayer/bot-programming/paper-soccer/leaderboard)

## CodinGame Paper Soccer

Each rank describes the field on the observation date. Open the date to see
the evidence, or follow a source hash to the standalone program. Scores are
rounded to the precision shown. A dash means the record lacks that value.

| Bot | Observed (UTC) | Rank / field | Rating | Source SHA-256 prefix |
| --- | --- | ---: | ---: | --- |
| Relay | [27 Dec 2026](relay/2026-12-27/README.md) | **1 / 263** | 46.62 | [`bd35df071ee6`](../submissions/codingame/bots/relay/submission.cpp) |
| Quantized alpha-beta | [9 Oct 2026](quantized_alpha_beta/2026-10-09/README.md) | 2 / 212 | — | [`78e731a81ce7`](../submissions/codingame/bots/quantized_alpha_beta/submission.cpp) |
| Quantized alpha-beta | [27 Sep 2026](quantized_alpha_beta/2026-09-27/README.md) | 3 / 211 | 43.36 | [`78e731a81ce7`](../submissions/codingame/bots/quantized_alpha_beta/submission.cpp) |
| Teacher-residual alpha-beta | [10 Aug 2026](../submissions/codingame/bots/rank_4/EXPERIMENTS.md#production-promotion) | 4 / 208 | 44.3 | [`5c7ebbb38e3b`](../submissions/codingame/bots/rank_4/submission.cpp) |
| Teacher-residual alpha-beta | [9 Aug 2026](../submissions/codingame/bots/rank_4/EXPERIMENTS.md#production-promotion) | 4 / 208 | 44.30 | [`5c7ebbb38e3b`](../submissions/codingame/bots/rank_4/submission.cpp) |
| Alpha-beta V2 replay correction | [19 Jul 2026](../submissions/codingame/bots/alpha_beta/experiments/v2_replay_correction_gate/live_arena_result.json) | 8 / 206 | 41.65 | [`e79390a1833d` (archived identity)](../submissions/codingame/bots/alpha_beta/experiments/v2_replay_correction_gate/README.md) |

Relay won 75 of 90 games in its final calibration. The [12 runs on 26–27
December 2026](relay/2026-12-27/README.md#from-21st-to-first) show how its
rank changed. The October and September observations share one program, as
do the two August checks. The July program survives as a recorded hash only.

## Earlier arena records

The observation dates below are unknown. The version numbers identify
separate CodinGame submissions. Some records also feed regression tests,
replay exclusions and frozen research campaigns, so they stay alongside their
original experiments.

| Bot and version | Rank / field | Rating | Evidence |
| --- | ---: | ---: | --- |
| Alpha-beta baseline | 8 / 206 | 42.32 | [Measured baseline](../submissions/codingame/bots/alpha_beta/README.md#results) |
| Replay-guided alpha-beta v26 | 5 / 206 | 42.43 | [Submission 41015554](../submissions/codingame/bots/rank_5/README.md#results) · `f29959c4b6db` |
| Teacher-residual development v42 | — | 42.83 | [Agent 6567975](../submissions/codingame/bots/rank_4/arena_batch_6567975.json) |
| Teacher-residual development v43 | — | 40.47 | [Agent 6567983](../submissions/codingame/bots/rank_4/arena_batch_6567983.json) |
| Teacher-residual development v44 | — | 42.00 | [Agent 6567993](../submissions/codingame/bots/rank_4/arena_batch_6567993.json) |
| Search residual v45 | 6 / 206 | 41.70 | [Agent 6568126](../submissions/codingame/bots/jacek_nn/arena_batch_6568126.json) · `e7e7fe43a0e2` |
| Search residual v46 | 6 / 206 | 40.23 | [Agent 6568130](../submissions/codingame/bots/jacek_nn/arena_batch_6568130.json) · `15de72119c20` |
| Search residual v47 | 5 / 206 | 42.32 | [Agent 6568141](../submissions/codingame/bots/jacek_nn/arena_batch_6568141.json) · `fb570f7d6015` |
| Search residual v48 | 8 / 206 | 39.74 | [Agent 6568150](../submissions/codingame/bots/jacek_nn/arena_batch_6568150.json) · `3debbcd3043d` |
| Search residual v49 | 6 / 206 | 40.39 | [Agent 6568158](../submissions/codingame/bots/jacek_nn/arena_batch_6568158.json) · `fb570f7d6015` |

## Local studies and retained evidence

The [benchmark reports](../benchmarks/README.md) cover local measurements. The
[22-bot tournament](../benchmarks/codingame_leaderboard/README.md) covers
990 games with a frozen roster. The [4,800-game study](../benchmarks/flagship_study/REPORT.md)
uses the browser demo rules.

| Preserved collection | What it contains |
| --- | --- |
| [Arena best-first search](../submissions/codingame/bots/jacek_arena_bfm/README.md) | Data derivations, model selections and paired comparisons in `jacek_arena_bfm/` |
| [Hybrid search](rank_4_jacek_hybrid/README.md) | Frontier ranking, ablations and evaluation records |
| [Compact value models](../docs/compact-value-bfm-rank4-campaign-outcome.md) | Frozen model selection and quantized runtime records in `compact_value_bfm/` |

The [experiment catalog](../docs/campaigns.md) includes unsuccessful trials.
The [history guide](../docs/history.md) explains how to interpret source
hashes and archived evidence.

## Adding an observation

Create `results/<bot-id>/YYYY-MM-DD/` using the observation date. Keep the
original screenshot, UTC timestamp, submission ID and source hash when
available. Add a row here and link the bot guide to the new record. Keep
separate entries for multiple checks on the same day. Allowlist each public
file in `.gitignore` and leave private transcripts and temporary runs out.
