# Research archive

Completed experiments retain their methods, outcomes, and supporting records.
Start with an outcome report; the linked protocols explain how each comparison
was run. These records describe past work rather than an active campaign.

## Where to start

- [Relay’s development log](../../bots/relay/EXPERIMENTS.md) compares 12 arena runs and explains the final search changes.
- [Engine experiments](engine-experiments.md) covers the earlier alpha-beta, MCTS and Game Review comparisons.
- [Dated competition results](../../results/README.md) preserves standings and links each observation to its program.

## Network and search experiments

| Experiment | Outcome and methods |
| --- | --- |
| Eight-unit network continuation | [Outcome](arena/live-eight-outcome.md), [live comparison protocol](arena/live-eight.md), and [preceding research](arena/rank-two.md). Seven experimental versions were tested without replacing the baseline. |
| Focused network research | [Network and training design](search/focused-network.md) and [bounded search experiments](search/bounded-search.md). |
| Compact model training | [Training-v2 outcome](../../benchmarks/compact_value_bfm/TRAINED_V2_OUTCOME.md), [model design](../../bots/compact_value_bfm/strategy.md), [teacher training](compact-value/teacher-training.md), [pilot pipeline](compact-value/pilot-pipeline.md), and [training protocol](compact-value/trained-v2.md). |
| Rank-4 teacher challenger | [Outcome](compact-value/rank4-campaign-outcome.md), [comparison protocol](compact-value/rank4-teacher-challenger.md), [source preparation](compact-value/rank4-teacher-release.md), and [final evaluation](compact-value/rank4-teacher-dual-final.md). |

## Replay learning

- [Replay value model](../../bots/jacek_replay_bfm/strategy.md): feature encoding, search, and training pipeline.
- [Self-search](replay/self-search.md) and the [large-teacher result](../../benchmarks/large_teacher_campaign/REPORT.md).
- [Replay rebuild](replay/rebuild.md) and [exploratory self-search](replay/exploration.md).
- Neural PUCT: [experiment history](neural-puct/experiments.md),
  [live replay protocol](neural-puct/live-replay-protocol.md),
  [first collection round](neural-puct/first-round.md), and
  [first model iteration](neural-puct/first-iteration.md).

The [experiment catalog](../campaigns.md) lists the recorded status and
implementation entry point for each family. The [historical evidence guide](../history.md)
explains the preserved artifacts. Raw replay stores and private local results
remain separate from these narrative summaries.
