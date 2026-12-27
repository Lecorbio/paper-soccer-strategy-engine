# Development and research tools

[Project home](../README.md) · [Testing](../tests/README.md) · [Research archive](../docs/archive/README.md)

## Everyday tasks

| Task | Start here |
| --- | --- |
| Build and test the project | [Development setup](../docs/development.md#build-and-test) |
| Run a contest bot | [Submission tools](../submissions/codingame/tools/README.md) |
| Reproduce Relay’s decisions | [Load its embedded model](../bots/relay/how-to.md#extract-the-embedded-model) |
| Train and export a new Relay model | [Self-play, fitting and compression](../bots/relay/training/README.md) |
| Generate the demo model header | [Model generator](generate_jacek_neural_model.py) |
| Prepare opening banks | [Opening bank utility](opening_bank.cpp) |
| Validate documentation | [Link and image checker](check_documentation_links.py) |
| Verify published comparisons | [Reproducibility checks](../docs/reproducibility.md) |

## Find an experiment

Several archived runs identify the exact filename, source and version of each
tool. Use the table to find the program that started a run and the record that
explains its outcome. An old runner may need a specific local dataset or build.

| Project | Entry points | Read alongside |
| --- | --- | --- |
| Replay minimax | [Training](jacek_replay_train.py) · [Workflow](jacek_replay_workflow.py) | [Player](../bots/jacek_replay_bfm/README.md) |
| Native neural search | [Initial workflow](jacek_native_workflow.py) · [Second round](jacek_native_workflow_round2.py) | [Player](../bots/jacek_native_bfm/overview.md) |
| Compact value minimax | [Pilot](compact_value_bfm_pilot_pipeline.py) · [Training campaign](compact_value_bfm_campaign_v2.py) | [Outcome](../benchmarks/compact_value_bfm/TRAINED_V2_OUTCOME.md) |
| Rank-4 hybrid | [Ranking examples](rank4_jacek_hybrid_ranker_samples.cpp) | [Campaign](../results/rank_4_jacek_hybrid/README.md) |
| Small-network search | [Focused experiments](rank_two_focused_campaign_v2.py) · [Network](rank_two_network32_v2.py) | [Design](../docs/archive/search/focused-network.md) |
| Eight-unit follow-up | [Campaign](rank_two_live_eight_v1.py) · [Comparisons](rank_two_live_v2.py) | [Outcome](../docs/archive/arena/live-eight-outcome.md) |
| Earlier search queue | [Campaign runner](top_three_campaign.py) | [Experiment index](../docs/campaigns.md) |

The [tooling guide](../docs/tooling.md) groups the supporting modules by purpose.
The original `compact_huffman` and `compact_representation` trials used local
codec headers absent from this checkout. See the [Relay export guide](../bots/relay/training/README.md)
for a runnable model workflow.
