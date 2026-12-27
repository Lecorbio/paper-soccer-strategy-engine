# DeepTurnSearchBot

[Bot catalog](../README.md) · [Source](deep_turn_search.cpp) · [Game Review tests](../../tests/analysis/game_review_test.cpp)

Choose **Full-Turn Alpha-Beta → Expert** in the browser to play against the
400,000-node profile. The native arena also offers 100,000 and 200,000
nodes. Use `--candidate-kind deep-turn-search` and set
`--candidate-complete-turn-max-nodes` to the desired budget.
All three profiles require normal 8×10 demo rules.

The bot shares its [complete-turn search](../rank5_derived/rank5_derived.cpp)
with [Game Review](../../src/analysis/complete_turn_analysis.cpp). It saves
the remaining edges of a planned rebound chain. If an undo changes the
expected position, it searches again. The [review study](../../benchmarks/game_review_gate/REPORT.md)
explains how the browser profile was selected.
