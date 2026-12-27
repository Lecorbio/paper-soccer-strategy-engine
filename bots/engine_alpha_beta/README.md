# AlphaBetaBot

[Bot catalog](../README.md) · [Source](alpha_beta.cpp) · [Tests](tests/alpha_beta_test.cpp)

Try depth one near a wall. A bounce lets the same player keep moving, so
the search spends one level of depth only when possession changes.
Separate limits on edges and nodes bound the work on long rebound chains.

Choose **Classic Alpha-Beta** in the browser or **AlphaBetaBot** in the terminal, or use
`--candidate-kind alpha-beta` in the native arena. Native play supports
normal and CodinGame rules.

This engine bot uses a [handwritten evaluation](../../docs/algorithms.md#possession-aware-alpha-beta).
[JacekInspiredBot](../jacek_inspired/README.md) uses the same search with
a neural evaluator. The standalone [CodinGame alpha-beta bot](../alpha_beta/README.md)
has its own implementation.
