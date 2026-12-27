# MctsBot

[Bot catalog](../README.md) · [Source](mcts.cpp) · [Tests](tests/mcts_test.cpp)

Monte Carlo tree search tries possible continuations by playing out games.
Each branch represents one edge. After a rebound, the bot keeps choosing
for the same player. It can reuse the part of the tree that matches the
next position.

Choose **Monte Carlo Tree Search** in the browser or **MctsBot** in the terminal, or use `--candidate-kind mcts`
in the native arena. Native play supports normal and CodinGame rules.
Try changing the number of simulations while keeping the seed fixed.
The default is 2,000 new simulations per move.

The [compact position](../../src/engine/mcts_internal.hpp) also supports
[alpha-beta](../engine_alpha_beta/README.md). The optional
[tactical search](tactical_search.cpp) can check forced outcomes before
a simulation. See [search settings](../../docs/algorithms.md#monte-carlo-tree-search).
