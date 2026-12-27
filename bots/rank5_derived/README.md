# Rank5DerivedBot

[Bot catalog](../README.md) · [Source](rank5_derived.cpp) · [Tests](tests/rank5_derived_test.cpp)

Choose **Rank5DerivedBot — 50k demo profile** in the browser, or use
`--candidate-kind rank5-derived` in the native arena. This fixed profile
uses normal 8×10 demo rules and a budget of 50,000 nodes per search.

The adapter reuses the [historical contest search](../rank_5/bot.cpp)
with replay corrections and the learned value blend disabled. The original
[contest result](../rank_5/README.md) belongs to that earlier program.

Watch a long rebound chain. The bot plans a complete turn, then returns
one edge at a time while the board matches its prediction.
[DeepTurnSearchBot](../deep_turn_search/README.md) shares this search
and uses a larger budget.
