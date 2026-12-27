# JacekInspiredBot

[Bot catalog](../README.md) · [Source](jacek_inspired.cpp) · [Tests](tests/jacek_inspired_test.cpp)

This bot uses the [engine’s alpha-beta search](../engine_alpha_beta/alpha_beta.cpp)
with a small, independently trained neural network. It rotates the board
for the second player so the network always sees the mover attacking upward.

Choose **Neural Alpha-Beta** in the browser or **JacekInspiredBot** in the terminal, or use
`--candidate-kind jacek-inspired` in the native arena. It requires the
standard 8×10 board and normal demo rules. The weights are built in.

Follow a position from [board features](jacek_features.cpp) through
[neural evaluation](jacek_neural.cpp). The [model guide](../../models/README.md)
explains the training data and checks.
