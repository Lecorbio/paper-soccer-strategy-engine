# RandomBot

[Bot catalog](../README.md) · [Source](random_bot.cpp) · [Tests](tests/random_bot_test.cpp)

Start here to see how a bot makes a move. The [rules engine](../../include/papersoccer/rules.hpp)
lists the legal edges. A seeded generator picks one, even when the previous
edge gave the same player another move.

Choose **Random Moves** in the browser or **RandomBot** in the terminal, or use `--candidate-kind random`
in the native arena. Both normal and CodinGame rules work in native play.

To reproduce a game, keep the same starting position, moves and seeds.
The [replay exporter](../../docs/demo-and-replays.md#native-replay-exporter)
uses two RandomBots. Its output makes a useful first test of the replay viewer.
