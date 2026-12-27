# JacekReplayBfmBot

[Bot catalog](../README.md) · [Design and experiments](strategy.md)

[Bot catalog](../README.md) · [Source](jacek_replay_bfm.cpp) · [Tests](tests/jacek_replay_bfm_test.cpp)

This research bot compares complete turns with best-first minimax search.
Its [features](features.cpp) describe drawn edges, distances and available
exits. The [model loader](model.cpp) checks the network before play.

Use the terminal or native arena with **8×10 CodinGame rules**. The browser
offers the separate [JacekInspiredBot](../jacek_inspired/README.md).
The terminal asks for a checkpoint. To try the
[included model](../../models/jacek_replay_bfm_development/jacek_replay_bfm.runtime.json)
in the arena, run this from the repository root after a native build.

```sh
./build/native/papersoccer_arena positions --positions 1 --rules codingame \
  --candidate-kind jacek-replay-bfm --reference-kind random \
  --candidate-jacek-replay-model models/jacek_replay_bfm_development/jacek_replay_bfm.runtime
```
