# Tests

[Development setup](../docs/development.md#build-and-test) · [Repository layout](../docs/architecture.md#repository-layout)

Bot-specific checks live beside their implementations. Find a [bot](../bots/README.md)
and look for `submission_test.cpp` or `tests/`. Use CTest from the root after a build.
For example, to check Relay’s submitted program, training snapshot and protocol, run

```sh
ctest --test-dir build/native -R 'codingame_relay_' --output-on-failure
```

## Shared checks

| Area | Coverage |
| --- | --- |
| [Core](core/) and [analysis](analysis/) | Legal moves, matches, exact endgames and Game Review |
| [Contest integration](codingame/) | Referee, release tools, cross-bot matches and historical training workflows |
| [Arena](arena/) and [opening banks](opening_bank/) | Reproducible starting positions and paired comparisons |
| [Local leaderboard](codingame_leaderboard/) | Roster identity, tournament schedule and published results |
| [Flagship study](flagship_study/) and [Game Review evaluation](game_review_gate/) | Historical data, benchmark contracts and statistics |
| [Browser](web/) | Game, review, replay, leaderboard and WebAssembly behavior |
| [Documentation](test_documentation_links.py) | Local links, images, anchors and historical exceptions |

## Before a release

Run the [complete suite](../docs/development.md) from a clean checkout.
The [verification guide](../docs/reproducibility.md) includes the commands
for replaying the recorded tournament and checking the browser modules.
Historical experiments that need archived files describe those requirements
in the [research guide](../docs/archive/README.md).
