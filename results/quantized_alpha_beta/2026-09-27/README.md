# 27 September 2026 results

The [quantized alpha-beta bot](../../../submissions/codingame/bots/quantized_alpha_beta/README.md) completed its CodinGame
calibration at **rank 3 of 211**, with score **43.36**.
Submission `41384976` completed calibration by 04:51:22 UTC. The 08:31:25 UTC
status check showed the same 90 games. The window contained 79 clean rule-terminal games, 11 opponent operational failures, and
zero failures attributable to the bot.

Independent local confirmation used 700 fresh paired roots and 2,800 games.
The measured improvement over the retained control was **19.07 percentage
points**, with a 95% root-cluster bootstrap interval of **16.21 to 21.93 points**.
All seven opponent strata improved, with zero operational failures.

These results and the [9 October rank-2 observation](../2026-10-09/README.md) refer to the same exact
[standalone source](../../../submissions/codingame/bots/quantized_alpha_beta/submission.cpp). Its identity and build command are
documented in the [bot overview](../../../submissions/codingame/bots/quantized_alpha_beta/README.md).
The source SHA-256 is
`78e731a81ce7cc702a200d0832a6c75e967a11b12452051724ab1387c226e4b8`.

From the repository root, build this program with the following commands.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target papersoccer_codingame_quantized_alpha_beta_submission -j2
```

- [Experiment report](REPORT.md)
- [Paired local confirmation](confirmation.json)
- [Completed live calibration](live-calibration.json)
- [Final status check](current-status.json)

The evidence files retain their original bytes, dates, and source identities.
The [archived status image](leaderboard.png) shows the completed calibration.
