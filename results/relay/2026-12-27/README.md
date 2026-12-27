[Paper Soccer Strategy Engine](../../../README.md) / [Results](../../README.md)

# Relay · First place on CodinGame

**27 December 2026** · Paper Soccer · C++ · Submission `42121201`

Relay finished its 90th game at **#1 of 263**. Playing as **Lecorbio**, it
earned a **46.62** rating, just **0.28** ahead of jacek. The two bots met
seven times. Relay won four of those games and all six against Yizhi1026,
who placed third.

<p align="center">
  <img src="leaderboard.jpg" width="390" alt="CodinGame Paper soccer, Wood League, rank 1 of 263">
</p>
<p align="center">
  <img src="standings.jpg" width="700" alt="Top four on CodinGame. Lecorbio 46.62, jacek 46.34, Yizhi1026 43.83 and Miek93 43.26.">
  <br>
  <em>CodinGame standings at 02:57:09 UTC, after all 90 games.</em>
</p>

[Rank screenshot](leaderboard.jpg) · [Top four](standings.jpg) · [Arena record](arena.json) · [Live leaderboard](https://www.codingame.com/multiplayer/bot-programming/paper-soccer/leaderboard)

## One turn, 19 rebounds

On turn 46 against jacek, Relay bounced off the wall, looped back through
midfield and passed through its own starting point. The ball finally stopped
two rows from goal. Relay scored on turn 52.

[![Relay travels 20 edges in a single turn. The pitch is rotated so Relay attacks to the right. Watch the full game on CodinGame.](turn-46.svg)](https://www.codingame.com/share-replay/954108089)

| Replay | What to watch |
| --- | --- |
| [Relay vs. jacek · 52 turns](https://www.codingame.com/share-replay/954108089) | Relay plays second. Follow the green path above on turn 46. |
| [Relay vs. jacek · 55 turns](https://www.codingame.com/share-replay/954113890) | Relay kicks off. On turn 49 it hits the left wall three times in a single attack. |
| [Relay vs. Zylo · 60 turns](https://www.codingame.com/share-replay/954108941) | Zylo reaches the right wall with no legal way out. Relay wins without scoring. |

## Match record

| Relay’s starting position | Games | Wins | Losses | Win rate |
| :--- | ---: | ---: | ---: | ---: |
| First, attacking north | 46 | 37 | 9 | 80.4% |
| Second, attacking south | 44 | 38 | 6 | 86.4% |
| **Overall** | **90** | **75** | **15** | **83.3%** |

Relay scored **54 goals**, blocked its opponent **10 times** and won
**3 games** on own goals. Opponents made five invalid moves and timed out
three times. **Relay had no invalid moves or timeouts.**

The local referee replayed the moves and confirmed the winner in all 82
games decided on the pitch. The other eight ended in forfeits.

## From 21st to first

In the 26–27 December 2026 series, the [October runner-up](../../quantized_alpha_beta/2026-10-09/README.md)
placed 21st. Relay entered at 16th, reached
the top five on its second attempt and spent five consecutive runs in
second place before taking the lead.

![Rank by run, starting with the October bot. 21, 16, 5, 5, 3, 4, 2, 2, 2, 2, 2, 1.](rank-history.svg)

<details>
<summary><strong>All 12 submissions and ratings</strong></summary>

| Run | Submission | Wins–losses | Rating | Rank |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42119629 | 55–35 | 34.44 | 21 |
| 2 | 42119931 | 53–37 | 37.20 | 16 |
| 3 | 42120066 | 68–22 | 43.69 | 5 |
| 4 | 42120203 | 69–21 | 43.37 | 5 |
| 5 | 42120412 | 67–23 | 44.96 | 3 |
| 6 | 42120535 | 65–25 | 44.02 | 4 |
| 7 | 42120737 | 78–14 | 47.13 | 2 |
| 8 | 42120891 | 72–18 | 45.37 | 2 |
| 9 | 42120969 | 75–15 | 45.45 | 2 |
| 10 | 42121088 | 73–17 | 44.68 | 2 |
| 11 | 42121145 | 75–16 | 45.88 | 2 |
| **12** | **42121201** | **75–15** | **46.62** | **1** |

Rank depends on the rest of the field. The seventh run earned the highest
rating of the series, 47.13, while another player still led the leaderboard.

</details>

## About this record

[Bot guide](../../../submissions/codingame/bots/relay/README.md) · [Run notes](../../../submissions/codingame/bots/relay/EXPERIMENTS.md)

The [arena record](arena.json) preserves the observation time, submission ID,
match totals, replay links and SHA-256 hashes of both screenshots and the
[99,984-byte C++ program](../../../submissions/codingame/bots/relay/submission.cpp). The hash identifies the local copy checked against
the editor before submission. The live standings can change as new games finish.
