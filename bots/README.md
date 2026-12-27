# Bot catalog

[Project home](../README.md) · [Competition results](../results/README.md) · [Engine bots](#engine-bots) · [Build guide](../submissions/codingame/README.md#build-and-test)

Start with [**Relay**](relay/README.md), which ranked **1st of 263 on
27 December 2026**. [Follow its 19-rebound turn](relay/strategy.md),
[build it locally](relay/how-to.md) or [open the exact submission](relay/submission.cpp).

## CodinGame entries

These 25 players take full turns. Each C++ link opens a standalone submission.
The seven [engine players](#engine-bots) below share the native game engine.

### Alpha-beta and learned evaluation

| Bot | Approach | Standalone source | Results and history |
| --- | --- | --- | --- |
| [Quantized alpha-beta](quantized_alpha_beta/README.md) | Complete-turn alpha-beta with a four-bit value network | [C++](quantized_alpha_beta/submission.cpp) | [Rank 2/212, 9 October 2026](../results/quantized_alpha_beta/2026-10-09/README.md); [Rank 3/211, 27 September 2026](../results/quantized_alpha_beta/2026-09-27/README.md) |
| [Alpha-beta baseline](alpha_beta/README.md) | Complete-turn alpha-beta, replay-trained value anchor, and exact-history corrections | [C++](alpha_beta/submission.cpp) | [Rank 8/206, date unknown](alpha_beta/README.md#results); [history](alpha_beta/experiments/README.md) |
| [Replay-guided alpha-beta](rank_5/README.md) | Complete-turn alpha-beta with a compact replay-value model and verified replay book | [C++](rank_5/submission.cpp) | [Rank 5/206, date unknown](rank_5/README.md#results); [history](rank_5/EXPERIMENTS.md) |
| [Teacher-residual alpha-beta](rank_4/overview.md) | Replay-guided search with a bounded linear correction learned from deeper teacher searches | [C++](rank_4/submission.cpp) | [Rank 4/208, 9 August 2026, 66–24](rank_4/overview.md#results); [history](rank_4/EXPERIMENTS.md) |
| [Rebound-proof challenger](challenger/README.md) | Alpha-beta with exact rebound-component proofs and narrowly matched replay corrections | [C++](challenger/submission.cpp) | [Recorded search ablation](challenger/README.md#results); [history](challenger/EXPERIMENTS.md) |
| [Self-play value search](selfplay_nn/README.md) | Alpha-beta with a small self-play value residual and the verified replay book | [C++](selfplay_nn/submission.cpp) | [Local wins; no live improvement](selfplay_nn/README.md#results); [history](selfplay_nn/EXPERIMENTS.md) |
| [Search-residual alpha-beta](jacek_nn/overview.md) | Replay-guided alpha-beta with a bounded residual fitted to deeper search targets | [C++](jacek_nn/submission.cpp) | [Local and live comparisons](jacek_nn/overview.md#results); [history](jacek_nn/EXPERIMENTS.md) |

### Neural and best-first search

| Bot | Approach | Standalone source | Results and history |
| --- | --- | --- | --- |
| [Relay](relay/README.md) | Neural best-first minimax with progressive widening and tactical handover checks | [C++](relay/submission.cpp) | [Rank 1/263, 27 December 2026](../results/relay/2026-12-27/README.md) and [training tools](relay/training/README.md) |
| [Neural PUCT](neural_puct/README.md) | Edge-level policy/value tree search with four-bit weights and no inherited replay book | [C++](neural_puct/submission.cpp) | [Fixed-work and clock comparisons](neural_puct/README.md#results); [history](../docs/archive/neural-puct/experiments.md) |
| [Full-turn value minimax](rank_4_fullturn_bfm/README.md) | Best-first minimax over complete turns using the teacher-residual evaluator | [C++](rank_4_fullturn_bfm/submission.cpp) | [24–82 equal-clock comparison](rank_4_fullturn_bfm/README.md#results); [history](rank_4_fullturn_bfm/EXPERIMENTS.md) |
| [Native neural minimax](jacek_native_bfm/overview.md) | Independent complete-turn minimax with a compact neural evaluator | [C++](jacek_native_bfm/submission.cpp) | [Historical rank-5 checkpoint](jacek_native_bfm/overview.md#results); [history](jacek_native_bfm/EXPERIMENTS.md) |
| [Fresh-corpus neural minimax](jacek_arena_bfm/overview.md) | Independent minimax trained from a new scratch corpus | [C++](jacek_arena_bfm/submission.cpp) | [Offline comparisons and live safety](jacek_arena_bfm/overview.md#results); [history](jacek_arena_bfm/EXPERIMENTS.md) |
| [Compact value minimax](compact_value_bfm/README.md) | Sparse value-only best-first minimax with 6,301 inputs and quantized weights | [C++](compact_value_bfm/submission.cpp) | [Build fixture; no qualified model](compact_value_bfm/README.md#results); [history](compact_value_bfm/EXPERIMENTS.md) |

### Proofs and move ordering

These bots isolate tactical ideas while retaining a reference engine. Their
local comparisons help explain the search; a buildable source alone does not
establish a stronger live bot.

| Bot | Approach | Standalone source | Results and history |
| --- | --- | --- | --- |
| [Teacher-residual proof hybrid](rank_4_jacek_hybrid/overview.md) | Selective rebound and exchange proofs with mover-relative ordering | [C++](rank_4_jacek_hybrid/submission.cpp) | [Validation passed; final failed](rank_4_jacek_hybrid/overview.md#results); [history](rank_4_jacek_hybrid/EXPERIMENTS.md) |
| [Teacher-residual exchange proof](rank_4_exchange/README.md) | Exact rebound proofs through the first reply and counterturn | [C++](rank_4_exchange/submission.cpp) | [8–10 clock comparison](rank_4_exchange/README.md#results); [history](rank_4_exchange/EXPERIMENTS.md) |
| [Topology ordering](topology/README.md) | Prioritize edges that interrupt short rebound-goal corridors | [C++](topology/submission.cpp) | [Historical comparison protocol](topology/README.md#results); [history](topology/EXPERIMENTS.md) |
| [Safe inward ordering](safe_inward/README.md) | Prefer nonterminal inward rebound edges near the mover’s own goal | [C++](safe_inward/submission.cpp) | [Development rejection](safe_inward/README.md#results); [history](safe_inward/EXPERIMENTS.md) |
| [Rebound-component proof](rebound_proof/README.md) | Prove current-turn scoring paths and blocked rebound-component losses | [C++](rebound_proof/submission.cpp) | [Validation color-guard rejection](rebound_proof/README.md#results); [history](rebound_proof/EXPERIMENTS.md) |
| [Defensive rebound proof](defensive_proof/README.md) | Apply exact leaf proofs when the opponent is to move | [C++](defensive_proof/submission.cpp) | [Frozen local comparator](defensive_proof/README.md#results) |
| [Goal-shell rebound proof](shell_proof/README.md) | Apply exact leaf proofs near the attacking goal shell | [C++](shell_proof/submission.cpp) | [Frozen local comparator](shell_proof/README.md#results) |
| [All-depth rebound proof](all_depth_proof/README.md) | Apply exact rebound proofs at every complete-turn search boundary | [C++](all_depth_proof/submission.cpp) | [Experimental comparison evidence](all_depth_proof/README.md#results); [history](all_depth_proof/EXPERIMENTS.md) |
| [First-reply proof](reply_proof/README.md) | Extend exact rebound proofs to the opponent’s immediate reply | [C++](reply_proof/submission.cpp) | [Development evidence](reply_proof/README.md#results); [history](reply_proof/EXPERIMENTS.md) |
| [First-exchange proof](exchange_proof/README.md) | Extend exact rebound proofs through the opponent’s reply and the root player’s counterturn | [C++](exchange_proof/submission.cpp) | [Development evidence](exchange_proof/README.md#results); [history](exchange_proof/EXPERIMENTS.md) |
| [Handoff-frontier proof](frontier_proof/README.md) | Add a small safe-handoff evaluation feature after an inconclusive exact proof | [C++](frontier_proof/submission.cpp) | [Sensitivity comparison](frontier_proof/README.md#results); [history](frontier_proof/EXPERIMENTS.md) |
| [Conservative frontier proof](conservative_frontier_proof/README.md) | Use half the handoff-frontier evaluation weight while preserving exact proofs | [C++](conservative_frontier_proof/submission.cpp) | [Sensitivity comparison](conservative_frontier_proof/README.md#results); [history](conservative_frontier_proof/EXPERIMENTS.md) |

## Engine bots

Start with [RandomBot](random/README.md) to see how the engine chooses a
legal edge, or play against **Full-Turn Alpha-Beta · Expert** in the
[browser demo](https://lecorbio.github.io/paper-soccer-strategy-engine/).
All seven bots share the [C++ interface](../include/papersoccer/bot.hpp)
and [factory](../src/engine/bot.cpp).

| Bot | How it plays | Where to try it | Native arena kind |
| --- | --- | --- | --- |
| [RandomBot](random/README.md) | Picks a legal edge using a seed | Browser, terminal, arena | `random` |
| [MctsBot](mcts/README.md) | Simulates games and reuses the search tree | Browser, terminal, arena | `mcts` |
| [AlphaBetaBot](engine_alpha_beta/README.md) | Counts changes of possession and prunes weaker replies | Browser, terminal, arena | `alpha-beta` |
| [JacekInspiredBot](jacek_inspired/README.md) | Guides alpha-beta with a built-in neural network | Browser, terminal, arena | `jacek-inspired` |
| [Rank5DerivedBot](rank5_derived/README.md) | Plans a complete turn with a 50,000-node budget | Browser, arena | `rank5-derived` |
| [DeepTurnSearchBot](deep_turn_search/README.md) | Uses the deeper Game Review search | Browser, arena | `deep-turn-search` |
| [JacekReplayBfmBot](jacek_replay_bfm/README.md) | Compares complete turns with a replay-trained value model | Terminal, arena | `jacek-replay-bfm` |

The browser offers Standard and CodinGame rules. Random Moves, Monte Carlo
Tree Search and Classic Alpha-Beta support both. Neural Alpha-Beta and
Full-Turn Alpha-Beta (Fast and Expert) use Standard rules.
[Relay](relay/README.md) plays under CodinGame rules in its own browser worker.
The native JacekReplayBfmBot needs CodinGame rules and a model file.
Pass the arena kind to `--candidate-kind` or `--reference-kind`.

## Working with a bot

The 22-bot [local leaderboard](../benchmarks/codingame_leaderboard/README.md)
has a frozen roster. Relay, Compact value minimax and Quantized alpha-beta are
additional bots, with build and test coverage outside that tournament.
Historical directory IDs such as `rank_4` remain stable so generators,
benchmarks, and recorded evidence continue to agree.

Most contest bot directories contain the following files.

| File | Purpose |
| --- | --- |
| `bot.cpp` and local headers | Maintained strategy and protocol implementation |
| `submission.json`, `sources.txt` | Generation settings and ordered source inputs |
| `submission.cpp` | Generated standalone C++20 program |
| `submission_test.cpp` | Focused artifact and rules checks |
| `README.md`, optional `EXPERIMENTS.md` | Design, results, and chronological history |

Quantized alpha-beta and Relay retain standalone snapshots with identity
checks. Compact value minimax uses its Python exporter.
For the remaining bots, check the generated source from the repository root:

```sh
node submissions/codingame/tools/generate_submission.mjs BOT_ID --check
```

Edit maintained inputs before regenerating a bot. Keep frozen source snapshots,
models, reports, and game records unchanged; a new experiment needs its own
identity and output directory.

## Adding a bot

Create one folder at `bots/<id>/`. Include an overview, implementation and
tests. For a native player, register a distinct engine ID and update its
factory and supported interfaces. For contest players, follow the steps below.

1. Start with the nearest strategy, keeping copied historical evidence out of
   the new directory.
2. Update its maintained source, generation settings, tests, and design notes.
3. Register the build in the root `CMakeLists.txt`; select the research registry
   for experimental entrants. Do not rewrite the frozen leaderboard roster.
4. Check source generation, standalone compilation, tests, and the contest
   protocol before making any performance claim.
5. Add a catalog entry with its readable name, source, approach, and measured
   status.

Keep dated observations in [one results folder](../results/README.md#adding-an-observation) and link to them from the bot guide.

See [shared tools](../submissions/codingame/tools/README.md) and
[development](../docs/development.md) for the complete workflow.
