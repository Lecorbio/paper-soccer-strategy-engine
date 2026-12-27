[Relay](README.md) · [Run the examples](how-to.md) · [Experiment history](EXPERIMENTS.md)

# How Relay chooses a turn

Relay asks two questions about a move. Where will the ball stop, and
which routes will still be open to the next player? In Paper Soccer a
single turn can remove enough edges to change the answer to the second
question completely.

## One landing, two positions

[![Turn 46 against jacek. Gray edges have already been drawn. The green trail runs from the white ball to the gold landing point. Relay attacks right.](../../results/relay/2026-12-27/turn-46.svg)](https://www.codingame.com/share-replay/954108089)

On turn 46 of [this 52-turn game](https://www.codingame.com/share-replay/954108089),
Relay is playing second and attacking the south goal. The diagram rotates
the pitch so that south points right. The white ball starts one square
above and one to the right of the centre on the diagram. Follow the green
line up to the wall, then left across midfield. After edge 14 the ball is back at the
white dot. Relay still has six edges to draw.

In the engine's coordinates, the ball starts at `(5, 7)` and finishes at
`(5, 10)`. The short trail `534` also reaches that gold dot legally.
It takes one step southwest, one southeast and one south. What does the
longer route buy?

| After Relay hands over | Shortcut `534` | Played `32177750146335574423` |
| --- | ---: | ---: |
| Edges consumed this turn | 3 | 20 |
| Edges already used in the whole game | 107 | 124 |
| Fresh points jacek can reach on his turn | 17 | 5 |
| Fresh points on a cheapest route to the north goal | 1 | 3 |

The last row measures the geometry of the remaining graph. A route may
pass through many used points for free. Each fresh point costs one because
it ends possession. Both players would have to cooperate for the ball to
follow such a route uninterrupted across turns.

The shortcut leaves the opponent twelve more possible stopping points.
The replay shows which trail Relay played. Whether its search also examined
`534` is unknown. [Reconstruct both positions](how-to.md#reconstruct-turn-46)
from the public diagram and the same board code that runs the search.

## What counts as one action

The field spans eight by ten squares. The engine numbers a point
`p = 9 × y + x`, with `x` increasing eastward and `y` increasing southward.
The centre is `(4, 6)`. The field runs from row 1 to row 11, and each
goal has three scoring points on row 0 or 12.

| Digit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Direction | N | NE | E | SE | S | SW | W | NW |

[Board::play](src/board.hpp) consumes the chosen edge in both directions.
Landing on a previously used point or a wall requires another step, unless
the game has ended. A fresh intersection ends the turn. Reaching a goal
scores for the side attacking that goal, even on an own goal. The mover
loses if the ball becomes blocked. A trail can revisit a point, but it
cannot reuse an edge.

[Search::enumerate](src/search.hpp) follows these rules recursively. It
tries one free edge, continues through any rebound, then undoes the edge
before trying the next branch. Only a complete handover changes the side
to move. One child in the search tree can therefore store the entire green
trail. Negating the score after every edge would assign some of Relay's
mandatory decisions to its opponent.

## A decision from input to output

1. **Look up the opening.** [The player](src/main.cpp) matches the complete
   direction history from kickoff, including rebounds. Its 70 prepared
   positions cover histories of up to 26 edges. The empty history gives
   `6`, west. Everyone faces the same table.
2. **Recover earlier work.** After a searched move, `findReply` tries the
   previously explored replies against the actual board. It checks the
   side, ball, edge count, position key and all remaining edges. A matching
   unfinished branch can become the new root. Large trees are discarded
   to leave room for the next search.
3. **Look for a goal now.** `Board::shot` performs a breadth-first search
   through rebound points. Removing a closed loop from a scoring trail
   still leaves a route to the net. Relay can find a shortest shot without
   enumerating every possible ordering of its edges.
4. **Explore alternative turns.** Each iteration follows promising
   children, expands a position, then updates its ancestors. When time
   runs out, `choose` ranks the root moves and returns the entire selected
   direction string.

### Check immediate threats first

For a candidate handover, `uncached` evaluates the position from the
receiver's perspective. If the receiver can score without another handover,
the candidate loses. If the receiver can neither score nor reach a fresh
point, the candidate wins.

The next test asks if every handover would give the other player a shot.
Starting from the goal and flooding backwards through marked points finds
dangerous landings. A route entirely outside the current rebound region
survives any trail drawn inside that region. `masks` computes common parts
of these tests once for all children of an expansion.

When the opposite goal is already connected through a small rebound region,
`escapes` tries to count safe replies. It stops after finding four or
spending its budget of 16 recursive calls. Exhausting the budget means the test is inconclusive.
A complete count of zero establishes a loss. Counts of one to three lower
the estimated value, leaving open the possibility of a successful defense.

### Spend the search budget where it matters

A long rebound chain can generate hundreds of routes to a few points.
Relay handles the two sources of branching separately.

- **Widening controls how many routes enter the tree.** The root can
  retain up to 1,500 actions. Other positions start at 32 and can grow to
  96, 288 and 864. The same board key gives the same traversal order.
  Widening replays that order, skips the sampled prefix and retains earlier
  child statistics. A node can widen when its visits times 96 reach the
  next cap. A sampled loss can trigger an earlier retry.
- **Landing diversity controls which routes get attention.** Once a
  position has at least 12 children and more than one visit, `select` sums
  visits by endpoint. A wholly unexplored landing earns a bonus of 0.09.
  Visits to other trails ending there reduce a move's priority. The
  individual trails keep separate scores, as the turn 46 example requires.

### Separate estimated scores from proofs

The network returns a mover-relative score between −1 and 1. A direct
win or loss starts near ±4. When a result goes back to the parent, `invert`
changes its sign and moves a proven score 0.005 toward zero per handover.
That favors earlier wins and delays unavoidable losses.

For ordinary scores the parent takes the best negated child value. A single
winning continuation suffices to prove a win. If every sampled move loses
but enumeration was cut short, the engine initially substitutes −1.01
as a pessimistic estimate. Inferring a forced loss requires exhausting the alternatives.
A truncated non-root node also retains some of its original neural estimate
if that estimate is more favorable. The correction closes 53% of the gap
while further widening is available and 37% at the final cap.

`select` and `choose` serve different purposes. During exploration, a
visited child gets a bonus that grows with the logarithm of parent visits
and falls with the square root of its own visits. Root exploration gets a
1.16 multiplier. For unvisited children the bonus depends on the parent
and child values, bounded between 0.06 and 0.56.

At the deadline a proven outcome has priority. Otherwise, for a visited
child with current value `v`, running mean `m` and `n` visits, the final
score from Relay's point of view is

```text
−0.58 × v − 0.42 × m + 0.11 × log(1 + n)
```

The historical mean damps sudden changes. The visit term rewards moves
that remained promising through repeated examination. Unvisited moves
have only the negated current estimate. The [local experiments](EXPERIMENTS.md)
show how these choices fared under different budgets.

## What the network sees

[Board::distances](src/board.hpp) groups reachable points by how many
fresh intersections must be crossed. Band zero contains the ball and
points reachable through rebounds alone. From each band the next fresh
landings start another flood. Band seven combines the farthest and
unreachable points. Goal points end a route.

[The encoder](src/value.hpp) turns the board around for the player who
attacks south so the network always evaluates the mover attacking north.
Its 6,301 possible input rows come from two counts.

| Input | Rows | Active in one position |
| --- | ---: | ---: |
| Drawn undirected edges | 316 | One for each used edge |
| 105 vertices × 57 categories | 5,985 | One per vertex |

Each vertex has eight remaining-degree slots in each of bands zero
through six, plus one row for band seven. Goal points use the first degree slot.
Before turn 46 the network would sum 104 edge rows and 105 vertex rows.
After the actual turn, 124 edge rows and 105 vertex rows contribute.

### Learn both sides of the pitch with shared weights

The [packed evaluator](src/packed.hpp) accumulates 40 channels for the
position and 40 for its horizontal reflection using one learned table.
A positive input sum is squared. A negative sum is multiplied by 0.01.
Call the resulting vectors `x` and `y`. Two learned 40 × 16 matrices
`L` and `R` give two 16-value vectors.

```text
left  = xL + yR
right = yL + xR
score = tanh(dot((leaky(left) + leaky(right)) / 2, output_weights))
```

Here `leaky` retains positive values and multiplies negative ones by
0.01. Mirroring the pitch swaps the two intermediate vectors, so their
sum gives the same evaluation. The implementation uses sums and differences
of the two branches to compute both projections together.

[Training](training/README.md) used local positions, search scores and
offline supervision. The [calibrator](training/calibration/README.md)
assigns precision by feature and channel. The exporter omits unused rows,
predicts each stored integer from nearby weights and encodes the residuals
with rANS. Two printable characters carry 13 bits. Decoding restores the
quantized weights at startup. The trained floating-point checkpoint is a
different representation.

## Where the time goes

- The board keeps a mask of available sources for each direction. Bit
  shifts advance a whole wave of reachable points. A move changes two
  directional masks and the free degrees at its endpoints.
- The evaluation cache has 65,536 slots. A key match also checks the
  player, ball and four independent directional masks, which together
  specify all undrawn edges. A separate, smaller table uses a 64-bit
  key to skip duplicate loop orderings within an expansion.
- Within one expansion, `gather` saves the vertex sum for the first trail
  to each landing. A different trail needs corrections only for vertices
  on either route or whose distance band changed. Every new edge is still
  counted. On x86-64, a runtime AVX2 check selects 32-byte vectors when
  supported. The fallback processes 16 bytes at a time.
- The search targets 775 ms on the first decision and 160 ms on later
  decisions against contest limits of 1,000 and 200 ms. It checks time
  periodically, so actual elapsed time varies. On an interrupted non-root
  expansion it discards the incomplete batch. Tree and path storage also
  have explicit limits.

For exact file verification, see the [release checklist](README.md#verify-the-submitted-file).
For experiments with the same weights, [build the readable player](how-to.md#extract-the-embedded-model).
