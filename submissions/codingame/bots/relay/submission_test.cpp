#define RELAY_NO_MAIN
#include "submission.cpp"

#include "papersoccer/geometry.hpp"
#include "papersoccer/rules.hpp"

#include <deque>
#include <stdexcept>

namespace {
namespace ps = papersoccer;
using relay::Board;
using relay::Bits;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

constexpr ps::RulesConfig rules{8, 10, ps::GoalRule::OwnGoalsAllowed,
                                ps::BlockedRule::MoverLoses};

int point(ps::Point p) { return p.y * 9 + p.x; }

int direction(ps::Point a, ps::Point b) {
  for (int d = 0; d < 8; ++d) {
    if (relay::dx[d] == b.x - a.x && relay::dy[d] == b.y - a.y) return d;
  }
  throw std::runtime_error("non-adjacent move");
}

// Compare the bit-parallel waves with a scalar 0-1 BFS. The reference
// walks the engine's geometry directly and stops at goal vertices.
void check_distances(const ps::GameState& game, const Board& board) {
  std::array<int, relay::N> distance;
  distance.fill(999);
  distance[board.p] = 0;
  std::deque<ps::Point> frontier{game.ball};
  while (!frontier.empty()) {
    const auto here = frontier.front();
    frontier.pop_front();
    if (ps::is_goal_point(rules, here)) continue;
    for (auto dest : ps::neighbors(rules, here, game.to_move)) {
      const ps::Segment line{here, dest};
      if (ps::is_forbidden_boundary_segment(rules, line) ||
          game.used_segments.contains(line)) continue;
      const bool free = ps::grants_extra_turn(game, dest) || ps::is_goal_point(rules, dest);
      int next = distance[point(here)] + !free;
      if (next >= distance[point(dest)]) continue;
      distance[point(dest)] = next;
      if (free) frontier.push_front(dest);
      else frontier.push_back(dest);
    }
  }
  const auto layers = board.distances();
  Bits seen = 0;
  for (int d = 0; d < 8; ++d) {
    require(!(seen & layers[d]), "vertex in two layers");
    seen |= layers[d];
    for (Bits m = layers[d]; m; m &= m - 1) {
      require(std::min(7, distance[relay::first(m)]) == d, "incorrect turn distance");
    }
  }
  require(relay::pop(seen) == 105, "missing vertices");
  for (int side : {0, 1}) {
    char path[relay::N];
    const int size = board.shot(side, path);
    require(bool(size) == bool(layers[0] & relay::net(side)), "shot detection mismatch");
    if (size) {
      Board copy = board;
      require(copy.play(std::string_view(path, size)), "invalid shot");
      require(relay::goal(copy.p) == side, "shot into wrong net");
    }
  }
}

void random_games() {
  relay::Rng rng{8974601};
  for (int i = 0; i < 128; ++i) {
    Board board;
    auto game = ps::make_initial_state(rules);
    while (!ps::is_terminal(game)) {
      require(point(game.ball) == board.p, "ball position");
      const auto moves = ps::legal_moves(game);
      int mask = 0;
      for (const auto& m : moves) mask |= 1 << direction(game.ball, m.to);
      require(mask && mask == board.open[board.p], "legal edges");
      if (board.used % 7 == 0) check_distances(game, board);
      const auto move = moves[rng.below(moves.size())];
      const int d = direction(game.ball, move.to);
      const int q = point(move.to);
      if (relay::goal(q) < 0)
        require(board.bounce(q) == ps::grants_extra_turn(game, move.to), "turn ownership");
      const auto before = board;
      board.push(d);
      board.undo(d, before.marked);
      require(board.key == before.key && board.p == before.p &&
              board.used == before.used && board.marked == before.marked &&
              !std::memcmp(board.open, before.open, sizeof board.open) &&
              !std::memcmp(board.lanes, before.lanes, sizeof board.lanes),
              "edge undo");
      board.push(d);
      game = ps::apply_move(game, move);
      require(ps::is_terminal(game) ==
                  (relay::goal(q) >= 0 || !board.open[q]), "terminal status");
    }
  }
}

void search_games() {
  relay::init(relay::network, relay::player.par);
  relay::player.par.work = 256;
  Board start;
  const auto kickoff = relay::decide(start, 0, true);
  require(kickoff.size() == 1 && start.play(kickoff), "invalid kickoff");
  for (int opening = 0; opening < 8; ++opening) {
    Board b;
    auto game = ps::make_initial_state(rules);
    int turns = 0;
    while (!ps::is_terminal(game)) {
      int side = int(game.to_move);
      const auto action = turns ? relay::decide(b, side, turns == 1)
                                : std::string(1, char('0' + opening));
      require(!action.empty() && action.size() <= relay::EDGES, "invalid response size");
      for (const auto c : action) {
        require(c >= '0' && c <= '7', "invalid direction");
        require(!ps::is_terminal(game) && side == int(game.to_move), "overlong turn");
        int d = c - '0';
        game = ps::apply_move(game, {{game.ball.x + relay::dx[d], game.ball.y + relay::dy[d]}});
      }
      require(ps::is_terminal(game) || side != int(game.to_move), "unfinished bounce");
      require(b.play(action) && b.p == point(game.ball), "board desynchronization");
      require(++turns <= 65, "too many handovers");
    }
  }
}

// For the tied network each lane and its reflection share weights.
// Check the fast and scalar input paths in both orientations.
void reflection_regression() {
  const auto& model = relay::network;
  relay::Rng rng{4081201};
  for (int game = 0; game < 64; ++game) {
    Board b;
    while (b.open[b.p] && relay::goal(b.p) < 0) {
      const auto layers = b.distances();
      for (int side : {0, 1}) {
        relay::Model::Row first{}, second{};
        model.addEdges(first, b, side);
        model.addEdges(second, b, side ^ 2);
        const float value = model.value(first, b, side, layers);
        const float reflected = model.value(second, b, side ^ 2, layers);
        require(std::abs(value - reflected) < 1e-5f, "asymmetric network value");
      }
      const auto mask = b.open[b.p];
      b.push(relay::graph.index[mask][rng.below(relay::graph.degree[mask])]);
    }
  }
}

// A short, legal spiral creates more than 512 distinct complete turns.
// Compare staged and direct enumeration without depending on clock speed.
void widening_regression() {
  Board b;
  for (const char d : std::string_view("0244660002"))
    require(b.play(std::string_view(&d, 1)), "invalid spiral fixture");

  auto& search = relay::player;
  const auto saved = search.par;
  search.par.work = 1;  // Disable the wall clock while expanding by hand.
  search.par.width = search.par.rootWidth = 512;  // Constrain the last 864-wide stage for this test.
  search.steps = search.leaves = search.depth = search.expansions = 0;
  search.stopped = false;
  search.tree.assign(2, {});
  search.paths.clear();
  auto advance = [&](int expected) {
    search.expand(b, 0, 1);
    search.backup(search.tree[1]);
    require(search.tree[1].count == expected, "wrong widening stage");
  };
  advance(32);
  search.tree[search.tree[1].first].visits = 7;
  advance(96);
  require(search.tree[search.tree[1].first].visits == 7, "lost search at 96");
  advance(288);
  const auto partial = search.tree[1];
  require(search.tree[partial.first].visits == 7, "lost existing search");
  for (int k = partial.first; k < partial.first + partial.count; ++k) {
    search.tree[k].closed = true;
    search.tree[k].value = relay::Win;
  }
  search.backup(search.tree[1]);
  require(!search.tree[1].closed && search.tree[1].widen < 0,
          "sampled losses cannot prove a loss");

  // Stop at the next time check. A partially appended batch must roll back.
  const auto nodes = search.tree.size();
  const auto paths = search.paths;
  search.steps = 255;
  search.par.work = 0;
  search.deadline = relay::Clock::time_point::min();
  search.expand(b, 0, 1);
  require(search.stopped && search.tree.size() == nodes &&
              search.paths == paths && search.tree[1].first == partial.first,
          "interrupted widening changed the committed replies");
  search.stopped = false;
  search.par.work = 1;
  advance(512);
  search.expand(b, 0, 0);
  require(search.tree[0].count == 512, "direct traversal missed actions");
  for (int k = 0; k < 512; ++k) {
    const int child = search.tree[1].first + k;
    Board after = b;
    require(after.play(search.action(child)), "bad widened action");
    require(search.tree[child].landing == after.p, "lost landing on replay");
    require(search.action(search.tree[0].first + k) ==
                search.action(search.tree[1].first + k),
            "widening changed the deterministic prefix");
  }
  // Check all routes against an independently rebuilt vertex sum, in
  // both orientations. Repeated landings exercise the incremental path.
  for (int side : {0, 1}) {
    ++search.batch;
    for (int k = 0; k < 512; ++k) {
      Board after = b;
      Bits visited = 0;
      for (char d : search.action(search.tree[0].first + k)) {
        visited |= relay::bit(after.p);
        after.push(d - '0');
      }
      const auto layers = after.distances();
      const auto& model = relay::network;
      relay::Model::Row edges{};
      model.addEdges(edges, after, side);
      auto canonical = edges;
      for (int d = 0; d < 8; ++d)
        for (Bits m = layers[d]; m; m &= m - 1) {
          const int p = relay::first(m);
          canonical.add(model.w[relay::feature(p, d, relay::degree(after, p), side)]);
        }
      auto gathered = edges;
      search.gather<16>(gathered, after, side, visited, layers);
      require(!std::memcmp(&canonical, &gathered, sizeof gathered), "incremental vertex sum");
#if defined(__x86_64__)
      if (__builtin_cpu_supports("avx2")) {
        float outputs[32]{};
        auto wide = edges;
        search.simd(wide, after, side, visited, layers, outputs);
        require(!std::memcmp(&canonical, &wide, sizeof wide), "wide vertex sum");
        require(std::abs(model.finish(outputs) - model.predict(canonical)) < 1.e-5f,
                "wide prediction mismatch");
      }
#endif
    }
  }
  search.par = saved;
}

// Many rebound trails terminate at a shared point. A slightly worse
// evaluation can still justify checking an unexamined landing first.
void endpoint_regression() {
  auto& search = relay::player;
  search.tree.assign(13, {});
  auto& root = search.tree[0];
  root.first = 1;
  root.count = 12;
  root.visits = 81;
  for (int i = 4; i <= 12; ++i) search.tree[i].closed = true;
  search.tree[1].landing = search.tree[2].landing = 44;
  search.tree[1].visits = 80;
  search.tree[1].value = .8f;
  search.tree[3].landing = 45;
  search.tree[3].value = .1f;
  search.depth = 3;
  require(search.select(root) == 3, "missing new landing bonus");
  root.count = 11;
  require(search.select(root) == 2, "landing bonus for a narrow parent");
}

// The opponent's exact trail may start at one of many sibling nodes.
// Require both the ball and the edge set, including when hashes match.
void reuse_regression() {
  auto& search = relay::player;
  search.held = 0;
  search.par.work = 36000;
  Board b;
  const auto ours = search.play(b, 0, 0);
  require(b.play(ours), "invalid start of saved line");
  const auto& parent = search.tree[search.held];
  int chosen = -1;
  for (int j = parent.first; j < parent.first + parent.count; ++j) {
    const auto& c = search.tree[j];
    if (c.count && !c.closed && !c.truncated &&
        (chosen < 0 || search.tree[chosen].visits < c.visits)) chosen = j;
  }
  require(chosen >= 0, "missing reusable early reply");
  require(b.play(search.action(chosen)), "invalid saved reply");
  require(search.findReply(b, 0) == chosen, "missing saved branch");
  require(search.findReply(b, 1) == 0, "wrong player");
  Board mismatch = b;
  mismatch.lanes[1] ^= relay::bit(55);
  require(search.findReply(mismatch, 0) == 0, "reused a different edge set");
  mismatch = b;
  ++mismatch.p;
  require(search.findReply(mismatch, 0) == 0, "reused a different ball position");
  const auto old = search.tree[chosen];
  search.par.work = 1;
  const auto move = search.play(b, 0, 0);
  require(search.tree[0].first == old.first && search.tree[0].visits > old.visits,
          "failed to extend the retained subtree");
  require(b.play(move), "illegal turn from saved subtree");
}

// At each forced bounce current ownership must stay unchanged.
void opening_regression() {
  Board b;
  for (const char* turn : {"6", "7", "4", "7"}) require(b.play(turn), "book fixture");
  require(relay::opening(b) == "21", "missing two-edge continuation");
  require(b.play(relay::opening(b)), "invalid two-edge continuation");
}

}  // namespace

int main() {
  random_games();
  search_games();
  reflection_regression();
  reuse_regression();
  widening_regression();
  endpoint_regression();
  opening_regression();
}
