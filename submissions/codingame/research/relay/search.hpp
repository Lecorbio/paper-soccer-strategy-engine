#pragma once
#include "value.hpp"
namespace relay {
constexpr float Win = 4.0f;
constexpr float tick = 0.005f;
constexpr float proof = 3.0f;
inline float invert(float value) {
  return value > proof ? tick - value : value < -proof ? -value - tick : -value;
}
struct Parameters {
  float exploration = 0.22f;
  float unvisited = 0.23f;
  float visitWeight = 0.11f;
  int width = 192;
  int rootWidth = 1500;
  int work = 0;
};
struct Node {
  int first, count, visits;
  float value;
  int path;
  // 316 drawable edges and 117 vertices fit in 9 and 7 bits.
  uint16_t length : 9;
  uint16_t landing : 7 = 0; // Final intersection after all rebounds.
  bool closed;
  // 0 is exhaustive. A nonzero byte remembers the value before the
  // first sample, so widening never confuses a backup with a prior.
  uint8_t truncated;
  // A negative target forces a full final expansion after every sampled
  // action closes. Never treat a partial set of losing moves as a proof.
  uint16_t sampled = 0;
  int16_t widen = 0;
  float mean = 0;
};
// Nodes are complete handovers. A trail whose internal points are all
// rebounds is an action, regardless of how many edges it consumes.
template <class Model> struct Search {
  const Model &model;
  Parameters par;
  Rng rng;
  std::vector<Node> tree;
  std::vector<char> paths;
  Clock::time_point deadline;
  int leaves, expansions, steps;
  bool stopped;
  // A turn has at most 65 unmarked landing points. Use a much looser
  // stack bound so the search is independent of changes to the topology.
  int stack[128], depth;
  int start, cap, edgeLimit, beginEdge, player;
  using Row = typename Model::Row;
  Row accum;
  char current[EDGES + 1];
  static constexpr int slots = 8192;
  U64 seen[slots]{};
  uint32_t when[slots]{}, serial = 0;
  bool complete, won;
  int samples, skip;
  explicit Search(const Model &netModel, U64 seed = 434354353) : model(netModel), rng{seed} {
    tree.reserve(1600512);
    paths.reserve(12100000);
  }
  bool check() {
    if (tree.size() >= 1600000 || paths.size() >= 12000000 ||
        (!par.work && Clock::now() >= deadline))
      stopped = true;
    return stopped;
  }
  std::string action(int i) const {
    return std::string(paths.data() + tree[i].path, tree[i].length);
  }
  // A net reached from the next ball using only points outside our
  // rebound component survives every possible internal route we could
  // draw. A handover using its final edge also cannot break that path.
  static bool noDefence(const Board &b, Bits group, Bits targets, int side) {
    Bits outside = b.marked & ~(group | nets);
    Bits wave = net(side ^ 1), used = wave;
    while (wave) {
      Bits q = b.spread(wave) & ~used;
      targets &= ~q;
      if (!targets)
        return true;
      wave = q & outside;
      used |= wave;
    }
    return false;
  }
  // Count safe handovers up to 3. Return 4 when the budget expires,
  // so an incomplete enumeration can never prove a loss.
  // A landing q cannot be an interior vertex of the opponent's scoring
  // path from q. Flood backward once for every possible pass, excluding
  // the source p only on that final edge because p-q is consumed.
  static int escapes(Board &b, int s, int &budget, int count = 0) {
    if (--budget < 0)
      return 4;
    Bits before = b.marked;
    int p = b.p, mask = b.open[p];
    Bits land = b.spread(bit(p)) & ~(before | nets);
    if (land) {
      Bits wave = net(s ^ 1), connected = wave;
      while (wave) {
        wave = b.spread(wave) & before & ~connected;
        connected |= wave;
      }
      count += pop(land & ~b.spread(connected & ~bit(p)));
      if (count > 3)
        return count;
    }
    for (int m = mask; m; m &= m - 1) {
      int d = __builtin_ctz(m), q = p + jump[d];
      if (!(before & bit(q)) || graph.degree[b.open[q]] <= 1)
        continue;
      b.push(d);
      count = escapes(b, s, budget, count);
      b.undo(d, before);
      if (count > 3)
        return count;
    }
    return count;
  }
  static constexpr Bits corners = bit(9) | bit(17) | bit(99) | bit(107);
  // Every drawable edge is represented once in the first four lanes:
  // d and d^4 are always a reverse pair. Verify all four after a hash
  // hit, plus the endpoint and player, so a collision cannot affect a proof.
  struct Hit {
    unsigned pos;
    float value;
    U64 key;
    Bits lanes[4];
  };
  static constexpr int cacheSize = 1 << 16;
  static constexpr bool useCache = requires(Model m) { m.scale; };
  std::unique_ptr<Hit[]> cache = useCache ? std::make_unique<Hit[]>(cacheSize) : nullptr;
  float evaluate(const Board &b, int side, Bits track = 0) {
    // Only packed accumulators are independent of edge addition order.
    if constexpr (!useCache)
      return uncached(b, side);
    auto &e = cache[b.key & (cacheSize - 1)];
    unsigned pos = b.p + side * N;
    if (e.key == b.key && e.pos == pos && !std::memcmp(b.lanes, e.lanes, sizeof e.lanes))
      return e.value;
    std::memcpy(e.lanes, b.lanes, sizeof e.lanes);
    e.key = b.key;
    e.pos = pos;
    return e.value = uncached(b, side, track);
  }
  // During one expansion all fresh handovers at the same landing have
  // the same receiver and final degree. Store the first route's vertex
  // sum, feature indices and distances. Later routes can change only
  // vertices on either trail or vertices whose distance band moved.
  // Edge contributions remain independent of this vertex cache.
  struct Shadow {
    U64 stamp = 0;
    Bits path;
    std::array<Bits, 8> bands;
    typename Model::Row sum;
    uint16_t row[N];
  } saved[N]{};
  U64 batch = 0;
  // Reuse the same vertex features for both widths. On x86 with AVX2,
  // calculate the dense outputs before leaving the wide function.
  template <int W>
  __attribute__((always_inline)) void gather(Row &r, const Board &b, int side, Bits track,
                                             const std::array<Bits, 8> &ds) {
    auto &a = saved[b.p];
    bool hit = batch && a.stamp == batch;
    auto z = hit ? a.sum : Row{};
    if (hit) {
      for (int d = 0; d < 8; ++d) {
        Bits m = ds[d];
        m &= ~a.bands[d] | track | a.path;
        for (int h = 0; h < 2; ++h)
          for (U64 k = U64(m >> (h * 64)); k; k &= k - 1) {
            int p = __builtin_ctzll(k) + 64 * h;
            int row = d == 7 ? feature(p, 7, 0, side) : uint16_t(b.base[p] >> (16 * side)) + d * 8;
            if (row == a.row[p])
              continue;
            auto &w = model.w[row];
            auto &old = model.w[a.row[p]];
            z.template combine<W>(w, &old);
          }
      }
    } else {
      for (int d = 0; d < 8; ++d) {
        Bits m = ds[d];
        for (int h = 0; h < 2; ++h)
          for (U64 k = U64(m >> (h * 64)); k; k &= k - 1) {
            int p = __builtin_ctzll(k) + 64 * h;
            int row = d == 7 ? feature(p, 7, 0, side) : uint16_t(b.base[p] >> (16 * side)) + d * 8;
            z.template combine<W>(model.w[row]);
            a.row[p] = row;
          }
      }
    }
    if (!hit) {
      a.sum = z;
      a.stamp = batch;
      a.bands = ds;
      a.path = track;
    }
    r.template combine<W>(z);
  }
#ifdef __x86_64__
  __attribute__((target("avx2"))) void simd(Row &r, const Board &b, int side, Bits track,
                                            const std::array<Bits, 8> &ds, float *h) {
    gather<32>(r, b, side, track, ds);
    model.template hidden<32>(r, h);
  }
#endif
  float uncached(const Board &b, int side, Bits track = 0) {
    Bits wave = bit(b.p), visited = wave;
    std::array<Bits, 8> ds{};
    ds[0] = b.layer(wave, visited, wave);
    if (ds[0] & net(side))
      return Win;
    Bits targets = wave & ~corners;
    if (!targets)
      return -Win;
    ds[1] = b.layer(wave, visited, wave);
    if ((ds[1] | ds[0]) & net(side ^ 1)) {
      bool forced;
      if (!region)
        forced = noDefence(b, ds[0], targets, side);
      else {
        Bits blocked =
            (ds[0] & net(side ^ 1)) ? b.spread((region & ~ds[0]) | net(side ^ 1)) : attack;
        forced = !(targets & ~blocked);
      }
      if (forced)
        return -Win + tick;
    }
    float penalty = 0;
    if ((ds[0] & net(side ^ 1)) && pop(ds[0] & ~nets) <= 10) {
      Board scratch = b;
      int budget = 16;
      int n = escapes(scratch, side, budget);
      if (!n)
        return -Win + tick;
      if (n <= 3)
        penalty = .14f * 1.5f / (.5f + n);
    }
    for (int d = 2; wave && d < 7; ++d)
      ds[d] = b.layer(wave, visited, wave);
    ds[7] = (((((Bits(1) << 99) - 1) << 9) | nets) & ~visited) | wave;
    auto r = accum;
    model.addEdges(r, b, side, beginEdge);
    float v;
    if constexpr (requires { r.template combine<16>(r); }) {
#ifdef __x86_64__
      if (__builtin_cpu_supports("avx2")) {
        float h[32];
        simd(r, b, side, track, ds, h);
        v = model.finish(h);
      } else
#endif
      {
        gather<16>(r, b, side, track, ds);
        v = model.predict(r);
      }
    } else
      v = model.value(r, b, side, ds);
    return v - (1.f - v * v) * penalty;
  }
  void add(int n, float value) {
    bool solved = std::abs(value) > proof;
    if (value < -proof)
      won = true;
    tree.push_back(Node{0, 0, 0, value, int(paths.size()), uint16_t(n), 0, solved, false});
    paths.insert(paths.end(), current, current + n);
  }
  Bits danger = 0, attack = 0, region = 0;
  static Bits reach(const Board &b, Bits front) {
    Bits seen = front;
    while (front) {
      front = b.spread(front) & b.marked & ~seen;
      seen |= front;
    }
    return seen;
  }
  // Cache what remains connected to the goals outside the current
  // rebound component. A trail within that component cannot cut an
  // external shot. Fall back to the full flood when it can cut one.
  void masks(const Board &b, int s) {
    Bits foe = reach(b, net(s ^ 1));
    if (foe & bit(b.p))
      foe &= ~reach(b, bit(b.p));
    danger = b.spread(foe);
    region = reach(b, net(s));
    if (region & bit(b.p))
      region = 0;
    attack = b.spread(region);
  }
  // Equal edge sets within one expansion have the same trail endpoint
  // by parity. Elide duplicate orders of drawing a loop.
  bool duplicate(U64 key) {
    int i = int(key) & (slots - 1);
    if (when[i] == serial && seen[i] == key)
      return true;
    when[i] = serial;
    seen[i] = key;
    return false;
  }
  void enumerate(Board &b, int n, Bits track = 0) {
    track |= bit(b.p);
    int p = b.p, mask = b.open[p], cnt = graph.degree[mask];
    int offset = cnt > 1 ? rng.below(cnt) : 0;
    Bits before = b.marked;
    for (int j = 0; j < cnt; ++j) {
      if (++steps > edgeLimit || ((steps & 255) == 0 && check())) {
        complete = false;
        return;
      }
      int d = graph.index[mask][offset];
      if (++offset == cnt)
        offset = 0;
      int q = p + jump[d];
      current[n] = char('0' + d);
      if (goal(q) >= 0 || graph.degree[b.open[q]] == 1) {
        if (goal(q) == player) {
          add(n + 1, -Win);
          return;
        }
        // Prefer a handover to blocking ourselves, and a block to
        // scoring an own goal, even if the opponent has a direct shot.
        float loss = Win + (goal(q) >= 0 ? 2 * tick : tick);
        if (int(tree.size()) == start ||
            (int(tree.size()) == start + 1 && tree[start].value > loss)) {
          if (int(tree.size()) > start) {
            tree.resize(start);
          }
          add(n + 1, loss);
        }
        continue;
      }
      bool rebound = b.bounce(q);
      bool direct = !rebound && (danger & bit(q));
      if (!direct)
        b.push(d);
      if (n < 2 || !duplicate(direct ? (b.key ^ graph.keys[graph.id[p][d]]) : b.key)) {
        if (rebound)
          enumerate(b, n + 1, track);
        else if (++samples > skip) {
          ++leaves;
          float value = direct ? Win : evaluate(b, player ^ 1, track);
          // A known loss cannot improve a live move. Retain one
          // legal response for the case where every move loses.
          if (int(tree.size()) == start + 1 && tree[start].value > Win) {
            tree.resize(start);
          }
          if (value < proof || int(tree.size()) == start) {
            add(n + 1, value);
            tree.back().landing = uint16_t(q);
          }
          if (int(tree.size()) - start >= cap || samples >= cap * 5 ||
              ((leaves & 63) == 0 && check()))
            complete = false;
        }
      }
      if (!direct)
        b.undo(d, before);
      if (!complete || won)
        return;
    }
  }
  void expand(Board &b, int s, int i) {
    if (!++serial) {
      std::memset(when, 0, sizeof when);
      ++serial;
    }
    ++expansions;
    ++batch;
    start = int(tree.size());
    samples = 0;
    // A high-branching reply gets a small initial budget. Replay the
    // exact DFS prefix on widening, skipping siblings already examined.
    cap = i == 0 ? par.rootWidth : par.width;
    int maximum = cap;
    if (i)
      cap = tree[i].widen ? std::abs(tree[i].widen) : std::min(cap, 32);
    skip = 0;
    if (tree[i].count > 0) {
      skip = tree[i].sampled;
      int first = tree[i].first, n = tree[i].count;
      for (int j = first; j < first + n; ++j) {
        const auto copy = tree[j];
        tree.push_back(copy);
      }
    }
    // Identical ordering for every visit to the same position.
    auto before = rng;
    rng.state = b.key | 1;
    edgeLimit = steps + std::max(1000, cap * 24);
    beginEdge = b.used;
    player = s;
    complete = true;
    won = false;
    accum = {};
    model.addEdges(accum, b, s ^ 1);
    size_t oldPaths = paths.size();
    masks(b, s);
    enumerate(b, 0);
    rng = before;
    if (stopped && i != 0) {
      tree.resize(start);
      paths.resize(oldPaths);
      return;
    }
    Node &a = tree[i];
    a.first = start;
    a.count = int(tree.size()) - start;
    a.truncated =
        complete ? 0 : (a.truncated ? a.truncated : std::clamp(int(128 + 126 * a.value), 1, 254));
    a.sampled = samples;
    a.widen = a.truncated && cap < maximum ? std::min(maximum, cap * 3) : 0;
    if (!a.count) {
      a.closed = true;
      a.value = complete ? -Win : -1.01f;
    }
  }
  int select(const Node &n) const {
    int best = -1;
    float score = -1e9f;
    float factor =
        (depth == 1 ? 1.16f : 1.f) * par.exploration * std::sqrt(std::log(float(n.visits + 1)));
    // Give an untested landing a chance before searching many variations
    // of one route. Discount only the effort spent on other paths.
    bool group = n.count >= 12 && n.visits > 1;
    int effort[N];
    if (group) {
      std::memset(effort, 0, sizeof effort);
      for (int k = n.first; k < n.first + n.count; ++k)
        effort[tree[k].landing] += tree[k].visits;
    }
    for (int k = n.first; k < n.first + n.count; ++k) {
      const Node &c = tree[k];
      if (c.closed)
        continue;
      float v = -c.value +
                (c.visits ? factor / std::sqrt(float(c.visits))
                          : (std::clamp(par.unvisited + .19f * (c.value + n.value), .06f, .56f)));
      if (c.visits)
        v += 0.56f * (c.value - c.mean);
      if (group) {
        int other = std::min(200, effort[c.landing] - c.visits);
        if (!c.visits && !other)
          v += 0.09f;
        if (other)
          v -= 0.21f * other / (4.f + other) / (1 + c.visits);
      }
      if (v > score) {
        score = v;
        best = k;
      }
    }
    return best;
  }
  void backup(Node &a) {
    ++a.visits;
    if (!a.count)
      return;
    float best = -10;
    bool closed = true;
    for (int k = a.first; k < a.first + a.count; ++k) {
      const Node &child = tree[k];
      best = std::max(best, invert(child.value));
      closed &= child.closed;
    }
    if (closed && a.widen)
      a.widen = -par.width;
    a.closed = (closed && !a.widen) || best > proof;
    a.value = a.truncated && best < -proof ? -1.01f : best;
    // A capped subset can miss strong replies. Retain some prior
    // value if the selected set is worse, preserving positive proofs.
    if (a.truncated && depth && best < proof) {
      float prior = (int(a.truncated) - 128) / 126.f;
      a.value += (a.widen ? .53f : .37f) * std::max(0.f, prior - a.value);
    }
    // Use the historical mean for selection and the final pick. A proof
    // always overrides it. Back up the current minimax value unchanged.
    a.mean += (a.value - a.mean) / a.visits;
  }
  void iteration(const Board &root, int s) {
    Board b = root;
    int i = 0;
    depth = 0;
    while (tree[i].count) {
      const auto &at = tree[i];
      if (at.widen < 0 || (at.widen > 0 && (at.value < -1.f || at.visits * 96 >= at.widen)))
        break;
      stack[depth++] = i;
      i = select(tree[i]);
      assert(i >= 0);
      const Node &c = tree[i];
      for (int j = c.path; j < c.path + c.length; ++j)
        b.push(paths[j] - '0');
      s ^= 1;
    }
    stack[depth++] = i;
    expand(b, s, i);
    if (stopped && i != 0)
      return;
    while (depth > 0)
      backup(tree[stack[--depth]]);
  }
  int choose() const {
    int best = 0;
    float score = -1e9f;
    const Node &a = tree[0];
    for (int k = a.first; k < a.first + a.count; ++k) {
      const Node &c = tree[k];
      float v = -c.value;
      if (v > proof)
        v += 100;
      else if (v < -proof)
        v -= 100;
      else
        v += par.visitWeight * std::log(1.0f + c.visits) +
             (c.visits ? 0.42f * (c.value - c.mean) : 0.f);
      if (v > score) {
        score = v;
        best = k;
      }
    }
    return best;
  }
  // The previous choice indexes its opponent replies. Keep the matching
  // subtree only after replaying that complete turn and checking every
  // remaining edge. Periodically discard the arena to bound storage.
  int held = 0, who = -1;
  Board previous;
  int findReply(const Board &b, int side) {
    if (!held || held >= int(tree.size()) || who != side || tree.size() > 850000 ||
        paths.size() > 5800000)
      return 0;
    const auto &a = tree[held];
    for (int j = a.first; j < a.first + a.count; ++j) {
      const auto &c = tree[j];
      if (!c.count || c.closed || b.used != previous.used + c.length)
        continue;
      Board x = previous;
      for (int p = c.path; p < c.path + c.length; ++p)
        x.push(paths[p] - '0');
      if (x.p == b.p && x.key == b.key && !std::memcmp(x.lanes, b.lanes, sizeof x.lanes))
        return j;
    }
    return 0;
  }
  std::string play(const Board &b, int side, int ms) {
    deadline = Clock::now() + std::chrono::milliseconds(ms);
    leaves = steps = expansions = 0;
    stopped = false;
    int prior = findReply(b, side);
    held = 0;
    if (prior) {
      tree[0] = tree[prior];
      if (tree[0].truncated)
        tree[0].widen = -par.rootWidth;
    } else {
      tree.clear();
      paths.clear();
      tree.push_back({});
    }
    int n = b.shot(side, current);
    if (n) {
      if (prior) {
        tree.resize(1);
        paths.clear();
      }
      add(n, -Win);
      tree[0] = {1, 1, 1, Win, 0, 0, 0, true, false};
      return action(1);
    }
    do {
      iteration(b, side);
    } while (!tree[0].closed && !stopped && (par.work ? leaves < par.work : !check()));
    if (tree[0].count) {
      held = choose();
      who = side;
      previous = b;
      auto move = action(held);
      previous.play(move);
      return move;
    }
    Board f = b;
    std::string move;
    while (f.open[f.p]) {
      int d = __builtin_ctz(f.open[f.p]);
      bool same = f.bounce(f.p + jump[d]);
      f.push(d);
      move += char('0' + d);
      if (!same || goal(f.p) >= 0)
        break;
    }
    return move;
  }
};
} // namespace relay
