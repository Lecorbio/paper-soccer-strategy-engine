#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace relay {
using U64 = uint64_t;
using Bits = __uint128_t;
using Clock = std::chrono::steady_clock;
constexpr int N = 117, EDGES = 316, FEATURES = 6301;
constexpr int dx[] = {0, 1, 1, 1, 0, -1, -1, -1}, dy[] = {-1, -1, 0, 1, 1, 1, 0, -1};
constexpr int jump[] = {-9, -8, 1, 10, 9, 8, -1, -10};
constexpr Bits bit(int p) { return Bits(1) << p; }
constexpr int rotate(int p) { return 116 - p; }
constexpr int mirror(int p) { return p + 8 - 2 * (p % 9); }
constexpr int goal(int p) { return p < 9 ? 0 : p >= 108 ? 1 : -1; }
constexpr int vertex(int p) {
  return p < 9 ? 99 + (p - 3) * 2 : p >= 108 ? 100 + (p - 111) * 2 : p - 9;
}
constexpr Bits north = Bits(7) << 3, south = Bits(7) << 111, nets = north | south;
constexpr Bits net(int s) { return s ? south : north; }
inline int first(Bits b) {
  return U64(b) ? __builtin_ctzll(U64(b)) : 64 + __builtin_ctzll(U64(b >> 64));
}
inline int pop(Bits b) { return __builtin_popcountll(U64(b)) + __builtin_popcountll(U64(b >> 64)); }
struct Rng {
  U64 state;
  unsigned operator()() {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return unsigned((state * 2685821657736338717ULL) >> 32);
  }
  unsigned below(unsigned n) { return unsigned((U64((*this)()) * n) >> 32); }
  float uniform() { return float((*this)() >> 8) / 16777216.0f; }
};

struct Topology {
  uint8_t open[N]{}, degree[256]{}, index[256][8]{};
  uint16_t id[N][8]{}, transform[4][EDGES]{};
  Bits lanes[8]{}, marked = 0;
  U64 keys[EDGES]{};
  Topology() {
    Rng rng{41251729};
    int count = 0;
    auto link = [&](int p, int d) {
      int q = p + jump[d];
      if (open[p] >> d & 1)
        return;
      assert(count < EDGES);
      open[p] |= 1 << d;
      open[q] |= 1 << (d ^ 4);
      lanes[d] |= bit(p);
      lanes[d ^ 4] |= bit(q);
      id[p][d] = id[q][d ^ 4] = count;
      U64 hi = rng();
      keys[count++] = (hi << 32) | rng();
    };
    // Same edge numbering as the compact value model. Goal points are
    // sinks in play. Reverse edges exist only to support reverse floods.
    constexpr int order[] = {7, 6, 5, 0, 4, 1, 2, 3};
    for (int p = 9; p < 108; ++p) {
      int x = p % 9, y = p / 9;
      for (int d : order) {
        int u = x + dx[d], v = y + dy[d];
        if (u < 0 || u > 8 || v < 1 || v > 11)
          continue;
        if ((x == 0 || x == 8) && x == u)
          continue;
        if ((y == 1 || y == 11) && y == v && x != 4 && u != 4)
          continue;
        link(p, d);
      }
      if ((y == 1 || y == 11) && x >= 3 && x <= 5)
        for (int u = 3; u <= 5; ++u)
          if (std::abs(x - u) <= 1 && (x != u || x == 4))
            link(p, (y == 1 ? 8 + u - x : 4 + x - u) % 8);
    }
    assert(count == EDGES);
    for (int p = 9; p < 108; ++p) {
      if (open[p] != 255)
        marked |= bit(p);
      for (int d = 0; d < 8; ++d)
        if (open[p] >> d & 1) {
          int e = id[p][d], m = (-d) & 7;
          transform[0][e] = e;
          transform[1][e] = id[rotate(p)][d ^ 4];
          transform[2][e] = id[mirror(p)][m];
          transform[3][e] = id[rotate(mirror(p))][m ^ 4];
        }
    }
    for (int mask = 0; mask < 256; ++mask)
      for (int m = mask; m; m &= m - 1)
        index[mask][degree[mask]++] = __builtin_ctz(m);
  }
};
inline const Topology graph;

struct Board {
  Bits lanes[8], marked;
  U64 key = 0;
  uint8_t open[N];
  // Distance-zero feature IDs packed as two 16-bit integers per point.
  // Each new edge lowers both free degrees. The feature IDs start at
  // 316 or higher, so the two halves can be updated by one subtraction.
  // Points with no exits use the special distance-7 row at every handover.
  static constexpr uint32_t both = 0x00010001;
  uint32_t base[N]{};
  int p = 58, used = 0;
  uint16_t edges[EDGES]{};
  Board() : marked(graph.marked) {
    std::memcpy(lanes, graph.lanes, sizeof lanes);
    for (int j = 0; j < N; ++j)
      for (int t = 0; t < 2; ++t)
        base[j] |= uint32_t(EDGES + vertex(t ? rotate(j) : j) * 57 +
                            (goal(j) < 0 ? graph.degree[graph.open[j]] - 1 : 0))
                   << (t * 16);
    std::memcpy(open, graph.open, sizeof open);
  }
  // A fresh intersection has all eight exits, including the two mouth
  // centres. The kickoff intersection becomes marked on the first step.
  bool bounce(int q) const { return open[q] != 255; }
  void push(int d) {
    assert(open[p] >> d & 1);
    int q = p + jump[d], e = graph.id[p][d];
    edges[used++] = e;
    key ^= graph.keys[e];
    base[p] -= both;
    base[q] -= both;
    open[p] ^= 1 << d;
    open[q] ^= 1 << (d ^ 4);
    lanes[d] ^= bit(p);
    lanes[d ^ 4] ^= bit(q);
    marked |= bit(p) | bit(q);
    p = q;
  }
  void undo(int d, Bits before) {
    int q = p;
    p -= jump[d];
    marked = before;
    key ^= graph.keys[edges[--used]];
    base[p] += both;
    base[q] += both;
    open[p] ^= 1 << d;
    open[q] ^= 1 << (d ^ 4);
    lanes[d] ^= bit(p);
    lanes[d ^ 4] ^= bit(q);
  }
  bool play(std::string_view moves) {
    if (moves.empty())
      return false;
    bool more = true;
    for (char c : moves) {
      int d = c - '0';
      if (!more || unsigned(d) >= 8 || !(open[p] >> d & 1) || goal(p) >= 0)
        return false;
      more = bounce(p + jump[d]);
      push(d);
      more = more && open[p] && goal(p) < 0;
    }
    return !more;
  }
  Bits spread(Bits u) const {
    return ((u & lanes[0]) >> 9) | ((u & lanes[1]) >> 8) | ((u & lanes[2]) << 1) |
           ((u & lanes[3]) << 10) | ((u & lanes[4]) << 9) | ((u & lanes[5]) << 8) |
           ((u & lanes[6]) >> 1) | ((u & lanes[7]) >> 10);
  }
  // A shot exists iff a simple path to the net uses only marked
  // intermediate intersections. A loop can always be erased.
  int shot(int side, char *dirs) const {
    int prev[N], queue[N], head = 0, tail = 1;
    Bits seen = bit(p);
    queue[0] = p;
    while (head < tail) {
      int v = queue[head++];
      for (int m = open[v]; m; m &= m - 1) {
        int d = __builtin_ctz(m), q = v + jump[d];
        if (seen & bit(q))
          continue;
        if (goal(q) == side) {
          int n = 0;
          dirs[n++] = char('0' + d);
          while (v != p) {
            d = prev[v];
            dirs[n++] = char('0' + d);
            v -= jump[d];
          }
          std::reverse(dirs, dirs + n);
          return n;
        }
        if (goal(q) < 0 && bounce(q)) {
          seen |= bit(q);
          prev[q] = d;
          queue[tail++] = q;
        }
      }
    }
    return 0;
  }
  // Each wave crosses a single hitherto unused point. The closure
  // along marked vertices costs nothing. Never travel through a goal.
  Bits layer(Bits wave, Bits &seen, Bits &next) const {
    Bits group = wave;
    next = 0;
    while (wave) {
      Bits reach = spread(wave) & ~seen;
      seen |= reach;
      next |= reach & ~(marked | nets);
      group |= reach & (marked | nets);
      wave = reach & marked & ~nets;
    }
    return group;
  }
  std::array<Bits, 8> distances() const {
    std::array<Bits, 8> layers{};
    Bits wave = bit(p), seen = wave;
    for (int d = 0; wave && d < 7; ++d)
      layers[d] = layer(wave, seen, wave);
    layers[7] = ((((Bits(1) << 99) - 1) << 9) | nets) & ~seen;
    layers[7] |= wave;
    return layers;
  }
};
} // namespace relay
