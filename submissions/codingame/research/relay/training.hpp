#pragma once
#ifndef RELAY_NO_MAIN
#include "value.hpp"
#endif
#include <bit>
#include <fstream>
#include <stdexcept>
namespace data {
using namespace relay;
// Streams store a complete-turn state (ball, side, occupied edges), the
// estimated and blended values, and a sample weight. For individual turns
// result is -1/0/1. A group instead uses its size at the root and negative
// ordinals for sibling positions. Grouped and ordinary streams stay separate.
struct Sample {
  U64 bits[5]{};
  uint8_t p, side, ply;
  int8_t result = 0;
  float value, target = 0, weight = 1;
  Sample() = default;
  Sample(const Board &b, int s, float v, int t) : p(b.p), side(s), ply(t), value(v) {
    for (int i = 0; i < b.used; ++i)
      bits[b.edges[i] / 64] |= U64(1) << (b.edges[i] % 64);
  }
};
static_assert(sizeof(Sample) == 56);

// Read the file bits before doing any floating-point arithmetic. The
// volatile round trip keeps fast-math from folding the check to true.
inline bool finite_score(const float &score) {
  const volatile uint32_t bits = std::bit_cast<uint32_t>(score);
  return (bits & 0x7f800000u) != 0x7f800000u;
}

// Edge order within a completed turn is immaterial to the next decision.
// Reconstruct the graph in increasing edge index for deterministic input.
inline Board decode(const Sample &s) {
  if (s.side > 1 || s.p < 9 || s.p >= 108 || (s.bits[4] >> (EDGES - 256)))
    throw std::invalid_argument("invalid side, ball or edge set");
  struct Map {
    uint8_t from[EDGES], dir[EDGES];
    Map() {
      for (int p = 9; p < 108; ++p)
        for (int mask = graph.open[p]; mask; mask &= mask - 1) {
          int d = __builtin_ctz(mask), e = graph.id[p][d];
          from[e] = p;
          dir[e] = d;
        }
    }
  };
  static const Map map;
  Board b;
  for (int j = 0; j < 5; ++j)
    for (U64 k = s.bits[j]; k; k &= k - 1) {
      int e = j * 64 + __builtin_ctzll(k);
      b.p = map.from[e];
      b.push(map.dir[e]);
    }
  b.p = s.p;
  return b;
}
} // namespace data
