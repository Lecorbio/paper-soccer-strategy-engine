#pragma once
#include "board.hpp"

namespace relay {
constexpr int orient(int p, int t) {
  if (t & 2)
    p = mirror(p);
  return (t & 1) ? rotate(p) : p;
}
inline int feature(int p, int d, int n, int t) {
  return EDGES + vertex(orient(p, t)) * 57 + (d == 7 ? 56 : d * 8 + std::max(n - 1, 0));
}
inline int degree(const Board &b, int p) { return goal(p) < 0 ? graph.degree[b.open[p]] : 0; }
inline float activate(float x) { return x < 0 ? 0.01f * x : x * x; }
inline float leaky(float x) { return x < 0 ? 0.01f * x : x; }

template <int H, int K> struct Net {
  static constexpr int weights = FEATURES * H + H * K + K;
  struct Row {
    float v[H];
    void add(const Row &r) {
      using Vec = float __attribute__((vector_size(16)));
      int i = 0;
      for (; i + 4 <= H; i += 4) {
        Vec x, y;
        std::memcpy(&x, v + i, 16);
        std::memcpy(&y, r.v + i, 16);
        x += y;
        std::memcpy(v + i, &x, 16);
      }
      for (; i < H; ++i)
        v[i] += r.v[i];
    }
  };
  Row w[FEATURES];
  float u[H][K], z[K];
  void load(const float *x) {
    std::memcpy(w, x, sizeof w);
    std::memcpy(u, x + FEATURES * H, sizeof u);
    std::memcpy(z, x + FEATURES * H + H * K, sizeof z);
  }
  void addEdges(Row &r, const Board &b, int t, int firstEdge = 0) const {
    for (int i = firstEdge; i < b.used; ++i)
      r.add(w[graph.transform[t][b.edges[i]]]);
  }
  float predict(const Row &r) const {
    float a[K]{};
    for (int j = 0; j < H; ++j) {
      float x = activate(r.v[j]);
      for (int k = 0; k < K; ++k)
        a[k] += x * u[j][k];
    }
    float y = 0;
    for (int k = 0; k < K; ++k)
      y += leaky(a[k]) * z[k];
    return std::tanh(y);
  }
  float value(Row r, const Board &b, int t, const std::array<Bits, 8> &ds) const {
    if (t >= 2 || !b.open[b.p] || goal(b.p) >= 0) {
      for (int d = 0; d < 8; ++d)
        for (Bits m = ds[d]; m; m &= m - 1) {
          int p = first(m);
          r.add(w[feature(p, d, degree(b, p), t)]);
        }
      return predict(r);
    }
    for (int d = 0; d < 7; ++d) {
      for (int h = 0; h < 2; ++h) {
        for (U64 bits = U64(ds[d] >> (h * 64)); bits; bits &= bits - 1) {
          int p = __builtin_ctzll(bits) + h * 64;
          r.add(w[uint16_t(b.base[p] >> (16 * t)) + d * 8]);
        }
      }
    }
    for (Bits m = ds[7]; m; m &= m - 1)
      r.add(w[feature(first(m), 7, 0, t)]);
    return predict(r);
  }
};
} // namespace relay
