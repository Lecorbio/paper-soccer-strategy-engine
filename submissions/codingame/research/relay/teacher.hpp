#pragma once
#include "value.hpp"
#include <fstream>
#include <tuple>
// Independent, offline-only reader for the public 256_32_32_net4 model
// from Jacek Dermont's QtPaperSoccer, revision 256ce57c76ae (Apache 2.0).
// The contest program includes neither these weights nor this reader.
// The file uses column-major board coordinates and orders edges by the
// larger endpoint, then the smaller. Its side to move attacks the south net.
struct Sparring {
  static constexpr int hidden = 256;
  struct Phase {
    float mid[256][32], dense[32][32], v[32], a[32], b[32];
  } head[3];
  using Row = relay::Net<hidden, 32>::Row;
  Row inputs[6301], offset;
  unsigned order[316];
  static int idx(int p) {
    if (p < 9)
      return p + 96;
    if (p >= 108)
      return p - 9;
    return p % 9 * 11 + (p / 9 - 1);
  }
  void load(const char *file) {
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    in.read((char *)inputs, sizeof inputs);
    in.read((char *)&offset, sizeof offset);
    in.read((char *)head, sizeof head);
    if (in.peek() != -1)
      throw std::runtime_error("invalid external model length");
    using namespace relay;
    std::vector<std::tuple<int, int, int>> numbered;
    for (int p = 0; p < N; ++p)
      for (int m = graph.open[p]; m; m &= m - 1) {
        int d = __builtin_ctz(m), q = p + jump[d];
        if (q > p)
          numbered.emplace_back(std::max(idx(p), idx(q)), std::min(idx(p), idx(q)), graph.id[p][d]);
      }
    std::sort(numbered.begin(), numbered.end());
    assert(numbered.size() == 316);
    for (int k = 0; k < 316; ++k)
      order[std::get<2>(numbered[k])] = k;
  }
  void addEdges(Row &r, const relay::Board &b, int t, int firstEdge = 0) const {
    for (int i = firstEdge; i < b.used; ++i)
      r.add(inputs[order[relay::graph.transform[t ^ 1][b.edges[i]]]]);
  }
  float value(const relay::Board &b, int t) const {
    using namespace relay;
    Row s{};
    addEdges(s, b, t);
    // The desktop evaluator counts the turns begun, resetting the
    // origin to zero. This feature flood can cross goal vertices.
    Bits marked = b.marked | nets | bit(b.p);
    Bits wave = bit(b.p), visited = wave;
    std::array<Bits, 8> ds{};
    ds[0] = wave;
    for (int cost = 1; cost <= 6 && wave; ++cost) {
      Bits arrivals = 0;
      while (wave) {
        Bits reach = b.spread(wave) & ~visited;
        arrivals |= reach;
        visited |= reach;
        wave = reach & marked;
      }
      ds[cost] = arrivals;
      wave = arrivals & ~marked;
    }
    ds[7] = ((((Bits(1) << 99) - 1) << 9) | nets) & ~visited;
    s.add(offset);
    for (int d = 0; d < 8; ++d)
      for (Bits m = ds[d]; m; m &= m - 1) {
        int p = first(m), v = idx(orient(p, t ^ 1)), g = degree(b, p);
        int cat = d < 7 ? 8 * d + std::max(g - 1, 0) : 56;
        s.add(inputs[316 + v * 57 + cat]);
      }
    const Phase &h = head[(b.used >= 60) + (b.used >= 100)];
    float a[32], z[32];
    std::memcpy(a, h.a, sizeof a);
    std::memcpy(z, h.b, sizeof z);
    for (int i = 0; i < 256; ++i) {
      float x = std::max(0.f, s.v[i]);
      if (x != 0)
        for (int j = 0; j < 32; ++j)
          a[j] += h.mid[i][j] * (x * x);
    }
    for (int i = 0; i < 32; ++i)
      for (int j = 0; j < 32; ++j)
        z[j] += leaky(a[i]) * h.dense[i][j];
    float v = 0;
    for (int j = 0; j < 32; ++j)
      v += h.v[j] * leaky(z[j]);
    return std::tanh(v);
  }
};
