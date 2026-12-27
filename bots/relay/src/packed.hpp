#pragma once
#include "value.hpp"
#include <type_traits>

namespace relay {
// Store one learned set of rows. The second half of a row is copied
// from its horizontal reflection after decoding, before the first turn.
template <int H, int K> struct Packed {
  struct alignas(16) Row {
    int16_t v[2 * H];
    // Unsigned lanes give defined modulo-65536 arithmetic during a replacement.
    // The trained network bounds every complete sum in signed 16-bit range.
    template <int W = 16>
    __attribute__((always_inline)) void combine(const Row &r, const Row *prev = nullptr) {
      using V16 = uint16_t __attribute__((vector_size(16)));
      using V32 = uint16_t __attribute__((vector_size(32)));
      using Vec = std::conditional_t<W == 16, V16, V32>;
      static_assert(sizeof(Vec) == W && 4 * H % W == 0);
      for (int i = 0; i < 2 * H; i += W / 2) {
        Vec a, b, c;
        std::memcpy(&a, v + i, W);
        std::memcpy(&b, r.v + i, W);
        if (prev) {
          std::memcpy(&c, prev->v + i, W);
          b -= c;
        }
        a += b;
        std::memcpy(v + i, &a, W);
      }
    }
    void add(const Row &r) { combine<16>(r); }
  };
  Row w[FEATURES];
  float scale, u[H][K], z[K], fold[H][K];
  void load(std::string_view code, float step, float dense) {
    scale = step;
    std::vector<uint8_t> bytes;
    auto digit = [](unsigned char c) { return c - 33 - (c > 34) - (c > 63) - (c > 92); };
    unsigned word = 0, bits = 0;
    for (size_t i = 0; i < code.size(); i += 2) {
      word |= unsigned(91 * digit(code[i]) + digit(code[i + 1])) << bits;
      bits += 13;
      while (bits >= 8) {
        bytes.push_back(uint8_t(word));
        word >>= 8;
        bits -= 8;
      }
    }
    // The header holds a 40-byte edge mask, a dictionary size, 105
    // dictionary indices and one eight-byte mask per dictionary entry.
    size_t group = 146 + bytes[40] * 8, lo = group + H;
    size_t pos = lo + H * K + K;
    auto get16 = [&]() {
      int x = bytes[pos] + 256 * bytes[pos + 1];
      pos += 2;
      return x;
    };
    // Each rANS context maps the low twelve bits back to one symbol.
    int freq[8][256]{}, cum[8][256];
    uint8_t lut[8][4096];
    for (int k = 0; k < 8; ++k) {
      int left = bytes[pos++], right = 256 - bytes[pos++], end = 0;
      for (int i = 0; i < 256; ++i) {
        if (i >= left && i < right)
          continue;
        int f = bytes[pos++];
        if (f == 255)
          f = get16();
        freq[k][i] = f;
        cum[k][i] = end;
        for (int j = 0; j < f; ++j)
          lut[k][end++] = i;
      }
      assert(end == 4096);
    }
    uint32_t state = get16();
    state |= uint32_t(get16()) << 16;
    auto next = [&](int k) {
      int slot = state & 4095;
      int s = lut[k][slot];
      state = freq[k][s] * (state >> 12) + slot - cum[k][s];
      while (state < (1u << 23))
        state = (state << 8) | bytes[pos++];
      return int8_t(s);
    };
    // Predict the next integer from four earlier features and all
    // preceding channels of the current row. The residual is lossless.
    int8_t coeff[H * (H + 7) / 2];
    for (auto &c : coeff)
      c = next(2);
    for (int i = 0; i < FEATURES; ++i) {
      int j0 = i < 316 ? i : (i - 316) % 57;
      int mask = i < 316 ? 0 : 146 + 8 * bytes[41 + (i - 316) / 57];
      if (!(bytes[mask + j0 / 8] >> (j0 % 8) & 1)) {
        w[i] = {};
        continue;
      }
      int p = (i - 316) / 57;
      int lag[] = {i - 8, i - 57, i - 513, i - (2 * (p % 9) - 8) * 57};
      int k = 0, shift = next(5);
      for (int j = 0; j < H; ++j) {
        int meta = bytes[group + j], level = std::clamp(shift + (meta >> 3) - 4, 0, 9);
        int estimate = 32 << level;
        for (int f : lag) {
          int c = coeff[k++];
          if (f >= 316 && f < i)
            estimate += c * w[f].v[j];
        }
        for (int h = 0; h < j; ++h)
          estimate += coeff[k++] * w[i].v[h];
        int delta = next(std::min(7, level + (meta & 7)));
        if (delta == -128) {
          int low = uint8_t(next(0));
          delta = low + 256 * int(next(0));
        }
        w[i].v[j] = (delta + (estimate >> (6 + level))) * (1 << level);
      }
    }
    auto weight = [&]() { return dense * int16_t(256 * next(3) + int8_t(bytes[lo++])); };
    for (auto &row : u)
      for (float &x : row)
        x = weight();
    for (float &x : z)
      x = weight();
    assert(state == (1u << 23));
    // Sum and difference channels evaluate the two orientations together.
    for (int j = 0; j < H; ++j)
      for (int k = 0; k < K / 2; ++k) {
        fold[j][k] = .5f * (u[j][k] + u[j][k + K / 2]);
        fold[j][k + K / 2] = .5f * (u[j][k] - u[j][k + K / 2]);
      }
    for (int i = 0; i < EDGES; ++i)
      std::copy_n(w[graph.transform[2][i]].v, H, w[i].v + H);
    for (int p = 0; p < N; ++p)
      if ((goal(p) < 0) || (bit(p) & nets))
        for (int i = 0; i < 57; ++i) {
          int dest = EDGES + vertex(p) * 57 + i, src = EDGES + vertex(mirror(p)) * 57 + i;
          std::copy_n(w[src].v, H, w[dest].v + H);
        }
  }
  void addEdges(Row &r, const Board &b, int t, int firstEdge = 0) const {
    for (int i = firstEdge; i < b.used; ++i)
      r.add(w[graph.transform[t][b.edges[i]]]);
  }
  template <int W = 16> __attribute__((always_inline)) void hidden(const Row &r, float *a) const {
    using V16 = float __attribute__((vector_size(16)));
    using V32 = float __attribute__((vector_size(32)));
    using V = std::conditional_t<W == 16, V16, V32>;
    static_assert(sizeof(V) == W && K % 16 == 0);
    constexpr int L = W / 4;
    V q[K / L]{};
    float s[H], d[H];
    for (int j = 0; j < H; ++j) {
      float x = activate(scale * r.v[j]), y = activate(scale * r.v[j + H]);
      s[j] = x + y;
      d[j] = x - y;
    }
    for (int j = 0; j < H; ++j)
      for (int k = 0; k < K / L; ++k) {
        V x;
        std::memcpy(&x, fold[j] + L * k, W);
        q[k] += x * (k < K / L / 2 ? s[j] : d[j]);
      }
    std::memcpy(a, q, sizeof q);
  }
  float finish(const float *a) const {
    const int O = K / 2;
    const float *b = a + O;
    float y = 0;
    for (int k = 0; k < O; ++k)
      y += (leaky(a[k] + b[k]) + leaky(a[k] - b[k])) * z[k];
    return std::tanh(.5f * y);
  }
  float predict(const Row &r) const {
    float h[K];
    hidden<16>(r, h);
    return finish(h);
  }
  float value(Row r, const Board &b, int t, const std::array<Bits, 8> &ds) const {
    for (int d = 0; d < 8; ++d)
      for (Bits m = ds[d]; m; m &= m - 1) {
        int p = first(m);
        r.add(w[feature(p, d, degree(b, p), t)]);
      }
    return predict(r);
  }
};
} // namespace relay
