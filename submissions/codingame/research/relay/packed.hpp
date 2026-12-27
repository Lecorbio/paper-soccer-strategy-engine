#pragma once
#include "value.hpp"
namespace relay {
// A fixed-point first layer lets the compiler vectorize the sparse sum.
// The exporter bounds every hidden unit before emitting any weights.
template <int H, int K> struct Packed {
  struct alignas(16) Row {
    int16_t v[H];
    void add(const Row &r) {
      using Vec = int16_t __attribute__((vector_size(16)));
      int i = 0;
      for (; i + 8 <= H; i += 8) {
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
  float scale, u[H][K], z[K];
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
    // The header starts with 40 edge-mask bytes, the dictionary size,
    // 105 vertex dictionary indices and the eight-byte dictionary entries.
    // Then come H context selectors and K*(H+1) low bytes of dense weights.
    size_t group = 146 + bytes[40] * 8, lo = group + H;
    size_t pos = lo + H * K + K;
    auto get16 = [&]() {
      int x = bytes[pos] + 256 * bytes[pos + 1];
      pos += 2;
      return x;
    };
    int freq[2][256]{}, cum[2][256];
    uint8_t lut[2][4096];
    for (int k = 0; k < 2; ++k) {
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
    // Four earlier feature rows and the earlier channels of this row
    // predict each integer. The signed residual restores the exact byte.
    int8_t coeff[H * (H + 7) / 2];
    for (auto &c : coeff)
      c = next(0);
    for (int i = 0; i < FEATURES; ++i) {
      int j0 = i < 316 ? i : (i - 316) % 57;
      int mask = i < 316 ? 0 : 146 + 8 * bytes[41 + (i - 316) / 57];
      if (!(bytes[mask + j0 / 8] >> (j0 % 8) & 1)) {
        w[i] = {};
        continue;
      }
      int p = (i - 316) / 57;
      int lag[] = {i - 8, i - 57, i - 513, i - (2 * (p % 9) - 8) * 57};
      int k = 0;
      for (int j = 0; j < H; ++j) {
        int estimate = 32;
        for (int f : lag) {
          int c = coeff[k++];
          if (f >= 316 && f < i)
            estimate += c * w[f].v[j];
        }
        for (int h = 0; h < j; ++h)
          estimate += coeff[k++] * w[i].v[h];
        w[i].v[j] = int8_t(next(bytes[group + j]) + (estimate >> 6));
      }
    }
    auto weight = [&]() { return dense * int16_t(256 * next(1) + int8_t(bytes[lo++])); };
    for (auto &row : u)
      for (float &x : row)
        x = weight();
    for (float &x : z)
      x = weight();
    assert(state == (1u << 23));
  }
  void addEdges(Row &r, const Board &b, int t, int firstEdge = 0) const {
    for (int i = firstEdge; i < b.used; ++i)
      r.add(w[graph.transform[t][b.edges[i]]]);
  }
  float predict(const Row &r) const {
    float a[K]{};
    for (int j = 0; j < H; ++j) {
      float x = activate(scale * r.v[j]);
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
