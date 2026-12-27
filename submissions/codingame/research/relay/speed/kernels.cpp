#include <algorithm>
#include "board.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

// Validate the local feature lists before exposing their raw buffers to
// the numeric kernels. Each board contains 105 vertex IDs and 0..316 edges.
extern "C" int valid(const uint16_t *idx, int words) {
  int rows = 0;
  for (int k = 0; k < words; ++rows) {
    int n = idx[k++];
    if (n < 105 || n > 421 || n > words - k)
      return 0;
    for (int i = 0; i < n; ++i)
      if (idx[k++] >= 6301)
        return 0;
  }
  return rows;
}

template <int H>
int project(float *__restrict dst, const uint16_t *idx, int words, const float *__restrict w) {
  long n = 0;
  for (int k = 0; k < words;) {
    int count = idx[k++];
    float acc[H]{};
    for (int j = 0; j < count; ++j) {
      const float *p = w + H * int(idx[k++]);
      using V = float __attribute__((vector_size(16)));
      for (int t = 0; t < H; t += 4) {
        V x, y;
        __builtin_memcpy(&x, p + t, 16);
        __builtin_memcpy(&y, acc + t, 16);
        y += x;
        __builtin_memcpy(acc + t, &y, 16);
      }
    }
    __builtin_memcpy(dst, acc, sizeof acc);
    dst += H;
    ++n;
  }
  return n;
}

extern "C" int pre(float *dst, const uint16_t *idx, int words, const float *w, int h) {
  if (h == 24)
    return project<24>(dst, idx, words, w);
  if (h == 32)
    return project<32>(dst, idx, words, w);
  if (h == 40)
    return project<40>(dst, idx, words, w);
  if (h == 48)
    return project<48>(dst, idx, words, w);
  if (h == 64)
    return project<64>(dst, idx, words, w);
  return 0;
}

extern "C" int dense(float *dst, const uint16_t *idx, int words, int count, int width,
                     const int16_t *map) {
  int k = 0;
  for (int n = 0; n < count && k < words; ++n) {
    int len = idx[k++];
    for (int j = 0; j < len; ++j) {
      int i = map[idx[k++]];
      if (i >= 0)
        dst[i] = 1;
    }
    dst += width;
  }
  return k;
}

extern "C" int column(const uint16_t *idx, int words, const int16_t *map, int n, int32_t *offsets,
                      int32_t *entries, const int32_t *flip) {
  std::vector<std::vector<int32_t>> col(n);
  int row = 0;
  for (int k = 0; k < words; ++row) {
    int len = idx[k++];
    for (int j = 0; j < len; ++j) {
      int p = idx[k++];
      for (int t = 0; t < 2; ++t) {
        int id = map[t ? flip[p] : p];
        if (id < 0)
          continue;
        auto &v = col[id];
        // Low two bits identify original, reflected or shared contribution.
        if (!v.empty() && (v.back() >> 2) == row)
          v.back() = row * 4 + 2;
        else
          v.push_back(row * 4 + t);
      }
    }
  }
  int t = 0;
  offsets[0] = 0;
  for (int i = 0; i < n; ++i) {
    if (!col[i].empty())
      __builtin_memcpy(entries + t, col[i].data(), col[i].size() * sizeof(int32_t));
    t += col[i].size();
    offsets[i + 1] = t;
  }
  return row;
}

// One covariance-weighted coordinate descent pass per activation channel.
// q holds grid coordinates. The physical unit of each coordinate is scale.
template <int H>
int matrixCD(float *__restrict grad, const float *__restrict g, int n,
             const int32_t *__restrict scale, int32_t *__restrict q,
             const int32_t *__restrict order) {
  int changed = 0;
  for (int k = 0; k < n; ++k) {
    int i = order[k];
    float inv = 1.0f / g[i * n + i];
    float d[H];
    int any = 0;
    for (int j = 0; j < H; ++j) {
      int s = scale[i * H + j];
      int diff = -int(std::nearbyint(grad[i * H + j] * inv / s));
      q[i * H + j] += diff;
      d[j] = diff * s;
      any += bool(diff);
    }
    changed += any;
    if (!any)
      continue;
    for (int a = 0; a < n; ++a) {
      float x = g[n * i + a];
      if (x != 0)
        for (int j = 0; j < H; ++j)
          grad[H * a + j] += x * d[j];
    }
  }
  return changed;
}

extern "C" int matrixStep(float *grad, const float *g, int n, const int32_t *s, int32_t *q,
                          const int32_t *order, int h) {
  if (h == 24)
    return matrixCD<24>(grad, g, n, s, q, order);
  if (h == 32)
    return matrixCD<32>(grad, g, n, s, q, order);
  if (h == 40)
    return matrixCD<40>(grad, g, n, s, q, order);
  if (h == 48)
    return matrixCD<48>(grad, g, n, s, q, order);
  if (h == 64)
    return matrixCD<64>(grad, g, n, s, q, order);
  return 0;
}

// Refine each activated input row against the linearization of the full
// output. Reuse its small channel Hessian for all candidate unit steps.
template <int H>
int matrixRowCD(const int32_t *__restrict offsets, const int32_t *__restrict entries,
                const float *__restrict jac, const float *__restrict grams,
                float *__restrict residual, const float *__restrict g, float *__restrict penalty,
                int32_t *__restrict q, const int32_t *__restrict scale,
                const int32_t *__restrict order, int n, int budget) {
  int total = 0;
  for (int step = 0; step < n; ++step) {
    int i = order[step], a = offsets[i], b = offsets[i + 1];
    const int *scales = scale + i * H;
    if (a == b)
      continue;
    float grad[H], diff[H]{};
    __builtin_memcpy(grad, penalty + i * H, H * sizeof(float));
    for (int k = a; k < b; ++k) {
      int j = entries[k];
      const float *d = jac + j * H;
      float v = residual[j >> 2];
      for (int t = 0; t < H; ++t)
        grad[t] += v * d[t];
    }
    const float *hess = grams + i * H * H;
    float diag[H], reg = g[n * i + i];
    for (int t = 0; t < H; ++t)
      diag[t] = scales[t] * (hess[H * t + t] + reg) * .5f;
    bool any = false;
    for (int iter = 0; iter < budget; ++iter) {
      float gain = 0;
      int pick = -1, inc = 0;
      for (int t = 0; t < H; ++t) {
        float val = (std::abs(grad[t]) - diag[t]) * scales[t];
        if (val > gain) {
          int d = grad[t] < 0 ? 1 : -1;

          gain = val;
          pick = t;
          inc = d;
        }
      }
      if (pick < 0)
        break;
      any = true;
      ++total;
      q[i * H + pick] += inc;
      float delta = inc * scales[pick];
      diff[pick] += delta;
      const float *m = hess + pick * H;
      grad[pick] += delta * reg;
      for (int t = 0; t < H; ++t)
        grad[t] += m[t] * delta;
    }
    if (!any)
      continue;
    for (int k = a; k < b; ++k) {
      int j = entries[k];
      const float *d = jac + j * H;
      float sum = 0;
      for (int t = 0; t < H; ++t)
        sum += d[t] * diff[t];
      residual[j >> 2] += sum;
    }
    for (int j = 0; j < n; ++j) {
      float factor = g[n * i + j];
      if (factor != 0)
        for (int t = 0; t < H; ++t)
          penalty[j * H + t] += factor * diff[t];
    }
  }
  return total;
}

extern "C" int fineStep(const int32_t *offsets, const int32_t *entries, const float *jac,
                        const float *grams, float *residual, const float *g, float *penalty,
                        int32_t *q, const int32_t *scale, const int32_t *order, int n, int budget,
                        int h) {
  if (h == 24)
    return matrixRowCD<24>(offsets, entries, jac, grams, residual, g, penalty, q, scale, order, n,
                           budget);
  if (h == 32)
    return matrixRowCD<32>(offsets, entries, jac, grams, residual, g, penalty, q, scale, order, n,
                           budget);
  if (h == 40)
    return matrixRowCD<40>(offsets, entries, jac, grams, residual, g, penalty, q, scale, order, n,
                           budget);
  if (h == 48)
    return matrixRowCD<48>(offsets, entries, jac, grams, residual, g, penalty, q, scale, order, n,
                           budget);
  if (h == 64)
    return matrixRowCD<64>(offsets, entries, jac, grams, residual, g, penalty, q, scale, order, n,
                           budget);
  return 0;
}

extern "C" void mirror_map(int32_t *flip) {
  using namespace relay;
  for (int i = 0; i < EDGES; ++i)
    flip[i] = graph.transform[2][i];
  for (int p = 0; p < N; ++p)
    if (goal(p) < 0 || (bit(p) & nets))
      for (int i = 0; i < 57; ++i)
        flip[EDGES + vertex(p) * 57 + i] = EDGES + vertex(mirror(p)) * 57 + i;
}
