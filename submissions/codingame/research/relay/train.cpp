// Sparse minibatch AdamW trainer for the complete-turn value function.
#include "training.hpp"
#include <random>
#include <numeric>
#include <iomanip>
#include <filesystem>
using namespace relay;
using namespace data;
namespace {
#ifndef H1
#define H1 40
#endif
#ifdef RELAY_MIRROR
constexpr int H2 = 16, lanes = 2;
#else
constexpr int H2 = 32, lanes = 1;
#endif
constexpr int A = H1, B = H2, layer = A * FEATURES, total = layer + lanes * A * B + B;
struct Example {
  U64 edges[5];
  uint16_t vertices[105];
  uint8_t side;
  float target, weight;
  int8_t groupSize;
};
uint16_t flip[FEATURES];
void maps() {
  for (int e = 0; e < EDGES; ++e) {
    flip[e] = graph.transform[2][e];
  }
  for (int p = 0; p < N; ++p)
    if ((goal(p) < 0) || (bit(p) & nets))
      for (int i = 0; i < 57; ++i)
        flip[EDGES + vertex(p) * 57 + i] = EDGES + vertex(mirror(p)) * 57 + i;
}
void unpack(const Sample &s, Example &example, bool groups) {
  Board board = data::decode(s);
  int n = 0;
  std::copy_n(s.bits, 5, example.edges);
  example.side = s.side;
  auto layers = board.distances();
  for (int d = 0; d < 8; ++d)
    for (Bits m = layers[d]; m; m &= m - 1) {
      int p = first(m);
      example.vertices[n++] = feature(p, d, degree(board, p), s.side);
    }
  assert(n == 105);
  example.target = s.target;
  example.weight = s.weight;
  if (!groups && s.result != 0) {
    // Early outcomes in noisy self-play are unreliable. Lean on
    // position scores more heavily near the start of the game.
    float a = std::clamp(.65f - .012f * s.ply, 0.f, .65f);
    example.target = std::clamp(s.value, -1.f, 1.f) * a + (1 - a) * s.target;
  }
  example.groupSize = groups ? s.result : 1;
}
struct Training {
  alignas(64) float params[total]{}, weights[total]{}, grad[total]{}, mean[total]{}, var[total]{};
  int steps = 0;
  float decay0 = .12f;
  float quant = 0.0f;
#ifdef RELAY_MIRROR
  // Save activations through the ranking loss. Sibling comparisons
  // and backpropagation must refer to the same pre-update network.
  struct State {
    uint16_t ids[421];
    int len;
    float a[2][A], b[2][B];
    float pred;
  };

  float predict(const Example &e, State &state, bool /*mirror*/ = false) const {
    auto &[ids, len, a, b, pred] = state;
    len = 0;
    std::memset(a, 0, sizeof a);
    std::memset(b, 0, sizeof b);
    for (int j = 0; j < 5; ++j)
      for (U64 word = e.edges[j]; word; word &= word - 1)
        ids[len++] = graph.transform[e.side][j * 64 + __builtin_ctzll(word)];
    __builtin_memcpy(ids + len, e.vertices, sizeof e.vertices);
    len += 105;
    for (int j = 0; j < len; ++j) {
      int k = ids[j];
      const float *p = weights + A * k;
      const float *q = weights + A * flip[k];
      for (int i = 0; i < A; ++i) {
        a[0][i] += p[i];
        a[1][i] += q[i];
      }
    }
    for (int i = 0; i < A; ++i) {
      float x = activate(a[0][i]), y = activate(a[1][i]);
      for (int k = 0; k < B; ++k) {
        float v = weights[layer + i * 2 * B + k], w = weights[layer + i * 2 * B + k + B];
        b[0][k] += x * v + y * w;
        b[1][k] += y * v + x * w;
      }
    }
    float y = 0;
    for (int k = 0; k < B; ++k)
      y += (leaky(b[0][k]) + leaky(b[1][k])) * weights[total - B + k];
    pred = std::tanh(.5f * y);
    return pred;
  }

  void back(const Example &e, const State &state, float residual) {
    const auto &[ids, len, a, b, pred] = state;
    float err = .5f * (pred - e.target + residual) * e.weight;
    float db[2][B], da[2][A];
    for (int k = 0; k < B; ++k) {
      grad[total - B + k] += err * (leaky(b[0][k]) + leaky(b[1][k]));
      for (int s = 0; s < 2; ++s)
        db[s][k] = err * weights[total - B + k] * (b[s][k] < 0 ? .01f : 1.f);
    }
    for (int i = 0; i < A; ++i) {
      float x = activate(a[0][i]), y = activate(a[1][i]), left = 0, right = 0;
      for (int k = 0; k < B; ++k) {
        int t = layer + i * B * 2 + k;
        grad[t] += x * db[0][k] + y * db[1][k];
        grad[t + B] += y * db[0][k] + x * db[1][k];
        left += weights[t] * db[0][k] + weights[t + B] * db[1][k];
        right += weights[t] * db[1][k] + weights[t + B] * db[0][k];
      }
      da[0][i] = left * (a[0][i] < 0 ? .01f : 2 * a[0][i]);
      da[1][i] = right * (a[1][i] < 0 ? .01f : 2 * a[1][i]);
    }
    for (int j = 0; j < len; ++j) {
      int k = ids[j];
      float *p = grad + A * k;
      float *q = grad + A * flip[k];
      for (int i = 0; i < A; ++i) {
        p[i] += da[0][i];
        q[i] += da[1][i];
      }
    }
  }

#else
  struct State {
    uint16_t input[421];
    int count;
    float a[A], b[B], pred;
  };
  float predict(const Example &e, State &state, bool mirror = false) const {
    auto &[input, count, a, b, pred] = state;
    count = 0;
    std::fill_n(a, A, 0.f);
    std::fill_n(b, B, 0.f);
    for (int j = 0; j < 5; ++j)
      for (U64 word = e.edges[j]; word; word &= word - 1)
        input[count++] = graph.transform[e.side][64 * j + __builtin_ctzll(word)];
    std::copy_n(e.vertices, 105, input + count);
    count += 105;
    if (mirror)
      for (int j = 0; j < count; ++j)
        input[j] = flip[input[j]];

    for (int j = 0; j < count; ++j) {
      const float *p = weights + A * input[j];
      for (int i = 0; i < A; ++i)
        a[i] += p[i];
    }
    for (int i = 0; i < A; ++i) {
      float x = activate(a[i]);
      for (int k = 0; k < B; ++k)
        b[k] += x * weights[layer + i * B + k];
    }
    float y = 0;
    for (int k = 0; k < B; ++k)
      y += leaky(b[k]) * weights[total - B + k];
    return pred = std::tanh(y);
  }
  void back(const Example &e, const State &state, float residual) {
    const auto &[input, count, a, b, pred] = state;
    float err = ((pred - e.target) + residual) * e.weight;
    float db[B], da[A];
    for (int k = 0; k < B; ++k) {
      grad[total - B + k] += err * leaky(b[k]);
      db[k] = err * weights[total - B + k] * (b[k] < 0 ? .01f : 1.f);
    }
    for (int i = 0; i < A; ++i) {
      float x = activate(a[i]), sum = 0;
      for (int k = 0; k < B; ++k) {
        int t = layer + i * B + k;
        grad[t] += x * db[k];
        sum += weights[t] * db[k];
      }
      da[i] = sum * (a[i] < 0 ? .01f : 2 * a[i]);
    }
    for (int j = 0; j < count; ++j) {
      float *dst = grad + A * input[j];
      for (int i = 0; i < A; ++i)
        dst[i] += da[i];
    }
  }
#endif
  void applyQuant() {
    if (!quant) {
      std::memcpy(weights, params, sizeof weights);
      return;
    }
    for (int j = 0; j < layer; ++j)
      weights[j] = std::nearbyint(params[j] / quant) * quant;
    for (int j = layer; j < total; ++j)
      weights[j] = std::nearbyint(params[j] * 512.f) * (1.f / 512.f);
  }
  void update(float lr, int count) {
    ++steps;
    float bias = std::sqrt(1.f - std::pow(.995f, steps)) / (1.f - std::pow(.9f, steps));
    for (int group = 0; group < 2; ++group) {
      float rate = lr * (group ? 4.f : 1.f);
      float decay = 1.f - rate * (group ? .02f : decay0);
      int start = group ? layer : 0, finish = group ? total : layer;
      for (int j = start; j < finish; ++j) {
        float g = grad[j] / float(count);
        grad[j] = 0;
        float m = mean[j] = .9f * mean[j] + .1f * g;
        float v = var[j] = .995f * var[j] + .005f * g * g;
        params[j] = decay * params[j] - rate * bias * m / (std::sqrt(v) + 1e-7f);
      }
    }
    applyQuant();
  }
  void save(std::string path) {
    std::ofstream out(path + ".tmp", std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write((char *)weights, sizeof weights);
    out.close();
    std::filesystem::rename(path + ".tmp", path);
  }
};
} // namespace
int main(int argc, char **argv) try {
  if (argc < 10) {
    std::cerr
        << "usage: train init|- dest epochs lr quant seed single|groups:gap[:rank] validation "
           "training...\n";
    return 1;
  }
  maps();
  static Training tr;
  std::mt19937 gen(std::stoul(argv[6]));
  std::string source = argv[1], dest = argv[2];
  int epochs = std::stoi(argv[3]);
  float rate = std::stof(argv[4]);
  tr.quant = std::stof(argv[5]);
  std::string mode = argv[7];
  bool groups = mode.starts_with("groups:");
  if (!groups && mode != "single")
    throw std::invalid_argument("expected single or groups:factor");
  for (int i = 9; i < argc; ++i) {
    if (std::filesystem::equivalent(argv[8], argv[i]))
      throw std::invalid_argument("validation file in training set");
  }
  auto separator = groups ? mode.find(':', 7) : std::string::npos;
  const bool average = separator != std::string::npos;
  float mu = groups ? std::stof(mode.substr(7, separator - 7)) : 0.f;
  float rank = average ? std::stof(mode.substr(separator + 1)) : 0.f;
  if (average && tr.quant != 0.f)
    throw std::invalid_argument("average floating weights before quantization");
  if (epochs < 0 || !(rate > 0 && tr.quant >= 0 && mu >= 0 && rank >= 0))
    throw std::invalid_argument("invalid training parameter");
  tr.decay0 = groups ? .12f : .30f;
  if (source == "-") {
    std::normal_distribution<float> normal;
    for (int j = 0; j < total; ++j)
      tr.params[j] = normal(gen) * (j < layer ? (groups ? .023f : .012f) : .20f);
  } else {
    std::ifstream in(source, std::ios::binary);
    if (!in.read((char *)tr.params, sizeof tr.params) || in.peek() != -1)
      throw std::runtime_error("initial model size");
    for (const float &x : tr.params)
      if (!finite_score(x))
        throw std::runtime_error("invalid initial model");
  }
  tr.applyQuant();
  static float ema[total];
  std::copy_n(tr.params, total, ema);
  auto step = [&](float lr, int size) {
    tr.update(lr, size);
    if (average && tr.steps % 64 == 0)
      for (int i = 0; i < total; ++i)
        ema[i] += .02f * (tr.params[i] - ema[i]);
  };
  std::vector<Example> train, test;
  size_t count = 0;
  for (int j = 8; j < argc; ++j)
    count += std::filesystem::file_size(argv[j]) / sizeof(Sample);
  train.reserve(count);
  // Keep an entire independent self-play stream for validation.
  for (int j = 8; j < argc; ++j) {
    auto &dst = (j == 8 ? test : train);
    std::ifstream file(argv[j], std::ios::binary);
    Sample s;
    int left = 0, ordinal = 0;
    while (file.read((char *)&s, sizeof s)) {
      if (!finite_score(s.value) || !finite_score(s.target) || !finite_score(s.weight) ||
          s.weight < 0.f)
        throw std::runtime_error("invalid score or weight");
      if (groups) {
        if (!left) {
          if (s.result < 1 || s.result > 4)
            throw std::runtime_error("invalid group count");
          left = s.result;
          ordinal = 0;
        } else if (s.result != -ordinal)
          throw std::runtime_error("invalid group order");
        ++ordinal;
        --left;
      } else if (std::abs(s.result) > 1)
        throw std::runtime_error("grouped data supplied to single mode");
      unpack(s, dst.emplace_back(), groups);
    }
    if (left)
      throw std::runtime_error("truncated group");
    if (!file.eof() || file.gcount() != 0)
      throw std::runtime_error("short file");
  }
  if (train.empty() || test.empty())
    throw std::runtime_error("need train and validation files");
  std::cout << train.size() << " train " << test.size() << " validation, model " << A << 'x' << B
            << ", quant " << tr.quant << std::endl;

  std::vector<int> order;
  for (int j = 0; j < int(train.size());) {
    if (train[j].groupSize <= 0 || train[j].groupSize > 4)
      throw std::runtime_error("invalid group");
    order.push_back(j);
    j += train[j].groupSize;
  }
  auto start = Clock::now();
  double best = 1e10;
  for (int epoch = 0; epoch <= epochs; ++epoch) {
    float lr = rate * (.13f + .87f * (.5f + .5f * std::cos(3.14159265f * std::max(0, epoch - 1) /
                                                           std::max(1, epochs - 1))));
    if (epoch) {
      std::shuffle(order.begin(), order.end(), gen);
      int batch = 0;
      for (int j : order) {
        const int m = train[j].groupSize;
        bool mirror = gen() & 1;
        Training::State states[4];
        for (int k = 0; k < m; ++k)
          tr.predict(train[j + k], states[k], mirror);
        float residual[4]{};
        if ((mu > 0 || rank > 0) && m >= 3) {
          // The children have a common offset, so train their relative
          // scores as well as predictions of the standalone position.
          float mean = 0;
          for (int k = 1; k < m; ++k) {
            const auto &e = train[j + k];
            residual[k] = states[k].pred - e.target;
            mean += residual[k];
          }
          mean /= m - 1;
          for (int k = 1; k < m; ++k)
            residual[k] = mu * (residual[k] - mean);
          // Smooth the signed gap. Disagreements in the relative order of
          // similarly valued options can matter more than a common offset.
          if (rank > 0)
            for (int k = 1; k < m; ++k)
              for (int l = 1; l < k; ++l) {
                float d = states[k].pred - states[l].pred,
                      t = train[j + k].target - train[j + l].target;
                float r = rank * (std::tanh(5 * d) - std::tanh(5 * t)) / (m - 1);
                residual[k] += r;
                residual[l] -= r;
              }
        }
        for (int k = 0; k < m; ++k)
          tr.back(train[j + k], states[k], residual[k]);
        batch += m;
        if (batch >= 512) {
          step(lr, batch);
          batch = 0;
        }
      }
      if (batch)
        step(lr, batch);
    }
    for (int variant = 0; variant <= int(average && epoch > 0); ++variant) {
      if (variant)
        std::copy_n(ema, total, tr.weights);
      double sq = 0, mass = 0, pairs = 0, ties = 0, flips = 0, rel = 0;
      for (int j = 0; j < int(test.size());) {
        int m = test[j].groupSize;
        if (m < 1 || m > 4)
          throw std::runtime_error("bad holdout");
        float p[4], y[4];
        for (int k = 0; k < m; ++k) {
          const auto &e = test[j + k];
          Training::State state;
          p[k] = tr.predict(e, state);
          y[k] = e.target;
          sq += (p[k] - y[k]) * (p[k] - y[k]);
          ++mass;
          for (int l = 1; l < k; ++l) {
            float d = p[k] - p[l], t = y[k] - y[l];
            rel += (d - t) * (d - t);
            ++pairs;
            if (std::abs(t) > .02f) {
              ++ties;
              if (d * t < 0)
                ++flips;
            }
          }
        }
        j += m;
      }
      if (!pairs)
        pairs = 1;
      if (!ties)
        ties = 1;
      std::cout << std::fixed << std::setprecision(6) << epoch << (variant ? " ema" : " raw")
                << " lr " << lr << " mse " << sq / mass;
      if (groups)
        std::cout << " relative " << rel / pairs << " reversed " << flips / ties;
      std::cout << " secs " << std::chrono::duration<double>(Clock::now() - start).count()
                << std::endl;
      double metric = sq / mass + rel / pairs + (rank > 0 ? .4 * flips / ties : 0.);
      if (metric < best) {
        tr.save(dest);
        best = metric;
      }
      if (epoch == epochs)
        tr.save(dest + (variant ? ".ema" : ".last"));
      if (variant)
        tr.applyQuant();
    }
  }
} catch (const std::exception &error) {
  std::cerr << "train: " << error.what() << '\n';
  return 2;
}
