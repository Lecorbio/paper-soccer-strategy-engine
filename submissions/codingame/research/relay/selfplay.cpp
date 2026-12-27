// Compile the actual single-file player so the research game generator
// can use either a standard or a reflection-tied submitted network.
#define RELAY_NO_MAIN
#ifndef RELAY_ACTOR
#define RELAY_ACTOR "../../bots/relay/submission.cpp"
#endif
#include RELAY_ACTOR
#include "training.hpp"
#include <filesystem>
using namespace relay;
using namespace data;

template <class M> void simulate(Search<M> &search, std::ofstream &file, int work) {
  auto &rng = search.rng;
  std::vector<Sample> samples;
  std::vector<Sample> siblings;
  Board b;
  int side = 0;
  int forced = rng.below(9);
  float temp = 0.07f + 0.12f * rng.uniform();
  search.par.exploration = 0.14f + 0.24f * rng.uniform();
  search.par.unvisited = 0.15f + 0.22f * rng.uniform();
  search.par.visitWeight = .08f;
  int winner = -1;
  std::vector<bool> changed;
  for (int t = 0; t < 90; ++t) {
    search.par.work = t < forced ? 150 : work;
    search.play(b, side, 0);
    const auto &root = search.tree[0];
    if (std::abs(root.value) > proof) {
      winner = root.value > 0 ? side : side ^ 1;
      // Direct goals and positions with no landing are detected by the
      // engine itself. Give the network more difficult proven examples.
      if (search.expansions > 1) {
        samples.emplace_back(b, side, root.value, t);
        changed.push_back(false);
      }
      break;
    }
    int selected = search.choose(), choice = selected;
    if (!choice)
      throw std::runtime_error("empty expansion");
    if (t < forced || rng.uniform() < (t < 22 ? 0.24f : 0.12f)) {
      float sum = 0;
      // Reservoir draw from a tempered distribution over legal exits.
      for (int j = root.first; j < root.first + root.count; ++j) {
        auto &n = search.tree[j];
        if (n.closed)
          continue;
        float w = t < forced
                      ? 1.f
                      : std::exp((-n.value - root.value) / temp) * std::pow(n.visits + 1.f, 0.60f);
        sum += w;
        if (rng.uniform() * sum < w)
          choice = j;
      }
    }
    if (t >= forced) {
      samples.emplace_back(b, side, root.value, t);
      changed.push_back(choice != selected);
      int other = -1;
      float maxdraw = -1;
      for (int j = root.first; j < root.first + root.count; ++j) {
        const auto &n = search.tree[j];
        if (j == choice || n.visits < 2 || n.truncated)
          continue;
        float draw = (1.f + std::log(float(n.visits))) * rng.uniform();
        if (draw > maxdraw)
          other = j, maxdraw = draw;
      }
      if (other > 0) {
        Board child = b;
        if (!child.play(search.action(other)))
          throw std::runtime_error("invalid sibling");
        const auto &n = search.tree[other];
        siblings.emplace_back(child, side ^ 1, n.value, t + 1);
        auto &o = siblings.back();
        o.weight = n.closed ? 0.85f : std::min(0.6f, 0.1f * std::sqrt(float(n.visits)));
        o.target = std::clamp(n.value, -1.f, 1.f);
        o.result = 0;
      }
    }
    if (!b.play(search.action(choice)))
      throw std::runtime_error("invalid turn");
    if (goal(b.p) >= 0 || !b.open[b.p]) {
      winner = goal(b.p) >= 0 ? goal(b.p) : 1 - side;
      break;
    }
    side ^= 1;
  }
  if (winner < 0)
    throw std::runtime_error("too many passes");
  float trace = winner ? -1.f : 1.f;
  float reliability = 1.0f;
  for (int i = int(samples.size()) - 1; i >= 0; --i) {
    auto &sample = samples[i];
    float sign = sample.side ? -1.f : 1.f;
    float value = std::clamp(sample.value, -1.f, 1.f);
    if (changed[i]) {
      reliability = 0.3f;
      trace = 0.85f * sign * value + 0.15f * trace;
    } else {
      trace = 0.32f * sign * value + 0.68f * trace;
      reliability += 0.12f * (1.f - reliability);
    }
    float blend = std::min(.42f, 0.12f + .0075f * sample.ply) * reliability;
    sample.result = sample.side == winner ? 1 : -1;
    sample.target = (1.f - blend) * sign * trace + blend * sample.result;
  }
  file.write((char *)samples.data(), samples.size() * sizeof(Sample));
  file.write((char *)siblings.data(), siblings.size() * sizeof(Sample));
}

void collect_group(std::ofstream &out, int work) {
  auto *search = &player;
  auto &rng = search->rng;
  auto &par = search->par;
  par.exploration = .14f + .26f * rng.uniform();
  par.unvisited = .16f + .33f * rng.uniform();
  par.visitWeight = .08f + .23f * rng.uniform();
  par.width = 512;
  par.rootWidth = 1500;
  Board b;
  int forced = rng.below(10);
  for (int t = 0; t <= 65; ++t) {
    int side = t & 1;
    par.work = t < forced ? 125 : work;
    auto actual = search->play(b, side, 0);
    auto &nodes = search->tree;
    const auto &root = nodes[0];
    float score = root.value;
    if (t >= forced && search->expansions > 1) {
      std::vector<Sample> candidates;
      auto add = [&](const Board &board, int side, float v, int ply) {
        Sample s(board, side, v, ply);
        s.target = std::clamp(v, -1.f, 1.f);
        candidates.push_back(s);
      };
      add(b, side, score, t);
      int opt = search->choose(), best = -1, random = -1, hard = -1, count = 0;
      float high = -10.f, error = 0.f;
      for (int j = root.first; j < root.first + root.count; ++j) {
        const auto &c = nodes[j];
        if (j == opt || (!c.visits && c.closed))
          continue;
        if (c.visits && -c.value > high)
          best = j, high = -c.value;
        if (!rng.below(++count))
          random = j;
        if (c.visits && c.count) {
          float e =
              (.08f + std::min(1.0f, std::abs(c.value))) * std::log(1 + c.visits) * rng.uniform();
          if (e > error)
            error = e, hard = j;
        }
      }
      int picks[] = {opt, best, hard, random};
      for (int i = 0; i < 4 && candidates.size() < 4; i++) {
        int j = picks[i];
        if (j <= 0 || std::find(picks, picks + i, j) != picks + i)
          continue;
        const auto &c = nodes[j];
        if (!c.visits && c.closed)
          continue;
        Board child = b;
        if (!child.play(search->action(j)))
          throw std::runtime_error("illegal move");
        if (goal(child.p) >= 0 || !child.open[child.p])
          continue;
        add(child, side ^ 1, c.value, t + 1);
      }
      for (int j = 0; j < int(candidates.size()); ++j) {
        auto &row = candidates[j];
        row.result = j ? (-j) : int(candidates.size());
        out.write((char *)&row, sizeof row);
      }
    }
    if (std::abs(score) > proof)
      break;
    if (t < forced || rng.uniform() < (t < 26 ? .27f : .065f)) {
      float total = 0;
      for (int j = root.first; j < root.first + root.count; ++j) {
        const auto &c = nodes[j];
        if (c.closed)
          continue;
        float w = t < forced ? 1.f : std::exp(-4.2f * c.value) * std::sqrt(1 + c.visits);
        total += w;
        if (rng.uniform() * total < w)
          actual = search->action(j);
      }
    }
    if (!b.play(actual))
      throw std::runtime_error("selected an illegal turn");
    if (goal(b.p) >= 0 || !b.open[b.p])
      break;
  }
}
int main(int argc, char **argv) {
  if (argc != 6) {
    std::cerr << "usage: selfplay single|groups output games work seed\n";
    return 1;
  }
  std::string mode = argv[1];
  int games = std::stoi(argv[3]), work = std::stoi(argv[4]);
  player.rng.state = std::stoull(argv[5]);
  if (games <= 0 || work <= 0 || !player.rng.state || (mode != "single" && mode != "groups"))
    throw std::invalid_argument("invalid self-play mode or budget");
  if (std::filesystem::exists(argv[2]))
    throw std::runtime_error("output already exists");
  std::ofstream out(argv[2], std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  init(network, player.par);
  for (int i = 1; i <= games; ++i) {
    if (mode == "single")
      simulate(player, out, work);
    else
      collect_group(out, work);
    if (i % 200 == 0 || i == games) {
      out.flush();
      std::cerr << i << " games, " << out.tellp() / sizeof(Sample) << " positions\n";
    }
  }
}
