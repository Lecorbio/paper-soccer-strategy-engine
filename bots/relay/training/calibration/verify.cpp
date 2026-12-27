#define RELAY_NO_MAIN
#include COMPILED
#include <fstream>
#include <stdexcept>

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  using namespace relay;
  init(network, player.par);
  std::ifstream in(argv[1], std::ios::binary);
  auto check = [&](float x) {
    float original = 0;
    if (!in.read((char *)&original, 4) || !(std::abs(original - x) < 1.e-6f))
      throw std::runtime_error("wrong weight");
  };
  constexpr int H = sizeof(network.u) / sizeof(network.u[0]);
  for (auto &row : network.w)
    for (int j = 0; j < H; ++j)
      check(row.v[j] * network.scale);
  for (auto &row : network.u)
    for (float x : row)
      check(x);
  for (float x : network.z)
    check(x);
  if (in.peek() != -1)
    throw std::runtime_error("trailing bytes");
  Rng rng{3329813};
  int count = 0;
  for (int g = 0; g < 300; ++g) {
    Board b;
    while (goal(b.p) < 0 && b.open[b.p]) {
      auto ds = b.distances();
      for (int t = 0; t < 2; ++t) {
        Model::Row r{}, m{};
        network.addEdges(r, b, t);
        network.addEdges(m, b, t + 2);
        float v = network.value(r, b, t, ds), w = network.value(m, b, t + 2, ds);
        if (!(std::abs(v - w) < .00001f))
          throw std::runtime_error("mirror mismatch");
        ++count;
      }
      int mask = b.open[b.p];
      b.push(graph.index[mask][rng.below(graph.degree[mask])]);
    }
  }
  std::cout << count << " symmetric position checks\n";
}
