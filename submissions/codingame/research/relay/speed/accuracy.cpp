// Evaluate the exact deployed network on native grouped-label records.
#define RELAY_NO_MAIN
#include COMPILED
#include <fstream>
#include <iomanip>
#include <stdexcept>
using namespace relay;

#include "../training.hpp"
using data::Sample;

float predict(const Sample &s) {
  Board b = data::decode(s);
  Model::Row sum{};
  network.addEdges(sum, b, s.side);
  return network.value(sum, b, s.side, b.distances());
}

int main(int argc, char **argv) try {
  if (argc != 2)
    return 1;
  init(network, player.par);

  std::ifstream in(argv[1], std::ios::binary);
  Sample s;
  double squared = 0, pairs = 0, ties = 0, flips = 0, relative = 0, rows = 0;
  while (in.read((char *)&s, sizeof s)) {
    int n = s.result;
    if (n < 1 || n > 4)
      throw std::runtime_error("invalid group");
    float p[4], y[4];
    for (int i = 0; i < n; ++i) {
      if (i && !in.read((char *)&s, sizeof s))
        throw std::runtime_error("incomplete group");
      if (i && s.result != -i)
        throw std::runtime_error("invalid group order");
      if (!data::finite_score(s.target))
        throw std::runtime_error("non-finite target");
      p[i] = predict(s);
      y[i] = s.target;
      squared += (p[i] - y[i]) * (p[i] - y[i]);
      ++rows;
      for (int j = 1; j < i; ++j) {
        float actual = p[i] - p[j], target = y[i] - y[j];
        ++pairs;
        relative += (actual - target) * (actual - target);
        if (std::abs(target) > .02f) {
          ++ties;
          flips += actual * target < 0;
        }
      }
    }
  }
  if (!in.eof() || in.gcount() || !rows || !pairs || !ties)
    throw std::runtime_error("invalid stream");
  std::cout << std::fixed << std::setprecision(7) << rows << " mse " << squared / rows
            << " relative " << relative / pairs << " reversed " << flips / ties << "\n";
} catch (const std::exception &error) {
  std::cerr << "accuracy: " << error.what() << '\n';
  return 2;
}
