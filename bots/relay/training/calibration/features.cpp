// Reconstruct labelled game states. Labels are ignored: calibration compares
// the checkpoint against itself before and after quantization.
#include "../training.hpp"
#include <fstream>
#include <stdexcept>
using namespace relay;

using data::Sample;

int main(int argc, char **argv) {
  if (argc < 5)
    return 1;
  U64 counts[FEATURES]{};
  std::ofstream out(argv[1], std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  int stride = std::stoi(argv[2]);
  bool census = std::string(argv[3]) != "-";
  if (stride < 1)
    return 2;
  for (int j = 4; j < argc; ++j) {
    std::ifstream in(argv[j], std::ios::binary);
    int k = 0;
    Sample sample;
    while (in.read((char *)&sample, sizeof sample)) {
      bool keep = (k++ % stride == 0);
      if (!keep && !census)
        continue;
      Board b = data::decode(sample);
      auto ds = b.distances();
      for (int t = sample.side; t < (census ? 4 : 2); t += 2) {
        uint16_t ids[422];
        int n = 1;
        for (int i = 0; i < b.used; ++i)
          ids[n++] = graph.transform[t][b.edges[i]];
        for (int d = 0; d < 8; ++d)
          for (Bits m = ds[d]; m; m &= m - 1) {
            int p = first(m);
            ids[n++] = feature(p, d, degree(b, p), t);
          }
        if (n != 106 + b.used)
          throw std::runtime_error("malformed feature vector");
        for (int i = 1; i < n; ++i)
          ++counts[ids[i]];
        if (keep && t < 2) {
          ids[0] = n - 1;
          out.write((char *)ids, n * 2);
        }
      }
    }
    if (!in.eof() || in.gcount() != 0)
      throw std::runtime_error("truncated stream");
  }
  if (census) {
    std::ofstream freq(argv[3], std::ios::binary);
    freq.exceptions(std::ios::badbit | std::ios::failbit);
    freq.write((char *)counts, sizeof counts);
  }
}
