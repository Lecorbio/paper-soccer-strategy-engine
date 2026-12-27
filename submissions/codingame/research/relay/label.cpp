// Add offline reference scores to boards created by the local players.
#include "teacher.hpp"
#include "training.hpp"
#include <filesystem>
using namespace relay;
static Sparring reference;
int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: label reference.dat input.dat output.dat teacher_weight\n";
    return 1;
  }
  const float mix = std::stof(argv[4]);
  if (!(mix >= 0.f && mix <= 1.f))
    throw std::invalid_argument("teacher weight must lie in [0,1]");
  if (std::filesystem::exists(argv[3]))
    throw std::runtime_error("output already exists");
  reference.load(argv[1]);
  std::ifstream in(argv[2], std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open samples");
  std::ofstream out(argv[3], std::ios::binary);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  data::Sample sample;
  size_t n = 0;
  while (in.read(reinterpret_cast<char *>(&sample), sizeof sample)) {
    Board b = data::decode(sample);
    float v = .5f * (reference.value(b, sample.side) + reference.value(b, sample.side ^ 2));
    if (!std::isfinite(v))
      throw std::runtime_error("non-finite reference");
    sample.target = sample.target * (1 - mix) + v * mix;
    sample.value = v;
    sample.weight = 1.f;
    out.write(reinterpret_cast<const char *>(&sample), sizeof sample);
    ++n;
  }
  if (!in.eof() || in.gcount() || !n)
    throw std::runtime_error("short or empty sample file");
  std::cout << n << " labelled positions\n";
}
