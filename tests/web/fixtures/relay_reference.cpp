// Native oracle for the test-only Wasm module. Read the same position set
// as bots/relay/tests/parity.cpp, independently of the web bridge.
#define RELAY_NO_MAIN
#include "../../../bots/relay/submission.cpp"

#include <iomanip>

int main() {
  using namespace relay;
  init(network, player.par);
  std::uint64_t fingerprint = 14695981039346656037ULL;
  const auto append = [&](const auto &field) {
    const auto *bytes = reinterpret_cast<const unsigned char *>(&field);
    for (std::size_t i = 0; i < sizeof field; ++i)
      fingerprint = (fingerprint ^ bytes[i]) * 1099511628211ULL;
  };
  append(network.scale);
  append(network.w);
  append(network.u);
  append(network.z);
  append(network.fold);
  std::cout << fingerprint << '\n' << std::setprecision(10);

  for (std::string trail; std::getline(std::cin, trail);) {
    Board b;
    int turns = 0;
    bool rebound = false;
    for (char c : trail) {
      int d = c - '0';
      if (unsigned(d) >= 8 || !(b.open[b.p] & (1 << d)))
        return 1;
      rebound = b.bounce(b.p + jump[d]);
      b.push(d);
      turns += !rebound;
    }
    if (rebound || !b.open[b.p] || goal(b.p) >= 0 || !opening(b).empty())
      return 2;
    for (int work : {1, 8192}) {
      player.held = 0;
      player.par.work = work;
      const auto answer = decide(b, turns % 2, turns < 2);
      const auto &root = player.tree.front();
      std::cout << trail << ' ' << turns % 2 << ' ' << work << ' ' << answer << ' '
                << player.leaves << ' ' << player.expansions << ' ' << root.closed << ' '
                << root.value << '\n';
    }
  }
}
