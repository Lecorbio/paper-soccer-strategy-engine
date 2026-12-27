// Choose an opening once per pair. Swap sides and replay the opening
// unchanged. Positive budgets count leaves. Negative budgets specify ms.
// Run the separate native referee for actual protocol and deadline checks.
#define RELAY_NO_MAIN
#define relay other
#include SECOND
#undef relay
#include FIRST
using namespace relay;
int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "usage: match budgetA budgetB pairs first_seed\n";
    return 1;
  }
  int budget[2] = {std::stoi(argv[1]), std::stoi(argv[2])};
  if (!budget[0] || !budget[1] || std::stoi(argv[3]) <= 0)
    throw std::invalid_argument("non-zero budgets and positive pairs required");
  init(network, player.par);
  other::init(other::network, other::player.par);
  player.par.work = std::max(0, budget[0]);
  other::player.par.work = std::max(0, budget[1]);
  int start = std::stoi(argv[4]);
  double seconds[2]{};
  long long leaves[2]{}, turns[2]{};
  for (int g = start; g < start + std::stoi(argv[3]); ++g) {
    Rng rng{(U64(g) + 1) * 54112373};
    Board a;
    int n = 2 + rng.below(8);
    std::string log;
    for (int t = 0; t < n; ++t) {
      Board before = a;
      std::string move;
      bool extra;
      do {
        int mask = a.open[a.p];
        int d = graph.index[mask][rng.below(graph.degree[mask])];
        extra = a.bounce(a.p + jump[d]);
        move += char('0' + d);
        a.push(d);
      } while (extra && goal(a.p) < 0 && a.open[a.p]);
      char line[N];
      if (goal(a.p) >= 0 || !a.open[a.p] || a.shot(1 - (t & 1), line)) {
        a = before;
        n = t;
        break;
      }
      log += move + "/";
    }
    for (int c = 0; c < 2; ++c) {
      Board X = a;
      other::Board Y;
      for (char d : log)
        if (d != '/')
          Y.push(d - '0');
      std::string record = log;
      for (int t = n; t <= 66; ++t) {
        int s = t & 1, k = s ^ c;
        auto begin = Clock::now();
        std::string move = k ? other::player.play(Y, s, -budget[1]) : player.play(X, s, -budget[0]);
        seconds[k] += std::chrono::duration<double>(Clock::now() - begin).count();
        ++turns[k];
        leaves[k] += k ? other::player.leaves : player.leaves;
        if (!X.play(move) || !Y.play(move) || X.p != Y.p) {
          std::cerr << "invalid " << record << move << "\n";
          return 3;
        }
        record += move;
        if (goal(X.p) >= 0 || !X.open[X.p]) {
          int winner = goal(X.p) >= 0 ? goal(X.p) : 1 - s;
          std::cout << g << ' ' << c << ' ' << (winner == c) << ' ' << t + 1 << ' ' << record
                    << std::endl;
          break;
        }
        record += "/";
      }
    }
  }
  for (int k = 0; k < 2; ++k)
    std::cerr << turns[k] << " turns, " << seconds[k] * 1000 / turns[k] << "ms/decision, "
              << leaves[k] / seconds[k] << " leaves/s\n";
}
