// Compile both implementations with the same floating-point settings.
// The only model input to the readable engine is the extracted weights.hpp.
#define RELAY_NO_MAIN
#define relay frozen
#include "../submission.cpp"
#undef relay
#include "main.cpp"

#include <stdexcept>

namespace {
void check_network() {
  const auto& a = frozen::network;
  const auto& b = relay::network;
  auto same = [](const auto& x, const auto& y) {
    static_assert(sizeof x == sizeof y);
    return std::memcmp(&x, &y, sizeof x) == 0;
  };
  if (a.scale != b.scale || !same(a.w, b.w) || !same(a.u, b.u) ||
      !same(a.z, b.z) || !same(a.fold, b.fold))
    throw std::runtime_error("Decoded Relay weights differ");
}

void check(std::string_view trail, std::string_view expected, int work) {
  auto fail = [&](const std::string& reason) {
    throw std::runtime_error(reason + " after [" + std::string(trail) +
                             "] at work " + std::to_string(work));
  };
  frozen::Board a;
  relay::Board b;
  int turns = 0;
  bool rebound = false;
  for (char c : trail) {
    int d = c - '0';
    if (unsigned(d) >= 8 || !(a.open[a.p] & b.open[b.p] & (1 << d)))
      fail("Invalid edge");
    int q = a.p + frozen::jump[d];
    rebound = a.bounce(q);
    if (frozen::goal(q) >= 0 || q != b.p + relay::jump[d] || rebound != b.bounce(q))
      fail("Invalid destination or rebound");
    a.push(d);
    b.push(d);
    turns += !rebound;
  }
  if (rebound || !a.open[a.p] || !b.open[b.p])
    fail("Fixture must end at a live handover");
  if (frozen::opening(a) != expected || relay::opening(b) != expected)
    fail("Wrong opening lookup");

  // Run each case from a fresh root. Nonzero work disables the deadline
  // and lets the last expansion finish, so counts can exceed the target.
  auto& original = frozen::player;
  auto& readable = relay::player;
  original.held = readable.held = 0;
  original.par.work = readable.par.work = work;
  auto x = frozen::decide(a, turns % 2, turns < 2);
  auto y = relay::decide(b, turns % 2, turns < 2);
  if (x != y || (!expected.empty() && x != expected))
    fail("Moves differ (" + x + " vs " + y + ")");
  if (!a.play(x) || !b.play(y) || a.p != b.p || a.key != b.key)
    fail("Invalid complete turn");
  if (!expected.empty()) {
    if (!original.tree.empty() || !readable.tree.empty())
      fail("Book hit triggered a search");
    return;
  }

  if (original.tree.empty() || readable.tree.empty())
    fail("Search did not run");
  const auto& left = original.tree.front();
  const auto& right = readable.tree.front();
  if (original.leaves != readable.leaves || original.expansions != readable.expansions ||
      left.closed != right.closed || (!left.closed && original.leaves < work))
    fail("Search work or proof status differs");
  if (left.value != right.value) {
    std::cerr << std::hexfloat << left.value << " vs " << right.value << '\n';
    fail("Root scores differ");
  }
}

// The spiral fills the root width limit. Other trails come from
// benchmarks/codingame_leaderboard/tournament.json, by game and turn count.
// The last two handovers of game 0220 exercise proofs in both directions.
constexpr std::string_view positions[] = {
    /* spiral   */ "0244660002",
    /* 0001, 13 */ "245023135706741331617542761454",
    /* 0001, 24 */ "2450231357067413316175427614547720057552071721305",
    /* 0016, 24 */ "2454275723602713411171775570524775214475332",
    /* 0038, 13 */ "2450231357574412236160",
    /* 0105, 31 */ "274331177454542431025277246052103616656302011663663030017552410677574225320",
    /* 0220, 33 */ "31413576647506711467136312161133554225427017274463056454305231",
    /* 0220, 34 */ "3141357664750671146713631216113355422542701727446305645430523141616",
    /* 0382, 24 */ "245027413235550567053050713276723414133630317250755213600061",
    /* 0421, 13 */ "070557130672331472746105646103032",
    /* 0673, 31 */ "245023135706741331617542761454772005755207172130523411745245557720",
    /* 0988, 24 */ "116710331756134546061645325274523113574663",
};
}  // namespace

int main() try {
  frozen::init(frozen::network, frozen::player.par);
  relay::init(relay::network, relay::player.par);
  check_network();

  int openings = 0;
  for (std::string line; std::getline(std::cin, line); ++openings) {
    const auto split = line.find('=');
    check(line.substr(0, split), line.substr(split + 1), 1);
  }
  if (openings != 70)
    throw std::runtime_error("Missing opening fixtures");
  int searches = 0;
  for (auto trail : positions)
    for (int work : {1, 8192}) {
      check(trail, {}, work);
      ++searches;
    }
  std::cout << "Relay weights, " << openings << " openings and " << searches
            << " fixed-work searches matched.\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
