#include "search.hpp"
#include "weights.hpp"
namespace relay {
static Model network;
static Search<Model> player(network);
// Only look up trails that start at the kickoff point. A full history
// identifies every handover even when a turn has mandatory rebounds.
std::string opening(const Board &b) {
  if (b.used > 26)
    return {};
  int p = 58;
  std::string key = ",";
  for (int j = 0; j < b.used; ++j) {
    int mask = graph.open[p];
    for (; mask; mask &= mask - 1) {
      int d = __builtin_ctz(mask);
      if (graph.id[p][d] == b.edges[j]) {
        key += char('0' + d);
        p += jump[d];
        break;
      }
    }
    if (!mask)
      return {};
  }
  constexpr std::string_view lines = ",=6"
                                     ",002=7"
                                     ",003=56"
                                     ",005=32"
                                     ",006=1"
                                     ",2=3"
                                     ",233=5"
                                     ",23353=1717"
                                     ",23353171770766=5"
                                     ",3=6"
                                     ",363=4"
                                     ",364=11"
                                     ",3641135363=01717"
                                     ",365=4"
                                     ",36542=77"
                                     ",4=1"
                                     ",413=1"
                                     ",413135=5"
                                     ",41313552=2770"
                                     ",413135522770225=7665"
                                     ",41313552277022576650367223=65"
                                     ",416572360745=2"
                                     ",5=2"
                                     ",523=4"
                                     ",52346=11"
                                     ",524=77"
                                     ",5247753525=07171"
                                     ",525=4"
                                     ",6=5"
                                     ",60=5"
                                     ",61=47"
                                     ",614721=0"
                                     ",614722=3"
                                     ",61477=1"
                                     ",63=4"
                                     ",6342503=66"
                                     ",6343=6"
                                     ",6344=1"
                                     ",6345=2"
                                     ",64=3"
                                     ",6432=5"
                                     ",6433=6"
                                     ",6436=3"
                                     ",65=4"
                                     ",6541=3"
                                     ",6543=2"
                                     ",654320=2"
                                     ",6544=5"
                                     ",655=3"
                                     ",65535=7171"
                                     ",66=5"
                                     ",6653=2"
                                     ",66571=1"
                                     ",66572=5253"
                                     ",67=4"
                                     ",67421=47"
                                     ",67421472103=63"
                                     ",67423=4"
                                     ",6742341=72"
                                     ",67423436164665472727117=21"
                                     ",67424=3"
                                     ",6743=3"
                                     ",6747=21"
                                     ",6747211=6"
                                     ",674721163=605"
                                     ",674721163605572=461223"
                                     ",6747211636057=53123"
                                     ",674721163605753123566=12"
                                     ",6747211642=75"
                                     ",674721164613036145=7242"
                                     ",";
  auto i = lines.find(key + "=");
  if (i == lines.npos)
    return {};
  i += key.size() + 1;
  return std::string(lines.substr(i, lines.find(',', i) - i));
}
std::string decide(const Board &b, int side, bool firstTurn) {
  auto m = opening(b);
  if (!m.empty())
    return m;
  auto result = player.play(b, side, firstTurn ? 775 : 160);
#ifdef RELAY_STATS
  std::cerr << "n " << player.leaves << " exp " << player.expansions << " score "
            << player.tree[0].value << " width " << player.tree[0].count << " search "
            << player.tree.size() << '\n';
#endif
  return result;
}
} // namespace relay
#ifndef RELAY_NO_MAIN
int main() {
  using namespace relay;
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  int side, len;
  if (!(std::cin >> side) || unsigned(side) > 1)
    return 0;
  init(network, player.par);
  Board b;
  bool firstTurn = true;
  std::string move;
  while (std::cin >> len >> move) {
    if (move == "-") {
      if (side || !firstTurn)
        return 1;
    } else if (len != int(move.size()) || !b.play(move))
      return 1;
    auto answer = decide(b, side, firstTurn);
    if (!b.play(answer))
      return 2;
    std::cout << answer << std::endl;
    firstTurn = false;
  }
}
#endif
