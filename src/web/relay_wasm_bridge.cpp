// One worker owns one long-lived contest player. Keep the submitted network,
// opening table, clocks and complete-turn search in their original unit.
#define RELAY_NO_MAIN
#include "../../bots/relay/submission.cpp"

#include <emscripten/emscripten.h>
#include <emscripten/heap.h>

namespace {
bool initialized = false;
std::string response;

// Chronological edges are essential for the opening table. Validate each step
// before push(), including in release builds where its assertion is disabled.
bool restore(relay::Board &board, std::string_view history, int side, int first_turn) {
  if (history.size() > relay::EDGES || unsigned(side) > 1 || unsigned(first_turn) > 1)
    return false;
  bool rebound = false;
  int turns = 0;
  for (char c : history) {
    const int d = c - '0';
    if (unsigned(d) >= 8 || !(board.open[board.p] & (1 << d)))
      return false;
    const int next = board.p + relay::jump[d];
    if (relay::goal(next) >= 0)
      return false;
    rebound = board.bounce(next);
    board.push(d);
    if (!board.open[board.p])
      return false;
    turns += !rebound;
  }
  return !rebound && side == (turns & 1) && first_turn == (turns < 2);
}

const char *decide(const char *history, int side, int first_turn) {
  if (!initialized)
    return R"({"error":"Relay has not loaded."})";
  relay::Board board;
  if (!history || !restore(board, history, side, first_turn))
    return R"({"error":"Relay needs a legal history ending at its turn."})";

  // A prepared response leaves the search counters untouched. Report zero
  // work for it, even when the previous decision performed a search.
  const bool book = !relay::opening(board).empty();
  const auto answer = relay::decide(board, side, first_turn != 0);
  if (!board.play(answer))
    return R"({"error":"Relay returned an invalid turn."})";
  const auto &search = relay::player;
  response = "{\"directions\":\"" + answer + "\",\"book\":" + (book ? "true" : "false") +
             ",\"budgetMs\":" + std::to_string(book ? 0 : (first_turn ? 775 : 160)) +
             ",\"leaves\":" + std::to_string(book ? 0 : search.leaves) +
             ",\"expansions\":" + std::to_string(book ? 0 : search.expansions);
#ifdef PAPERSOCCER_RELAY_PARITY
  if (!book) {
    const auto &root = search.tree.front();
    response += std::string(",\"closed\":") + (root.closed ? "true" : "false") +
                ",\"visits\":" + std::to_string(root.visits) +
                ",\"value\":" + std::to_string(root.value);
  }
#endif
  response += '}';
  return response.c_str();
}
} // namespace

extern "C" {
EMSCRIPTEN_KEEPALIVE void ps_relay_init() {
  if (!initialized) {
    relay::init(relay::network, relay::player.par);
    initialized = true;
  }
}

EMSCRIPTEN_KEEPALIVE int ps_relay_memory_bytes() {
  return static_cast<int>(emscripten_get_heap_size());
}

EMSCRIPTEN_KEEPALIVE const char *ps_relay_decide(const char *history, int side, int first_turn) {
  return decide(history, side, first_turn);
}

#ifdef PAPERSOCCER_RELAY_PARITY
// Only the separate test module has a fixed-work entry point. Production
// always calls the competition decide() with its own clock settings.
EMSCRIPTEN_KEEPALIVE const char *ps_relay_test_decide(const char *history, int side, int first_turn,
                                                      int work, int resume) {
  if (!resume)
    relay::player.held = 0;
  relay::player.par.work = work;
  const auto result = decide(history, side, first_turn);
  relay::player.par.work = 0;
  return result;
}

// Include just the five decoded arrays/scalars, excluding any struct padding.
EMSCRIPTEN_KEEPALIVE const char *ps_relay_test_weights() {
  const auto &model = relay::network;
  std::uint64_t hash = 14695981039346656037ULL;
  auto append = [&](const auto &part) {
    const auto *bytes = reinterpret_cast<const unsigned char *>(&part);
    for (std::size_t i = 0; i < sizeof part; ++i)
      hash = (hash ^ bytes[i]) * 1099511628211ULL;
  };
  append(model.scale);
  append(model.w);
  append(model.u);
  append(model.z);
  append(model.fold);
  response = std::to_string(hash);
  return response.c_str();
}
#endif
}
