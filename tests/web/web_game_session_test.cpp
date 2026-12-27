#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "papersoccer/game_review.hpp"
#include "papersoccer/rules.hpp"
#include "papersoccer/web_game.hpp"

namespace ps = papersoccer;

namespace {

void require(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_error(const ps::WebGameCommandResult &result,
                   ps::WebGameErrorCode expected_code,
                   const std::string &message) {
  require(!result.ok(), message + " (command unexpectedly succeeded)");
  require(result.error.has_value(), message + " (missing error details)");
  require(result.error->code == expected_code, message + " (wrong error code)");
  require(!result.move.has_value(), message + " (rejected command reported a move)");
}

void snapshot_is_a_complete_versioned_view_of_the_cpp_session() {
  const std::uint64_t seed = std::numeric_limits<std::uint64_t>::max();
  const ps::WebGameSession session(ps::Player::One, seed, ps::RulesConfig{}, 37);
  const std::string snapshot = session.snapshot_json();

  require(snapshot.find("\"schema\":\"papersoccer.web-session.v1\"") !=
              std::string::npos,
          "The snapshot should identify the web-session schema.");
  require(snapshot.find("\"sessionId\":37") != std::string::npos,
          "The snapshot should identify the originating game session.");
  require(snapshot.find("\"revision\":0") != std::string::npos,
          "The initial snapshot should carry revision zero.");
  require(snapshot.find("\"humanPlayer\":\"one\"") != std::string::npos,
          "The snapshot should identify the human side.");
  require(snapshot.find("\"ball\":{\"x\":4,\"y\":6}") != std::string::npos,
          "The live state should contain the authoritative ball position.");
  require(snapshot.find("\"legalMoves\":[{\"id\":0,\"to\":{\"x\":3,\"y\":5},"
                        "\"extraTurn\":false}") != std::string::npos,
          "Legal moves should have stable snapshot-local IDs and rebound metadata.");
  require(snapshot.find("\"schema\":\"papersoccer.replay.v2\"") !=
              std::string::npos,
          "The snapshot should embed a replay.v2 document.");
  require(snapshot.find("\"one\":{\"kind\":\"Human\"}") != std::string::npos,
          "The replay should describe the human controller.");
  require(snapshot.find("\"two\":{\"kind\":\"RandomBot\",\"seed\":"
                        "\"18446744073709551615\"}") != std::string::npos,
          "The replay should serialize the full uint64 bot seed as a decimal string.");
  require(snapshot.find("\"moves\":[]") != std::string::npos,
          "A new session should embed an empty replay history.");
  require(snapshot.find("\"status\":\"inProgress\",\"winner\":null,"
                        "\"truncated\":true") != std::string::npos,
          "An in-progress live snapshot should mark its embedded replay truncated.");
  require(snapshot.find("\"diagnostics\":{\"schema\":"
                        "\"papersoccer.bot-search-diagnostics.v1\"") !=
              std::string::npos,
          "The snapshot should expose a separately versioned diagnostics section.");
  require(snapshot.find("\"botConfiguration\":{\"kind\":\"RandomBot\","
                        "\"seed\":\"18446744073709551615\"}") !=
              std::string::npos &&
              snapshot.find("\"lastBotSearch\":null,\"botSearches\":[]") !=
                  std::string::npos,
          "RandomBot should preserve its active config without fabricating MCTS stats.");
}

void successful_human_move_advances_revision_and_replay() {
  ps::WebGameSession session(ps::Player::One, 17);

  const ps::WebGameCommandResult result = session.play_human(0, 3);

  require(result.ok(), "A current, legal human command should succeed.");
  require(result.revision == 1 && session.revision() == 1,
          "A successful command should advance and report the revision.");
  require(result.move.has_value(), "A successful command should return played-move metadata.");
  require(result.move->player == ps::Player::One &&
              result.move->from == ps::Point{4, 6} &&
              result.move->to == ps::Point{4, 5},
          "Move ID 3 should resolve through the current C++ legal-move ordering.");

  const std::string snapshot = session.snapshot_json();
  require(snapshot.find("\"revision\":1") != std::string::npos,
          "The next snapshot should expose the new revision.");
  require(snapshot.find("\"toMove\":\"two\"") != std::string::npos,
          "The authoritative state should pass the turn to Player 2.");
  require(snapshot.find("\"moves\":[{\"ply\":1,\"player\":\"one\","
                        "\"from\":{\"x\":4,\"y\":6},\"to\":{\"x\":4,\"y\":5},"
                        "\"extraTurn\":false,\"statusAfter\":\"inProgress\"}]") !=
              std::string::npos,
          "The embedded replay should be generated from the C++ match history.");
}

void player_two_snapshot_assigns_the_bot_to_player_one() {
  const ps::WebGameSession session(ps::Player::Two, 31);
  const std::string snapshot = session.snapshot_json();

  require(snapshot.find("\"humanPlayer\":\"two\"") != std::string::npos,
          "The live snapshot should preserve Player 2 as the human side.");
  require(snapshot.find("\"one\":{\"kind\":\"RandomBot\",\"seed\":\"31\"}") !=
              std::string::npos,
          "The entered bot seed should belong to Player 1 when the human is Player 2.");
  require(snapshot.find("\"two\":{\"kind\":\"Human\"}") != std::string::npos,
          "The embedded replay should preserve Player 2 as human.");
  require(session.bot_player() == ps::Player::One && session.bot_seed() == 31,
          "Typed session metadata should match the serialized controller assignment.");
}

void configured_bot_kind_is_used_and_serialized() {
  const ps::BotConfig config{
      ps::BotKind::Mcts,
      std::numeric_limits<std::uint64_t>::max(),
      8,
  };
  ps::WebGameSession session(ps::Player::Two, config, ps::RulesConfig{}, 43);
  std::unique_ptr<ps::Bot> control = ps::make_bot(config);
  const ps::Move expected = control->choose_move(session.match().state());

  require(ps::bot_kind_name(ps::BotKind::Random) == "RandomBot" &&
              ps::bot_kind_name(ps::BotKind::Mcts) == "MctsBot" &&
              ps::bot_kind_name(ps::BotKind::AlphaBeta) == "AlphaBetaBot" &&
              ps::bot_kind_name(ps::BotKind::JacekInspired) ==
                  "JacekInspiredBot" &&
              ps::bot_kind_name(ps::BotKind::Rank5Derived) ==
                  "Rank5DerivedBot",
          "Bot kinds should expose stable replay names.");
  require(session.bot_config().kind == ps::BotKind::Mcts &&
              session.bot_config().seed == config.seed &&
              session.bot_config().mcts_iterations == 8,
          "The web session should expose the complete selected bot config.");

  const std::string before = session.snapshot_json();
  require(before.find("\"one\":{\"kind\":\"MctsBot\",\"seed\":"
                      "\"18446744073709551615\",\"iterations\":8}") !=
              std::string::npos,
          "The replay should serialize MCTS kind, exact seed, and iteration budget.");
  require(before.find("\"two\":{\"kind\":\"Human\"}") != std::string::npos,
          "The selected human side should remain human in MCTS replay metadata.");

  const ps::WebGameCommandResult result = session.play_bot(0);
  require(result.ok() && result.move.has_value() && result.move->to == expected.to,
          "The live web session should move with the configured MctsBot.");

  require(session.bot_searches().size() == 1,
          "Each successful MCTS decision should append one search diagnostic.");
  const ps::WebBotSearchDiagnostic &search = session.bot_searches().front();
  require(search.ply == result.move->ply &&
              search.player == result.move->player &&
              search.from == result.move->from &&
              search.chosen_move.to == result.move->to &&
              search.requested_iterations == config.mcts_iterations &&
              search.stats.iterations <= search.requested_iterations,
          "The search diagnostic should identify the played decision and its work budget.");

  const std::string after = session.snapshot_json();
  require(after.find("\"lastBotSearch\":{\"ply\":1,\"player\":\"one\"") !=
              std::string::npos &&
              after.find("\"requestedIterations\":8") != std::string::npos &&
              after.find("\"completedIterations\":" +
                         std::to_string(search.stats.iterations)) !=
                  std::string::npos &&
              after.find("\"decisionTimeNs\":") != std::string::npos &&
              after.find("\"nodes\":") != std::string::npos &&
              after.find("\"simulatedPlies\":") != std::string::npos &&
              after.find("\"totalRootVisits\":") != std::string::npos &&
              after.find("\"reusedVisits\":") != std::string::npos &&
              after.find("\"maxDepth\":") != std::string::npos &&
              after.find("\"provenNodes\":") != std::string::npos &&
              after.find("\"provenWinner\":") != std::string::npos &&
              after.find("\"tacticalProbes\":") != std::string::npos &&
              after.find("\"tacticalNodes\":") != std::string::npos &&
              after.find("\"tacticalSolvedPositions\":") !=
                  std::string::npos &&
              after.find("\"tacticalDepthCutoffs\":") !=
                  std::string::npos &&
              after.find("\"tacticalNodeCutoffs\":") !=
                  std::string::npos &&
              after.find("\"maxTacticalDepth\":") != std::string::npos &&
              after.find("\"rebuildCount\":") != std::string::npos &&
              after.find("\"expansionSaturated\":") != std::string::npos &&
              after.find("\"rootValue\":") != std::string::npos,
          "The web snapshot should serialize every requested MCTS counter and timing field.");
}

void configured_alpha_beta_bot_is_used_serialized_and_measured() {
  ps::BotConfig config;
  config.kind = ps::BotKind::AlphaBeta;
  config.seed = std::numeric_limits<std::uint64_t>::max();
  config.alpha_beta_depth = 1;
  config.alpha_beta_max_nodes = 1'000;

  ps::WebGameSession session(ps::Player::Two, config, ps::RulesConfig{8, 1}, 47);
  std::unique_ptr<ps::Bot> control = ps::make_bot(config);
  const ps::Move expected = control->choose_move(session.match().state());

  require(session.bot_config().kind == ps::BotKind::AlphaBeta &&
              session.bot_config().seed == config.seed &&
              session.bot_config().alpha_beta_depth == 1,
          "The web session should retain the selected AlphaBetaBot depth.");

  const std::string before = session.snapshot_json();
  require(before.find("\"one\":{\"kind\":\"AlphaBetaBot\",\"seed\":"
                      "\"18446744073709551615\",\"depth\":1}") !=
              std::string::npos,
          "The replay should serialize AlphaBetaBot kind, exact seed, and depth.");
  require(before.find("\"botConfiguration\":{\"kind\":\"AlphaBetaBot\","
                      "\"seed\":\"18446744073709551615\",\"depth\":1}") !=
              std::string::npos,
          "Diagnostics metadata should retain the active AlphaBetaBot configuration.");

  const ps::WebGameCommandResult result = session.play_bot(0);
  require(result.ok() && result.move.has_value() && result.move->to == expected.to,
          "The live web session should move with the configured AlphaBetaBot.");
  require(session.bot_searches().size() == 1,
          "Each successful AlphaBetaBot decision should record one diagnostic.");
  const ps::WebBotSearchDiagnostic &search = session.bot_searches().front();
  require(search.requested_turn_depth == 1 &&
              search.alpha_beta_stats.has_value() &&
              search.alpha_beta_stats->nodes > 0 &&
              search.alpha_beta_stats->completed_turn_depth == 1,
          "AlphaBetaBot diagnostics should retain requested depth and measured work.");

  const std::string after = session.snapshot_json();
  require(after.find("\"searchType\":\"alphaBeta\"") != std::string::npos &&
              after.find("\"requestedDepth\":1") != std::string::npos &&
              after.find("\"completedDepth\":1") != std::string::npos &&
              after.find("\"leafEvaluations\":") != std::string::npos &&
              after.find("\"rootScoreValid\":true") != std::string::npos &&
              after.find("\"decisionTimeNs\":") != std::string::npos,
          "The browser snapshot should expose typed hand alpha-beta diagnostics.");
  require(session.human_match_json().find(
              "\"botSearches\":[{\"ply\":1") != std::string::npos,
          "Human-match exports should retain AlphaBetaBot diagnostics.");
}

void configured_jacek_bot_is_used_serialized_and_measured() {
  ps::BotConfig config;
  config.kind = ps::BotKind::JacekInspired;
  config.seed = 59;
  config.alpha_beta_depth = 2;
  config.alpha_beta_max_nodes = 20'000;

  ps::WebGameSession session(ps::Player::Two, config, ps::RulesConfig{}, 53);
  std::unique_ptr<ps::Bot> control = ps::make_bot(config);
  const ps::Move expected = control->choose_move(session.match().state());

  const std::string before = session.snapshot_json();
  require(before.find("\"one\":{\"kind\":\"JacekInspiredBot\","
                      "\"seed\":\"59\",\"depth\":2,\"maxNodes\":20000,"
                      "\"maxTimeMs\":0,\"modelSha256\":\"") !=
              std::string::npos &&
              before.find(std::string(ps::JacekInspiredBot::model_sha256())) !=
                  std::string::npos,
          "The replay should identify the independently trained model and fixed search limits.");

  const ps::WebGameCommandResult result = session.play_bot(0);
  require(result.ok() && result.move.has_value() &&
              result.move->to == expected.to &&
              session.bot_searches().size() == 1,
          "The live web session should make the same legal Jacek-inspired move as the factory bot.");

  const ps::WebBotSearchDiagnostic &search = session.bot_searches().front();
  require(search.requested_turn_depth == 2 &&
              search.alpha_beta_stats.has_value() &&
              search.alpha_beta_stats->nodes > 0 &&
              search.alpha_beta_stats->completed_turn_depth == 2,
          "Jacek-inspired diagnostics should retain requested/completed depth and measured work.");

  const std::string after = session.snapshot_json();
  require(after.find("\"searchType\":\"alphaBeta\"") != std::string::npos &&
              after.find("\"requestedDepth\":2") != std::string::npos &&
              after.find("\"completedDepth\":2") != std::string::npos &&
              after.find("\"leafEvaluations\":") != std::string::npos &&
              after.find("\"rootScoreValid\":true") != std::string::npos &&
              after.find("\"budgetExhausted\":false") != std::string::npos,
          "The browser snapshot should expose a valid typed neural alpha-beta score.");
}

void interrupted_jacek_search_does_not_claim_a_completed_root_score() {
  ps::BotConfig config;
  config.kind = ps::BotKind::JacekInspired;
  config.seed = 61;
  config.alpha_beta_depth = 6;
  config.alpha_beta_max_nodes = 1;

  ps::WebGameSession session(ps::Player::Two, config);
  const ps::WebGameCommandResult result = session.play_bot(0);

  require(result.ok() && session.bot_searches().size() == 1 &&
              session.bot_searches().front().alpha_beta_stats.has_value(),
          "A node-limited Jacek-inspired decision should retain its diagnostic.");
  const ps::AlphaBetaSearchStats &stats =
      *session.bot_searches().front().alpha_beta_stats;
  require(stats.completed_turn_depth == 0 && stats.budget_exhausted,
          "The one-node fixture should interrupt its first search iteration.");

  const std::string snapshot = session.snapshot_json();
  require(snapshot.find("\"completedDepth\":0") != std::string::npos &&
              snapshot.find("\"rootScoreValid\":false") != std::string::npos,
          "An interrupted first iteration must mark its fallback root score invalid.");
}

void rank5_derived_runs_for_humans_on_both_sides_and_exports_diagnostics() {
  ps::BotConfig config;
  config.kind = ps::BotKind::Rank5Derived;
  config.seed = std::numeric_limits<std::uint64_t>::max();

  ps::WebGameSession player_two_human(ps::Player::Two, config);
  const std::string before = player_two_human.snapshot_json();
  require(before.find(
              "\"one\":{\"kind\":\"Rank5DerivedBot\",\"profile\":"
              "\"50k-demo\",\"maxNodes\":50000,\"modelBlendPercent\":0,"
              "\"replayBookEnabled\":false,\"originalArtifact\":{"
              "\"name\":\"rank_5\",\"rank\":5,\"fieldSize\":206,"
              "\"submissionId\":\"41015554\",\"sha256\":"
              "\"f29959c4b6db6225de4e3913ee1eb020c7adf4e5363cabff545bfa275d0dce29\"}}") !=
              std::string::npos &&
              before.find("\"two\":{\"kind\":\"Human\"}") !=
                  std::string::npos,
          "Player One should expose the fixed Rank5Derived browser profile and provenance.");

  const ps::WebGameCommandResult opening = player_two_human.play_bot(0);
  require(opening.ok() && opening.move.has_value() &&
              opening.move->player == ps::Player::One &&
              player_two_human.bot_searches().size() == 1,
          "Rank5DerivedBot should make and diagnose a legal Player One move.");
  const ps::WebBotSearchDiagnostic &opening_search =
      player_two_human.bot_searches().front();
  require(opening_search.rank5_derived_stats.has_value() &&
              opening_search.rank5_derived_stats->nodes > 0 &&
              opening_search.rank5_derived_stats->planned_action_length > 0 &&
              opening_search.rank5_derived_stats->current_edge_index == 0 &&
              !opening_search.rank5_derived_stats->cached_continuation,
          "The opening diagnostic should retain the complete-action Rank5 search result.");

  const std::string after = player_two_human.snapshot_json();
  require(after.find("\"searchType\":\"rank5Derived\"") !=
              std::string::npos &&
              after.find("\"requestedNodes\":50000") != std::string::npos &&
              after.find("\"visitedNodes\":") != std::string::npos &&
              after.find("\"completedDepth\":") != std::string::npos &&
              after.find("\"attemptedDepth\":") != std::string::npos &&
              after.find("\"rootScore\":") != std::string::npos &&
              after.find("\"budgetExhausted\":") != std::string::npos &&
              after.find("\"plannedActionLength\":") != std::string::npos &&
              after.find("\"currentEdgeIndex\":0") != std::string::npos &&
              after.find("\"cachedContinuation\":false") !=
                  std::string::npos,
          "Rank5 browser diagnostics should expose every typed fixed-profile field.");
  const std::string exported = player_two_human.human_match_json();
  require(exported.find("\"botSearches\":[{\"ply\":1") !=
              std::string::npos &&
              exported.find("\"searchType\":\"rank5Derived\"") !=
                  std::string::npos,
          "Human-match exports should preserve Rank5 diagnostics losslessly.");

  ps::WebGameSession player_one_human(ps::Player::One, config);
  require(player_one_human.play_human(0, 0).ok(),
          "The Player One human fixture should hand the turn to the bot.");
  const ps::WebGameCommandResult reply = player_one_human.play_bot(1);
  require(reply.ok() && reply.move.has_value() &&
              reply.move->player == ps::Player::Two &&
              player_one_human.bot_searches().size() == 1 &&
              player_one_human.bot_searches().front().rank5_derived_stats.has_value(),
          "Rank5DerivedBot should also run and diagnose moves as Player Two.");

  require(player_one_human.play_human(2, 0).ok(),
          "The second human fixture move should reach the Rank5 rebound action.");
  const ps::WebGameCommandResult rebound = player_one_human.play_bot(3);
  const ps::WebGameCommandResult continuation = player_one_human.play_bot(4);
  require(rebound.ok() && rebound.move->extra_turn && continuation.ok() &&
              player_one_human.bot_searches().size() == 3,
          "The fixture should expose a separately commanded cached rebound edge.");
  const ps::Rank5DerivedSearchStats &cached =
      *player_one_human.bot_searches().back().rank5_derived_stats;
  require(cached.nodes == 0 && cached.planned_action_length == 2 &&
              cached.current_edge_index == 1 && cached.cached_continuation,
          "Cached Rank5 edges should retain their originating action metadata "
          "without revisiting nodes.");
  const std::string continued_snapshot = player_one_human.snapshot_json();
  require(continued_snapshot.find("\"lastBotSearch\":{\"ply\":5") !=
              std::string::npos &&
              continued_snapshot.find("\"requestedNodes\":50000,"
                                      "\"visitedNodes\":0") !=
                  std::string::npos &&
              continued_snapshot.find("\"plannedActionLength\":2,"
                                      "\"currentEdgeIndex\":1,"
                                      "\"cachedContinuation\":true") !=
                  std::string::npos,
          "Cached Rank5 diagnostics should serialize the fixed request and zero-based edge index.");
}

void proven_root_can_complete_fewer_iterations_than_requested() {
  const ps::BotConfig config{ps::BotKind::Mcts, 47, 64};
  ps::WebGameSession session(ps::Player::Two, config, ps::RulesConfig{8, 1});

  const ps::WebGameCommandResult result = session.play_bot(0);

  require(result.ok() && session.bot_searches().size() == 1,
          "The immediate-goal fixture should produce one recorded MCTS decision.");
  const ps::WebBotSearchDiagnostic &search = session.bot_searches().front();
  require(search.requested_iterations == 64 &&
              search.stats.iterations < search.requested_iterations &&
              search.stats.proven_winner == ps::Player::One,
          "A proven root should be allowed to stop before its requested work budget.");
}

void rebound_bot_turns_record_separate_searches() {
  const ps::BotConfig config{ps::BotKind::Mcts, 1, 1};
  ps::WebGameSession session(ps::Player::One, config);

  require(session.play_human(0, 0).ok(),
          "The first fixture human move should succeed.");
  require(session.play_bot(1).ok(),
          "The first fixture bot move should succeed.");
  require(session.play_human(2, 0).ok(),
          "The second fixture human move should succeed.");
  const ps::WebGameCommandResult rebound = session.play_bot(3);
  require(rebound.ok() && rebound.move->extra_turn,
          "The fixture's second bot decision should grant a rebound turn.");
  const ps::WebGameCommandResult follow_up = session.play_bot(4);

  require(follow_up.ok() && session.bot_searches().size() == 3,
          "A bot rebound should be followed by a separately recorded search.");
  const ps::WebBotSearchDiagnostic &first_rebound = session.bot_searches()[1];
  const ps::WebBotSearchDiagnostic &second_rebound = session.bot_searches()[2];
  require(first_rebound.ply == 4 && second_rebound.ply == 5 &&
              first_rebound.player == ps::Player::Two &&
              second_rebound.player == ps::Player::Two,
          "Consecutive rebound decisions should retain distinct plies for the same player.");

  const std::string first_snapshot = session.snapshot_json();
  const std::string second_snapshot = session.snapshot_json();
  const std::size_t history_start = first_snapshot.find("\"botSearches\":[");
  const std::size_t first = first_snapshot.find("\"ply\":2", history_start);
  const std::size_t second = first_snapshot.find("\"ply\":4", first + 1);
  const std::size_t third = first_snapshot.find("\"ply\":5", second + 1);
  require(first_snapshot == second_snapshot &&
              first_snapshot.find("\"lastBotSearch\":{\"ply\":5") !=
                  std::string::npos &&
              history_start != std::string::npos && first < second &&
              second < third,
          "Snapshot reads should retain ordered rebound-search history and its latest entry.");
}

void diagnostics_survive_snapshot_reads_and_export_losslessly() {
  const ps::BotConfig config{
      ps::BotKind::Mcts,
      std::numeric_limits<std::uint64_t>::max(),
      8,
  };
  ps::WebGameSession session(ps::Player::Two, config);
  require(session.play_bot(0).ok(),
          "The export fixture should record an initial bot decision.");

  const std::string first_snapshot = session.snapshot_json();
  const std::string second_snapshot = session.snapshot_json();
  require(first_snapshot == second_snapshot && session.bot_searches().size() == 1,
          "Ordinary snapshot reads should preserve the complete stored history.");

  const std::string exported = session.human_match_json();
  require(exported.find("{\"schema\":\"papersoccer.human-match.v1\","
                        "\"replay\":{\"schema\":\"papersoccer.replay.v2\"") ==
              0 &&
              exported.find("\"botConfiguration\":{\"kind\":\"MctsBot\","
                            "\"seed\":\"18446744073709551615\","
                            "\"iterations\":8}") != std::string::npos &&
              exported.find("\"botSearches\":[{\"ply\":1") !=
                  std::string::npos &&
              exported.find("\"tacticalProbes\":0") !=
                  std::string::npos &&
              exported.find("\"maxTacticalDepth\":0") !=
                  std::string::npos,
          "Human-match export should wrap the standard replay, lossless config, and history.");
}

void live_replay_truncation_round_trips_to_game_review_contract() {
  const auto require_review_accepts = [](const ps::Match &match,
                                         bool truncated) {
    ps::GameReviewConfig config;
    config.fast_calibration = {
        "web-session-roundtrip-fast-v1", "fast-50k", 0.0, 0.00001};
    ps::GameReviewSession review(config, match.state().config);
    for (const ps::PlayedMove &move : match.history()) {
      review.append_move(ps::DeclaredReviewMove{
          move.ply, move.player, move.from, move.to, move.extra_turn,
          move.status_after});
    }
    review.finalize(ps::DeclaredReviewOutcome{
        match.state().status, ps::winner(match.state()), truncated});
    require(review.snapshot().finalized && !review.snapshot().cancelled,
            "A live export should satisfy the authoritative review outcome contract.");
  };

  ps::WebGameSession active(ps::Player::One, 17);
  require(active.play_human(0, 3).ok() &&
              !ps::is_terminal(active.match().state()),
          "The active-export fixture should remain in progress after one move.");
  const std::string active_snapshot = active.snapshot_json();
  const std::string active_export = active.human_match_json();
  require(active_snapshot.find(
              "\"status\":\"inProgress\",\"winner\":null,"
              "\"truncated\":true") != std::string::npos &&
              active_export.find(
                  "\"status\":\"inProgress\",\"winner\":null,"
                  "\"truncated\":true") != std::string::npos,
          "In-progress snapshots and human-match exports should be reviewable truncations.");
  require_review_accepts(active.match(), true);

  ps::RulesConfig compact_rules{8, 1};
  ps::WebGameSession terminal(ps::Player::One, 19, compact_rules);
  const std::vector<ps::Move> moves = terminal.match().legal_moves();
  std::size_t goal_move_id = 0;
  while (goal_move_id < moves.size() && moves[goal_move_id].to.y != 0) {
    ++goal_move_id;
  }
  require(goal_move_id < moves.size() &&
              terminal.play_human(0, goal_move_id).ok() &&
              ps::is_terminal(terminal.match().state()),
          "The terminal-export fixture should finish with one legal goal move.");
  const std::string terminal_snapshot = terminal.snapshot_json();
  const std::string terminal_export = terminal.human_match_json();
  require(terminal_snapshot.find("\"truncated\":false") !=
                  std::string::npos &&
              terminal_export.find("\"truncated\":false") !=
                  std::string::npos,
          "Terminal snapshots and human-match exports should not claim truncation.");
  require_review_accepts(terminal.match(), false);
}

void bot_factory_rejects_unknown_kinds() {
  ps::BotConfig config;
  config.kind = static_cast<ps::BotKind>(99);

  bool threw = false;
  try {
    (void)ps::make_bot(config);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  require(threw, "The shared bot factory should reject unknown bot kinds.");
}

void stale_revision_is_rejected_without_advancing_the_bot_rng() {
  ps::WebGameSession rejected_first(ps::Player::Two, 17);
  ps::WebGameSession control(ps::Player::Two, 17);
  const std::string before = rejected_first.snapshot_json();

  const ps::WebGameCommandResult stale = rejected_first.play_bot(9);
  require_error(stale, ps::WebGameErrorCode::StaleRevision,
                "A stale bot command should be rejected");
  require(rejected_first.snapshot_json() == before,
          "A stale command should not change any serialized session state.");

  const ps::WebGameCommandResult after_rejection = rejected_first.play_bot(0);
  const ps::WebGameCommandResult expected = control.play_bot(0);
  require(after_rejection.ok() && expected.ok(),
          "Both current bot commands should succeed.");
  require(after_rejection.move == expected.move,
          "Rejecting a stale bot command must not consume a random value.");
}

void wrong_controller_is_rejected_without_mutation() {
  ps::WebGameSession session(ps::Player::One, 23);
  const std::string before = session.snapshot_json();

  const ps::WebGameCommandResult bot_result = session.play_bot(0);
  require_error(bot_result, ps::WebGameErrorCode::WrongTurn,
                "The bot should not move during the human's turn");
  require(session.snapshot_json() == before,
          "A wrong-controller command should leave the session unchanged.");

  const ps::WebGameCommandResult human_result = session.play_human(0, 3);
  require(human_result.ok(), "The human's current legal move should still succeed.");
  const std::string after_human = session.snapshot_json();
  const ps::WebGameCommandResult second_human = session.play_human(1, 0);
  require_error(second_human, ps::WebGameErrorCode::WrongTurn,
                "The human should not move during the bot's turn");
  require(session.snapshot_json() == after_human,
          "A rejected second human move should not mutate the session.");
}

void out_of_range_move_id_is_rejected_without_mutation() {
  ps::WebGameSession session(ps::Player::One, 29);
  const std::string before = session.snapshot_json();

  const ps::WebGameCommandResult result = session.play_human(0, 8);

  require_error(result, ps::WebGameErrorCode::MoveOutOfRange,
                "A move ID outside the current legal list should be rejected");
  require(session.snapshot_json() == before,
          "An out-of-range move ID should leave state, history, and revision unchanged.");
}

void bot_command_uses_the_cpp_random_bot_and_returns_one_ply() {
  ps::WebGameSession session(ps::Player::Two, 17);

  const ps::WebGameCommandResult result = session.play_bot(0);

  require(result.ok() && result.move.has_value(),
          "The bot should make one move when it owns the turn.");
  require(result.move->player == ps::Player::One &&
              result.move->to == ps::Point{4, 5},
          "Seed 17 should use the existing deterministic C++ RandomBot sequence.");
  require(result.revision == 1 && session.match().history().size() == 1,
          "A bot command should apply exactly one ply, leaving rebound sequencing to callers.");
}

void undo_rewinds_one_ply_per_revision_and_stops_at_the_start() {
  ps::WebGameSession session(ps::Player::Two, 17);

  const ps::WebGameCommandResult bot = session.play_bot(0);
  require(bot.ok(), "The undo fixture's opening bot move should succeed.");
  const ps::Point after_bot = session.match().state().ball;
  const ps::WebGameCommandResult human = session.play_human(1, 0);
  require(human.ok() && session.match().history().size() == 2,
          "The undo fixture should contain one bot and one human move.");

  const ps::WebGameCommandResult first_undo = session.undo(2);
  require(first_undo.ok() && first_undo.revision == 3 &&
              first_undo.move == human.move &&
              session.match().history().size() == 1 &&
              session.match().state().ball == after_bot &&
              session.match().state().to_move == ps::Player::Two,
          "The first undo should remove only the latest human ply.");

  const std::string after_first_undo = session.snapshot_json();
  require_error(session.undo(2), ps::WebGameErrorCode::StaleRevision,
                "An undo command should reject a stale revision");
  require(session.snapshot_json() == after_first_undo,
          "A rejected stale undo should not mutate the restored game.");

  const ps::WebGameCommandResult second_undo = session.undo(3);
  require(second_undo.ok() && second_undo.revision == 4 &&
              second_undo.move == bot.move && session.match().history().empty() &&
              session.match().state().ball == ps::Point{4, 6} &&
              session.match().state().to_move == ps::Player::One,
          "The second undo should independently remove the bot ply.");

  const std::string initial_again = session.snapshot_json();
  require_error(session.undo(4), ps::WebGameErrorCode::NoMovesToUndo,
                "Undo should stop cleanly at the initial position");
  require(session.snapshot_json() == initial_again && session.revision() == 4,
          "An empty undo should not advance the revision or change the snapshot.");
}

void undo_removes_discarded_bot_diagnostics_and_reopens_terminal_games() {
  const ps::BotConfig mcts_config{ps::BotKind::Mcts, 31, 1};
  ps::WebGameSession diagnostic_session(ps::Player::Two, mcts_config);
  require(diagnostic_session.play_bot(0).ok() &&
              diagnostic_session.bot_searches().size() == 1,
          "The diagnostic fixture should record one bot search.");
  require(diagnostic_session.undo(1).ok() &&
              diagnostic_session.bot_searches().empty(),
          "Undoing a bot move should discard diagnostics for that removed ply.");
  require(diagnostic_session.snapshot_json().find(
              "\"lastBotSearch\":null,\"botSearches\":[]") !=
              std::string::npos,
          "Snapshots should not expose diagnostics from an undone future.");

  ps::WebGameSession terminal_session(ps::Player::One, 41,
                                      ps::RulesConfig{8, 1});
  const std::vector<ps::Move> terminal_moves =
      terminal_session.match().legal_moves();
  std::size_t goal_move_id = 0;
  while (goal_move_id < terminal_moves.size() &&
         terminal_moves[goal_move_id].to.y != 0) {
    ++goal_move_id;
  }
  require(goal_move_id < terminal_moves.size() &&
              terminal_session.play_human(0, goal_move_id).ok() &&
              ps::is_terminal(terminal_session.match().state()),
          "The terminal undo fixture should finish in one human move.");
  const ps::WebGameCommandResult reopened = terminal_session.undo(1);
  require(reopened.ok() && reopened.revision == 2 &&
              !ps::is_terminal(terminal_session.match().state()) &&
              !terminal_session.match().legal_moves().empty(),
          "Undo should be accepted after game over and reopen the prior position.");
}

void terminal_session_rejects_both_controller_commands() {
  ps::WebGameSession session(ps::Player::One, 41);
  std::size_t plies = 0;

  while (!ps::is_terminal(session.match().state())) {
    ps::WebGameCommandResult result;
    if (session.match().state().to_move == session.human_player()) {
      result = session.play_human(session.revision(), 0);
    } else {
      result = session.play_bot(session.revision());
    }
    require(result.ok(), "The deterministic test game should accept every current command.");
    ++plies;
    require(plies <= 512, "The deterministic test game should terminate.");
  }

  const std::string terminal_snapshot = session.snapshot_json();
  const ps::WebGameCommandResult human = session.play_human(session.revision(), 0);
  const ps::WebGameCommandResult bot = session.play_bot(session.revision());

  require_error(human, ps::WebGameErrorCode::TerminalGame,
                "A terminal session should reject human moves");
  require_error(bot, ps::WebGameErrorCode::TerminalGame,
                "A terminal session should reject bot moves");
  require(session.snapshot_json() == terminal_snapshot,
          "Terminal command rejections should not mutate the completed game.");
  require(terminal_snapshot.find("\"legalMoves\":[]") != std::string::npos,
          "A terminal snapshot should expose no legal destinations.");
}

void zero_length_bot_replay_is_immediately_truncated() {
  const ps::BotConfig player_one{
      ps::BotKind::Random,
      std::numeric_limits<std::uint64_t>::max(),
      8,
  };
  const ps::BotConfig player_two{ps::BotKind::Mcts, 29, 8};
  ps::WebBotReplaySession replay(player_one, player_two, 0,
                                 ps::RulesConfig{}, 71);

  require(replay.done() && replay.truncated() && replay.revision() == 0 &&
              replay.match().history().empty(),
          "A zero-ply replay should finish immediately without choosing a move.");
  require(replay.max_plies() == 0 &&
              replay.player_one_config().seed == player_one.seed &&
              replay.player_two_config().kind == ps::BotKind::Mcts,
          "A replay session should expose its independent configurations and limit.");

  const std::string snapshot = replay.snapshot_json();
  require(snapshot.find("\"schema\":\"papersoccer.bot-replay-session.v1\"") !=
              std::string::npos,
          "A bot replay snapshot should identify its session schema.");
  require(snapshot.find("\"sessionId\":71,\"revision\":0,\"done\":true") !=
              std::string::npos,
          "The initial snapshot should expose replay identity, revision, and completion.");
  require(snapshot.find("\"one\":{\"kind\":\"RandomBot\",\"seed\":"
                      "\"18446744073709551615\"}") != std::string::npos,
          "Player One metadata should preserve its independently selected full seed.");
  require(snapshot.find("\"two\":{\"kind\":\"MctsBot\",\"seed\":\"29\","
                      "\"iterations\":8}") != std::string::npos,
          "Player Two metadata should preserve its independent MCTS config.");
  require(snapshot.find("\"status\":\"inProgress\",\"winner\":null,"
                      "\"truncated\":true,\"moves\":[]") != std::string::npos,
          "A zero-ply replay document should be in progress but explicitly truncated.");

  require_error(replay.play_next(0), ps::WebGameErrorCode::ReplayComplete,
                "A completed zero-ply replay should reject generation commands");
}

void bot_replay_steps_one_ply_per_revision_and_truncates_at_limit() {
  const ps::BotConfig player_one{ps::BotKind::Random, 17, 8};
  const ps::BotConfig player_two{ps::BotKind::Random, 18, 8};
  ps::WebBotReplaySession replay(player_one, player_two, 2,
                                 ps::RulesConfig{}, 73);
  ps::WebBotReplaySession control(player_one, player_two, 2);

  const std::string initial = replay.snapshot_json();
  require_error(replay.play_next(9), ps::WebGameErrorCode::StaleRevision,
                "A stale bot-replay command should be rejected");
  require(replay.snapshot_json() == initial,
          "Rejecting a stale replay command should not consume bot randomness.");

  const ps::WebGameCommandResult first = replay.play_next(0);
  const ps::WebGameCommandResult expected_first = control.play_next(0);
  require(first.ok() && expected_first.ok() && first.move == expected_first.move,
          "A current replay command should choose exactly one deterministic bot move.");
  require(first.revision == 1 && replay.revision() == 1 && !replay.done() &&
              replay.match().history().size() == 1,
          "The first replay move should advance one revision without reaching the limit.");

  const ps::WebGameCommandResult second = replay.play_next(1);
  require(second.ok() && second.revision == 2 && replay.done() && replay.truncated(),
          "The second in-progress move should finish and truncate a two-ply replay.");
  require(replay.match().history().size() == 2,
          "Reaching the replay limit should retain exactly the configured move count.");
  const std::string complete = replay.snapshot_json();
  require(complete.find("\"revision\":2,\"done\":true") != std::string::npos &&
              complete.find("\"truncated\":true,\"moves\":[") !=
                  std::string::npos,
          "A limited replay snapshot should expose its final revision and truncation.");

  require_error(replay.play_next(2), ps::WebGameErrorCode::ReplayComplete,
                "A replay at its ply limit should reject further commands");
  require(replay.snapshot_json() == complete,
          "Rejecting a command after completion should not mutate the replay.");
}

void bounded_mcts_bot_replay_uses_the_selected_player_config() {
  const ps::BotConfig player_one{ps::BotKind::Mcts, 31, 8};
  const ps::BotConfig player_two{ps::BotKind::Random, 37, 8};
  ps::WebBotReplaySession replay(player_one, player_two, 1);
  std::unique_ptr<ps::Bot> control = ps::make_bot(player_one);
  const ps::Move expected = control->choose_move(replay.match().state());

  const ps::WebGameCommandResult result = replay.play_next(0);
  require(result.ok() && result.move.has_value() &&
              result.move->player == ps::Player::One &&
              result.move->to == expected.to,
          "The replay should use Player One's selected bounded MctsBot.");
  require(replay.done() && replay.truncated(),
          "A one-ply nonterminal MCTS replay should truncate at its bound.");
}

void bot_replays_support_rank5_as_either_or_both_players() {
  ps::BotConfig rank5;
  rank5.kind = ps::BotKind::Rank5Derived;
  const ps::BotConfig random{ps::BotKind::Random, 37, 8};

  const ps::WebBotReplaySession rank5_as_one(rank5, random, 0);
  const ps::WebBotReplaySession rank5_as_two(random, rank5, 0);
  require(rank5_as_one.snapshot_json().find(
              "\"one\":{\"kind\":\"Rank5DerivedBot\",\"profile\":\"50k-demo\"") !=
              std::string::npos &&
              rank5_as_two.snapshot_json().find(
                  "\"two\":{\"kind\":\"Rank5DerivedBot\",\"profile\":\"50k-demo\"") !=
                  std::string::npos,
          "Independent replay configurations should accept Rank5DerivedBot on either side.");

  ps::WebBotReplaySession both(rank5, rank5, 2);
  require(both.play_next(0).ok() && both.play_next(1).ok() &&
              both.done() && both.truncated() &&
              both.bot_searches().size() == 2 &&
              both.bot_searches()[0].player == ps::Player::One &&
              both.bot_searches()[1].player == ps::Player::Two &&
              both.bot_searches()[0].rank5_derived_stats.has_value() &&
              both.bot_searches()[1].rank5_derived_stats.has_value(),
          "A both-Rank5 replay should play and retain one typed diagnostic per side.");

  const std::string snapshot = both.snapshot_json();
  const std::size_t first = snapshot.find("\"searchType\":\"rank5Derived\"");
  const std::size_t second = snapshot.find("\"searchType\":\"rank5Derived\"",
                                           first + 1);
  require(snapshot.find("\"botSearches\":[{\"ply\":1") !=
              std::string::npos &&
              first != std::string::npos && second != std::string::npos,
          "Bot-replay snapshots should preserve ordered Rank5 diagnostics outside replay.v2.");
}

void rank5_native_transcript_matches_the_shared_wasm_fixture() {
  std::ifstream fixture(
      PAPERSOCCER_SOURCE_DIR "/tests/fixtures/rank5_derived_vs_mcts_path.txt");
  require(static_cast<bool>(fixture),
          "The shared Rank5 native/Wasm transcript fixture should be readable.");
  std::vector<ps::Point> expected;
  std::string line;
  while (std::getline(fixture, line)) {
    if (line.empty() || line.front() == '#') {
      continue;
    }
    std::istringstream values(line);
    ps::Point point;
    require(static_cast<bool>(values >> point.x >> point.y),
            "Every transcript fixture row should contain one x/y endpoint.");
    expected.push_back(point);
  }

  ps::BotConfig rank5;
  rank5.kind = ps::BotKind::Rank5Derived;
  const ps::BotConfig mcts{ps::BotKind::Mcts, 23, 8};
  ps::WebBotReplaySession replay(rank5, mcts, 512);
  while (!replay.done()) {
    require(replay.play_next(replay.revision()).ok(),
            "The native parity replay should accept every bounded move.");
  }

  const auto &history = replay.match().history();
  require(!replay.truncated() && history.size() == expected.size(),
          "The native parity replay should terminate at the fixture length.");
  for (std::size_t index = 0; index < expected.size(); ++index) {
    require(history[index].to == expected[index],
            "The native Rank5-vs-MCTS path should match the shared Wasm fixture.");
  }
}

void bot_replay_runs_to_a_terminal_untruncated_game() {
  ps::WebBotReplaySession replay(
      ps::BotConfig{ps::BotKind::Random, 17, 8},
      ps::BotConfig{ps::BotKind::Random, 18, 8}, 512);

  while (!replay.done()) {
    const ps::WebGameCommandResult result = replay.play_next(replay.revision());
    require(result.ok(), "Every current self-play command should succeed.");
    require(replay.revision() <= 512,
            "The deterministic self-play fixture should finish within its limit.");
  }

  require(ps::is_terminal(replay.match().state()) && !replay.truncated() &&
              replay.revision() == replay.match().history().size(),
          "A naturally completed bot replay should be terminal and untruncated.");
  const std::string snapshot = replay.snapshot_json();
  require(snapshot.find("\"done\":true") != std::string::npos &&
              snapshot.find("\"truncated\":false") != std::string::npos &&
              snapshot.find("\"winner\":null") == std::string::npos,
          "A terminal replay snapshot should expose completion and a winner.");
}

void error_codes_have_stable_bridge_names() {
  require(ps::web_game_error_code_name(ps::WebGameErrorCode::StaleSession) ==
                  "stale_session" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::StaleRevision) ==
              "stale_revision" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::WrongTurn) ==
                  "wrong_turn" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::TerminalGame) ==
                  "terminal_game" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::MoveOutOfRange) ==
                  "move_out_of_range" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::NoLegalMoves) ==
                  "no_legal_moves" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::NoMovesToUndo) ==
                  "no_moves_to_undo" &&
              ps::web_game_error_code_name(ps::WebGameErrorCode::ReplayComplete) ==
                  "replay_complete",
          "Every command error should have a stable machine-readable bridge name.");
}

void invalid_human_player_is_rejected() {
  bool threw = false;
  try {
    (void)ps::WebGameSession(static_cast<ps::Player>(99), 17);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  require(threw, "A session should reject values outside the Player enum.");
}

void play_human_to(ps::WebGameSession &session, ps::Point destination) {
  const auto moves = session.match().legal_moves();
  for (std::size_t id = 0; id < moves.size(); ++id) {
    if (moves[id].to == destination) {
      require(session.play_human(session.revision(), id).ok(),
              "The current human should own this edge.");
      return;
    }
  }
  throw std::runtime_error("The expected human edge is missing.");
}

void contest_sessions_restrict_opponents_and_preserve_standard_replays() {
  for (const auto kind :
       {ps::BotKind::Random, ps::BotKind::Mcts, ps::BotKind::AlphaBeta}) {
    ps::BotConfig config{kind, 37, 4};
    config.alpha_beta_depth = 1;
    ps::WebGameSession contest(ps::Player::Two, config, ps::web_codingame_rules);
    require(!contest.uses_relay(), "Built-in bots must use the native controller.");
    require_error(contest.play_relay(0, "6"), ps::WebGameErrorCode::WrongController,
                  "An external reply must not control a built-in opponent");
    require(contest.play_bot(0).ok(), "The bot should play under CodinGame rules.");
    const auto exported = contest.human_match_json();
    require(exported.find(R"("schema":"papersoccer.replay.v3")") != std::string::npos &&
                exported.find(R"("goalRule":"ownGoalsAllowed","blockedRule":"moverLoses")") !=
                    std::string::npos,
            "The live export should identify both contest rules.");
    const ps::WebGameSession standard(ps::Player::One, config);
    require(standard.human_match_json().find(
                R"("schema":"papersoccer.replay.v2","rules":{"width":8,"height":10})") !=
                std::string::npos,
            "The Standard v2 replay contract must be unchanged.");
  }
  for (const auto kind :
       {ps::BotKind::JacekInspired, ps::BotKind::Rank5Derived,
        ps::BotKind::DeepTurnSearch, ps::BotKind::JacekReplayBfm}) {
    bool rejected = false;
    try {
      (void)ps::WebGameSession(ps::Player::One, ps::BotConfig{kind},
                               ps::web_codingame_rules);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "Only web opponents approved for CodinGame may start.");
  }
}

void relay_turns_validate_before_commit_and_undo_by_edge() {
  ps::WebGameSession game(ps::Player::Two, ps::WebRelayOpponent{}, 57);
  require(game.uses_relay() && game.bot_player() == ps::Player::One,
          "Relay should take the selected seat without an internal bot.");
  require_error(game.play_bot(0), ps::WebGameErrorCode::WrongController,
                "The built-in path must not supply a fallback for Relay");
  const auto first = game.play_relay(0, "6");
  require(first.ok() && first.revision == 1 && first.move->to == ps::Point{3, 6} &&
              first.snapshots_json == "[" + game.snapshot_json() + "]",
          "The prepared opening should move west and yield one snapshot.");
  require_error(game.play_relay(1, "7"), ps::WebGameErrorCode::WrongTurn,
                "Relay cannot supply the human's move");
  play_human_to(game, {2, 5});
  require(game.play_relay(2, "4").ok(), "The next prepared move is south.");
  play_human_to(game, {1, 5});

  const auto before = game.snapshot_json();
  require_error(game.play_relay(3, "21"), ps::WebGameErrorCode::StaleRevision,
                "A delayed reply must retain the original revision");
  for (const auto &bad : std::vector<std::string>{
           "", "8", "2x", std::string("21\0", 3), "2", "26", "210",
           std::string(317, '0')}) {
    const auto result = game.play_relay(4, bad);
    require_error(result, ps::WebGameErrorCode::InvalidRelayTurn,
                  "A malformed, illegal, incomplete or overlong turn must fail");
    require(result.snapshots_json.empty() && game.snapshot_json() == before,
            "A rejected prefix must not leak a frame or mutate the game.");
  }

  const auto reply = game.play_relay(4, "21");
  const auto &moves = game.match().history();
  require(reply.ok() && reply.revision == 6 && moves.size() == 6 &&
              moves[4].extra_turn && moves[4].to == ps::Point{2, 5} &&
              !moves[5].extra_turn && moves[5].to == ps::Point{3, 4} &&
              game.match().state().to_move == ps::Player::Two,
          "The prepared east-northeast reply should play a complete turn.");
  require(reply.snapshots_json.find(R"("revision":5,)") != std::string::npos &&
              reply.snapshots_json.ends_with("," + game.snapshot_json() + "]"),
          "Relay frames must include the intermediate and final states.");
  require(game.bot_searches().empty() &&
              game.human_match_json().find(
                  R"("botConfiguration":{"kind":"Relay","firstTurnMs":775,"laterTurnMs":160})") !=
                  std::string::npos,
          "An external opponent supplies fixed timing metadata only.");
  require(game.undo(6).ok() && game.revision() == 7 &&
              game.match().state().ball == ps::Point{2, 5} &&
              game.match().state().to_move == ps::Player::One,
          "One undo should restore the position inside the rebound chain.");
  require(game.undo(7).ok() && game.revision() == 8 &&
              game.match().state().ball == ps::Point{1, 5},
          "Two undos should remove both edges and retain a new revision.");
  require_error(game.play_relay(4, "21"), ps::WebGameErrorCode::StaleRevision,
                "Undo must invalidate replies from the old timeline");
}

void relay_accepts_own_goals_and_blocked_terminal_rebounds() {
  ps::WebGameSession game(ps::Player::One, ps::WebRelayOpponent{});
  for (int y = 5; y >= 1; --y) {
    if (y % 2 == 1) {
      play_human_to(game, {4, y});
    } else {
      require(game.play_relay(game.revision(), "0").ok(),
              "Relay should move north as the second player.");
    }
  }
  const auto before = game.snapshot_json();
  require_error(game.play_relay(5, "00"), ps::WebGameErrorCode::InvalidRelayTurn,
                "No edge may follow a goal");
  require(game.snapshot_json() == before, "A terminal prefix must roll back.");
  require(game.play_relay(5, "0").ok() &&
              ps::winner(game.match().state()) == ps::Player::One,
          "Entering Relay's own goal should award the human the win.");
  require_error(game.play_relay(6, "0"), ps::WebGameErrorCode::TerminalGame,
                "Finished games reject further Relay turns");
  require(game.undo(6).ok() && !ps::is_terminal(game.match().state()),
          "Undo should reopen a contest game after an own goal.");

  ps::WebGameSession corner(ps::Player::Two, ps::WebRelayOpponent{});
  require(corner.play_relay(0, "7").ok(), "First northwest step.");
  play_human_to(corner, {2, 4});
  require(corner.play_relay(2, "7").ok(), "Second northwest step.");
  play_human_to(corner, {1, 2});
  const auto blocked = corner.play_relay(4, "7");
  require(blocked.ok() && blocked.move->extra_turn &&
              blocked.move->status_after == ps::Status::WonByTwo &&
              corner.match().legal_moves().empty(),
          "A terminal wall landing ends the turn even when marked as a rebound.");
}

}  // namespace

int run_web_game_session_tests() {
  struct TestCase {
    const char *name;
    void (*run)();
  };

  const std::vector<TestCase> tests{
      {"snapshot_is_a_complete_versioned_view_of_the_cpp_session",
       snapshot_is_a_complete_versioned_view_of_the_cpp_session},
      {"successful_human_move_advances_revision_and_replay",
       successful_human_move_advances_revision_and_replay},
      {"player_two_snapshot_assigns_the_bot_to_player_one",
       player_two_snapshot_assigns_the_bot_to_player_one},
      {"configured_bot_kind_is_used_and_serialized",
       configured_bot_kind_is_used_and_serialized},
      {"configured_alpha_beta_bot_is_used_serialized_and_measured",
       configured_alpha_beta_bot_is_used_serialized_and_measured},
      {"configured_jacek_bot_is_used_serialized_and_measured",
       configured_jacek_bot_is_used_serialized_and_measured},
      {"interrupted_jacek_search_does_not_claim_a_completed_root_score",
       interrupted_jacek_search_does_not_claim_a_completed_root_score},
      {"rank5_derived_runs_for_humans_on_both_sides_and_exports_diagnostics",
       rank5_derived_runs_for_humans_on_both_sides_and_exports_diagnostics},
      {"proven_root_can_complete_fewer_iterations_than_requested",
       proven_root_can_complete_fewer_iterations_than_requested},
      {"rebound_bot_turns_record_separate_searches",
       rebound_bot_turns_record_separate_searches},
      {"diagnostics_survive_snapshot_reads_and_export_losslessly",
       diagnostics_survive_snapshot_reads_and_export_losslessly},
      {"live_replay_truncation_round_trips_to_game_review_contract",
       live_replay_truncation_round_trips_to_game_review_contract},
      {"bot_factory_rejects_unknown_kinds", bot_factory_rejects_unknown_kinds},
      {"stale_revision_is_rejected_without_advancing_the_bot_rng",
       stale_revision_is_rejected_without_advancing_the_bot_rng},
      {"wrong_controller_is_rejected_without_mutation",
       wrong_controller_is_rejected_without_mutation},
      {"out_of_range_move_id_is_rejected_without_mutation",
       out_of_range_move_id_is_rejected_without_mutation},
      {"bot_command_uses_the_cpp_random_bot_and_returns_one_ply",
       bot_command_uses_the_cpp_random_bot_and_returns_one_ply},
      {"undo_rewinds_one_ply_per_revision_and_stops_at_the_start",
       undo_rewinds_one_ply_per_revision_and_stops_at_the_start},
      {"undo_removes_discarded_bot_diagnostics_and_reopens_terminal_games",
       undo_removes_discarded_bot_diagnostics_and_reopens_terminal_games},
      {"terminal_session_rejects_both_controller_commands",
       terminal_session_rejects_both_controller_commands},
      {"zero_length_bot_replay_is_immediately_truncated",
       zero_length_bot_replay_is_immediately_truncated},
      {"bot_replay_steps_one_ply_per_revision_and_truncates_at_limit",
       bot_replay_steps_one_ply_per_revision_and_truncates_at_limit},
      {"bounded_mcts_bot_replay_uses_the_selected_player_config",
       bounded_mcts_bot_replay_uses_the_selected_player_config},
      {"bot_replays_support_rank5_as_either_or_both_players",
       bot_replays_support_rank5_as_either_or_both_players},
      {"rank5_native_transcript_matches_the_shared_wasm_fixture",
       rank5_native_transcript_matches_the_shared_wasm_fixture},
      {"bot_replay_runs_to_a_terminal_untruncated_game",
       bot_replay_runs_to_a_terminal_untruncated_game},
      {"error_codes_have_stable_bridge_names", error_codes_have_stable_bridge_names},
      {"invalid_human_player_is_rejected", invalid_human_player_is_rejected},
      {"contest_sessions_restrict_opponents_and_preserve_standard_replays",
       contest_sessions_restrict_opponents_and_preserve_standard_replays},
      {"relay_turns_validate_before_commit_and_undo_by_edge",
       relay_turns_validate_before_commit_and_undo_by_edge},
      {"relay_accepts_own_goals_and_blocked_terminal_rebounds",
       relay_accepts_own_goals_and_blocked_terminal_rebounds},
  };

  int failures = 0;
  for (const TestCase &test : tests) {
    try {
      test.run();
      std::cout << "[PASS] " << test.name << "\n";
    } catch (const std::exception &error) {
      ++failures;
      std::cout << "[FAIL] " << test.name << ": " << error.what() << "\n";
    } catch (...) {
      ++failures;
      std::cout << "[FAIL] " << test.name << ": unknown error\n";
    }
  }

  std::cout << "\n" << (tests.size() - static_cast<std::size_t>(failures)) << "/"
            << tests.size() << " web game session tests passed.\n";
  return failures == 0 ? 0 : 1;
}

#ifdef PAPERSOCCER_STANDALONE_WEB_GAME_SESSION_TEST_MAIN
int main() { return run_web_game_session_tests(); }
#endif
