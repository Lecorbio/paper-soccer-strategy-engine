#include "papersoccer/game_review.hpp"

#include <stdexcept>
#include <utility>

#include "../../bots/rank5_derived/complete_turn_search_internal.hpp"
#include "papersoccer/rules.hpp"

namespace papersoccer {
namespace {

void validate_analysis_config(const CompleteTurnAnalysisConfig &config) {
  if (config.max_turn_depth == 0 ||
      config.max_turn_depth > CompleteTurnAnalysisConfig::maximum_turn_depth ||
      config.max_nodes == 0 || config.transposition_table_entries < 2 ||
      config.evaluation_table_entries < 2) {
    throw std::invalid_argument("invalid complete-turn analysis configuration");
  }
}

}  // namespace

CompleteTurnAnalyzer::CompleteTurnAnalyzer(CompleteTurnAnalysisConfig config)
    : config_(config) {
  validate_analysis_config(config_);
}

const CompleteTurnAnalysisConfig &CompleteTurnAnalyzer::config() const
    noexcept {
  return config_;
}

CompleteTurnAnalysis CompleteTurnAnalyzer::analyze(
    const GameState &state) const {
  detail::CompleteTurnSearchResult result =
      detail::run_complete_turn_search(state, config_);
  return CompleteTurnAnalysis{std::move(result.action),
                              result.stats.root_score,
                              std::move(result.stats)};
}

}  // namespace papersoccer
