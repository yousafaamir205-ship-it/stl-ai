#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::beam_search {

struct BeamHypothesis {
    std::vector<int> tokens;
    double raw_score;
    double normalized_score;
    bool finished;
};

class BeamSearch {
public:
    using StepLogProbFn = std::function<std::vector<std::pair<int, double>>(const std::vector<int>&)>;

    BeamSearch(std::size_t beam_width = 4,
               std::size_t max_length = 64,
               int eos_token_id = 2,
               double length_penalty = 1.0)
        : beam_width_(beam_width),
          max_length_(max_length),
          eos_token_id_(eos_token_id),
          length_penalty_(length_penalty) {
        if (beam_width_ == 0 || max_length_ == 0) {
            throw std::invalid_argument("beam_width and max_length must be positive");
        }
    }

    std::vector<BeamHypothesis> search(const std::vector<int>& initial_tokens,
                                       const StepLogProbFn& next_token_logprobs,
                                       std::size_t top_k = 0) const {
        if (initial_tokens.empty()) {
            throw std::invalid_argument("initial_tokens must not be empty");
        }
        if (!next_token_logprobs) {
            throw std::invalid_argument("next_token_logprobs callback must be valid");
        }

        const std::size_t return_count = (top_k == 0) ? beam_width_ : std::min(top_k, beam_width_);
        std::vector<BeamHypothesis> active;
        active.push_back({initial_tokens, 0.0, 0.0, false});
        std::vector<BeamHypothesis> completed;

        for (std::size_t step = 0; step < max_length_; ++step) {
            if (active.empty()) {
                break;
            }
            std::vector<BeamHypothesis> candidates;
            for (const auto& hyp : active) {
                auto next_scores = next_token_logprobs(hyp.tokens);
                for (const auto& pair : next_scores) {
                    const int tok = pair.first;
                    const double logp = pair.second;
                    std::vector<int> next_tokens = hyp.tokens;
                    next_tokens.push_back(tok);
                    const double raw = hyp.raw_score + logp;
                    const double norm = normalize_score(raw, next_tokens.size());
                    const bool is_eos = (tok == eos_token_id_);
                    if (is_eos) {
                        completed.push_back({std::move(next_tokens), raw, norm, true});
                    } else {
                        candidates.push_back({std::move(next_tokens), raw, norm, false});
                    }
                }
            }
            if (candidates.empty()) {
                break;
            }
            std::sort(candidates.begin(), candidates.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) {
                return a.normalized_score > b.normalized_score;
            });
            if (candidates.size() > beam_width_) {
                candidates.resize(beam_width_);
            }
            active = std::move(candidates);
            if (completed.size() >= beam_width_) {
                std::sort(completed.begin(), completed.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) {
                    return a.normalized_score > b.normalized_score;
                });
                if (completed[beam_width_ - 1].normalized_score >= active[0].normalized_score) {
                    break;
                }
            }
        }

        std::vector<BeamHypothesis> all_results;
        all_results.reserve(completed.size() + active.size());
        for (auto& h : completed) all_results.push_back(std::move(h));
        for (auto& h : active) all_results.push_back(std::move(h));
        std::sort(all_results.begin(), all_results.end(), [](const BeamHypothesis& a, const BeamHypothesis& b) {
            return a.normalized_score > b.normalized_score;
        });
        if (all_results.size() > return_count) {
            all_results.resize(return_count);
        }
        return all_results;
    }

private:
    double normalize_score(double raw_score, std::size_t length) const {
        if (length_penalty_ == 0.0) {
            return raw_score;
        }
        const double denom = std::pow(static_cast<double>(length), length_penalty_);
        return raw_score / denom;
    }

    std::size_t beam_width_;
    std::size_t max_length_;
    int eos_token_id_;
    double length_penalty_;
};

}
