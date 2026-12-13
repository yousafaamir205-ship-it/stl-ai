#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::text_generation_sampler {

class TextGenerationSampler {
public:
    explicit TextGenerationSampler(std::uint64_t seed = 42) : rng_(seed) {}

    void seed(std::uint64_t new_seed) {
        rng_.seed(new_seed);
    }

    static std::size_t greedy_sample(const std::vector<double>& logits) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        return static_cast<std::size_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    static std::vector<double> temperature_scale(const std::vector<double>& logits, double temperature) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        if (temperature <= 0.0) {
            throw std::invalid_argument("temperature must be positive");
        }
        std::vector<double> scaled(logits.size());
        for (std::size_t i = 0; i < logits.size(); ++i) {
            scaled[i] = logits[i] / temperature;
        }
        return scaled;
    }

    static std::vector<double> apply_repetition_penalty(const std::vector<double>& logits,
                                                        const std::vector<std::size_t>& generated_ids,
                                                        double penalty = 1.2) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        if (penalty <= 0.0) {
            throw std::invalid_argument("repetition penalty must be positive");
        }
        std::vector<double> out = logits;
        std::vector<bool> seen(logits.size(), false);
        for (std::size_t id : generated_ids) {
            if (id < logits.size() && !seen[id]) {
                seen[id] = true;
                if (out[id] > 0.0) {
                    out[id] /= penalty;
                } else {
                    out[id] *= penalty;
                }
            }
        }
        return out;
    }

    static std::vector<double> softmax(const std::vector<double>& logits) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        double max_val = -std::numeric_limits<double>::infinity();
        for (double v : logits) {
            if (v > max_val) max_val = v;
        }
        std::vector<double> probs(logits.size(), 0.0);
        double sum_exp = 0.0;
        for (std::size_t i = 0; i < logits.size(); ++i) {
            if (logits[i] <= -1e15) {
                probs[i] = 0.0;
            } else {
                const double e = std::exp(logits[i] - max_val);
                probs[i] = e;
                sum_exp += e;
            }
        }
        if (sum_exp > 0.0) {
            for (double& p : probs) p /= sum_exp;
        }
        return probs;
    }

    static std::vector<double> top_k_filter(const std::vector<double>& logits, std::size_t k) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        if (k == 0 || k >= logits.size()) {
            return logits;
        }
        std::vector<double> sorted_vals = logits;
        std::nth_element(sorted_vals.begin(),
                         sorted_vals.begin() + static_cast<std::ptrdiff_t>(k - 1),
                         sorted_vals.end(),
                         std::greater<double>());
        const double threshold = sorted_vals[k - 1];
        std::vector<double> filtered(logits.size());
        for (std::size_t i = 0; i < logits.size(); ++i) {
            filtered[i] = (logits[i] >= threshold) ? logits[i] : -1e18;
        }
        return filtered;
    }

    static std::vector<double> top_p_nucleus_filter(const std::vector<double>& logits, double top_p) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        if (top_p <= 0.0 || top_p > 1.0) {
            throw std::invalid_argument("top_p must be in (0, 1]");
        }
        if (top_p >= 1.0) {
            return logits;
        }
        auto probs = softmax(logits);
        std::vector<std::size_t> indices(logits.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
            return probs[a] > probs[b];
        });

        std::vector<double> filtered(logits.size(), -1e18);
        double cumulative = 0.0;
        for (std::size_t idx : indices) {
            filtered[idx] = logits[idx];
            cumulative += probs[idx];
            if (cumulative >= top_p) {
                break;
            }
        }
        return filtered;
    }

    std::size_t sample_from_logits(const std::vector<double>& logits,
                                   double temperature = 1.0,
                                   std::size_t top_k = 0,
                                   double top_p = 1.0,
                                   const std::vector<std::size_t>& history = {},
                                   double repetition_penalty = 1.0) {
        if (logits.empty()) {
            throw std::invalid_argument("logits must not be empty");
        }
        if (temperature == 0.0) {
            auto penalized = (repetition_penalty != 1.0 && !history.empty())
                ? apply_repetition_penalty(logits, history, repetition_penalty)
                : logits;
            return greedy_sample(penalized);
        }
        std::vector<double> working = logits;
        if (repetition_penalty != 1.0 && !history.empty()) {
            working = apply_repetition_penalty(working, history, repetition_penalty);
        }
        working = temperature_scale(working, temperature);
        if (top_k > 0) {
            working = top_k_filter(working, top_k);
        }
        if (top_p < 1.0) {
            working = top_p_nucleus_filter(working, top_p);
        }
        auto probs = softmax(working);
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());
        return dist(rng_);
    }

private:
    std::mt19937_64 rng_;
};

}
