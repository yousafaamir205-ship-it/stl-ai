#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::random_distributions {

class RandomEngine {
public:
    explicit RandomEngine(std::uint64_t seed = 42) : engine_(seed) {}

    void seed(std::uint64_t new_seed) {
        engine_.seed(new_seed);
    }

    std::mt19937_64& engine() {
        return engine_;
    }

    double uniform(double low = 0.0, double high = 1.0) {
        if (low >= high) {
            throw std::invalid_argument("low must be less than high");
        }
        std::uniform_real_distribution<double> dist(low, high);
        return dist(engine_);
    }

    std::vector<double> uniform_vector(std::size_t count, double low = 0.0, double high = 1.0) {
        if (low >= high) {
            throw std::invalid_argument("low must be less than high");
        }
        std::uniform_real_distribution<double> dist(low, high);
        std::vector<double> out(count);
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = dist(engine_);
        }
        return out;
    }

    double normal(double mean = 0.0, double stddev = 1.0) {
        if (stddev <= 0.0) {
            throw std::invalid_argument("stddev must be positive");
        }
        std::normal_distribution<double> dist(mean, stddev);
        return dist(engine_);
    }

    double box_muller_normal(double mean = 0.0, double stddev = 1.0) {
        if (stddev <= 0.0) {
            throw std::invalid_argument("stddev must be positive");
        }
        std::uniform_real_distribution<double> dist(1e-12, 1.0);
        const double u1 = dist(engine_);
        const double u2 = dist(engine_);
        const double z0 = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
        return mean + stddev * z0;
    }

    std::vector<double> normal_vector(std::size_t count, double mean = 0.0, double stddev = 1.0) {
        if (stddev <= 0.0) {
            throw std::invalid_argument("stddev must be positive");
        }
        std::normal_distribution<double> dist(mean, stddev);
        std::vector<double> out(count);
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = dist(engine_);
        }
        return out;
    }

    bool bernoulli(double p = 0.5) {
        if (p < 0.0 || p > 1.0) {
            throw std::invalid_argument("Probability p must be in [0, 1]");
        }
        std::bernoulli_distribution dist(p);
        return dist(engine_);
    }

    std::size_t categorical(const std::vector<double>& weights) {
        if (weights.empty()) {
            throw std::invalid_argument("Weights must not be empty");
        }
        for (double w : weights) {
            if (w < 0.0) {
                throw std::invalid_argument("Weights must be non-negative");
            }
        }
        std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
        return dist(engine_);
    }

    std::vector<std::size_t> multinomial(const std::vector<double>& weights, std::size_t trials) {
        if (weights.empty()) {
            throw std::invalid_argument("Weights must not be empty");
        }
        std::vector<std::size_t> counts(weights.size(), 0);
        std::discrete_distribution<std::size_t> dist(weights.begin(), weights.end());
        for (std::size_t i = 0; i < trials; ++i) {
            ++counts[dist(engine_)];
        }
        return counts;
    }

    std::vector<double> dirichlet(const std::vector<double>& alpha) {
        if (alpha.empty()) {
            throw std::invalid_argument("Alpha vector must not be empty");
        }
        std::vector<double> samples(alpha.size());
        double sum = 0.0;
        for (std::size_t i = 0; i < alpha.size(); ++i) {
            if (alpha[i] <= 0.0) {
                throw std::invalid_argument("Dirichlet alpha parameters must be positive");
            }
            std::gamma_distribution<double> gamma_dist(alpha[i], 1.0);
            samples[i] = gamma_dist(engine_);
            sum += samples[i];
        }
        if (sum <= 0.0) {
            const double uniform_val = 1.0 / static_cast<double>(alpha.size());
            std::fill(samples.begin(), samples.end(), uniform_val);
            return samples;
        }
        for (double& v : samples) {
            v /= sum;
        }
        return samples;
    }

    std::vector<double> xavier_uniform(std::size_t count, std::size_t fan_in, std::size_t fan_out) {
        if (fan_in == 0 || fan_out == 0) {
            throw std::invalid_argument("fan_in and fan_out must be positive");
        }
        const double limit = std::sqrt(6.0 / static_cast<double>(fan_in + fan_out));
        return uniform_vector(count, -limit, limit);
    }

    std::vector<double> xavier_normal(std::size_t count, std::size_t fan_in, std::size_t fan_out) {
        if (fan_in == 0 || fan_out == 0) {
            throw std::invalid_argument("fan_in and fan_out must be positive");
        }
        const double stddev = std::sqrt(2.0 / static_cast<double>(fan_in + fan_out));
        return normal_vector(count, 0.0, stddev);
    }

    std::vector<double> he_uniform(std::size_t count, std::size_t fan_in) {
        if (fan_in == 0) {
            throw std::invalid_argument("fan_in must be positive");
        }
        const double limit = std::sqrt(6.0 / static_cast<double>(fan_in));
        return uniform_vector(count, -limit, limit);
    }

    std::vector<double> he_normal(std::size_t count, std::size_t fan_in) {
        if (fan_in == 0) {
            throw std::invalid_argument("fan_in must be positive");
        }
        const double stddev = std::sqrt(2.0 / static_cast<double>(fan_in));
        return normal_vector(count, 0.0, stddev);
    }

    std::vector<std::size_t> permutation(std::size_t n) {
        std::vector<std::size_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), engine_);
        return indices;
    }

    template <typename T>
    void shuffle(std::vector<T>& items) {
        std::shuffle(items.begin(), items.end(), engine_);
    }

private:
    std::mt19937_64 engine_;
};

}
