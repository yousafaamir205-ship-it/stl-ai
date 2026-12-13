#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::multi_armed_bandit {

class BanditBase {
public:
    explicit BanditBase(std::size_t num_arms)
        : num_arms_(num_arms),
          counts_(num_arms, 0),
          values_(num_arms, 0.0),
          total_pulls_(0),
          cumulative_reward_(0.0) {
        if (num_arms_ == 0) {
            throw std::invalid_argument("num_arms must be positive");
        }
    }

    virtual ~BanditBase() = default;

    virtual std::size_t select_arm() = 0;

    virtual void update(std::size_t arm, double reward) {
        validate_arm(arm);
        if (!std::isfinite(reward)) {
            throw std::invalid_argument("reward must be finite");
        }
        ++total_pulls_;
        ++counts_[arm];
        cumulative_reward_ += reward;
        const double step_size = 1.0 / static_cast<double>(counts_[arm]);
        values_[arm] += step_size * (reward - values_[arm]);
    }

    virtual void reset() {
        std::fill(counts_.begin(), counts_.end(), 0);
        std::fill(values_.begin(), values_.end(), 0.0);
        total_pulls_ = 0;
        cumulative_reward_ = 0.0;
    }

    virtual std::size_t best_arm() const {
        return static_cast<std::size_t>(
            std::distance(values_.begin(), std::max_element(values_.begin(), values_.end())));
    }

    double empirical_regret(double optimal_expected_reward) const {
        if (!std::isfinite(optimal_expected_reward)) {
            throw std::invalid_argument("optimal_expected_reward must be finite");
        }
        return static_cast<double>(total_pulls_) * optimal_expected_reward - cumulative_reward_;
    }

    std::size_t num_arms() const noexcept { return num_arms_; }
    std::size_t total_pulls() const noexcept { return total_pulls_; }
    double cumulative_reward() const noexcept { return cumulative_reward_; }
    const std::vector<std::size_t>& counts() const noexcept { return counts_; }
    const std::vector<double>& values() const noexcept { return values_; }

protected:
    std::size_t num_arms_;
    std::vector<std::size_t> counts_;
    std::vector<double> values_;
    std::size_t total_pulls_;
    double cumulative_reward_;

    void validate_arm(std::size_t arm) const {
        if (arm >= num_arms_) {
            throw std::out_of_range("Arm index out of range");
        }
    }
};

class EpsilonGreedyBandit : public BanditBase {
public:
    EpsilonGreedyBandit(std::size_t num_arms,
                        double epsilon = 0.1,
                        double epsilon_min = 0.0,
                        double epsilon_decay = 1.0,
                        std::uint64_t seed = 42)
        : BanditBase(num_arms),
          epsilon_(epsilon),
          epsilon_min_(epsilon_min),
          epsilon_decay_(epsilon_decay),
          initial_epsilon_(epsilon),
          rng_(seed) {
        if (epsilon_min_ < 0.0 || epsilon_ < epsilon_min_ || epsilon_ > 1.0) {
            throw std::invalid_argument("epsilon must satisfy 0 <= epsilon_min <= epsilon <= 1");
        }
        if (epsilon_decay_ <= 0.0 || epsilon_decay_ > 1.0) {
            throw std::invalid_argument("epsilon_decay must be in (0, 1]");
        }
    }

    std::size_t select_arm() override {
        std::uniform_real_distribution<double> prob(0.0, 1.0);
        if (prob(rng_) < epsilon_) {
            std::uniform_int_distribution<std::size_t> arm_dist(0, num_arms_ - 1);
            return arm_dist(rng_);
        }
        return best_arm();
    }

    void update(std::size_t arm, double reward) override {
        BanditBase::update(arm, reward);
        epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
    }

    void reset() override {
        BanditBase::reset();
        epsilon_ = initial_epsilon_;
    }

    double epsilon() const noexcept { return epsilon_; }

private:
    double epsilon_;
    double epsilon_min_;
    double epsilon_decay_;
    double initial_epsilon_;
    std::mt19937_64 rng_;
};

class UCB1Bandit : public BanditBase {
public:
    explicit UCB1Bandit(std::size_t num_arms, double exploration_c = 1.4142135623730951)
        : BanditBase(num_arms), exploration_c_(exploration_c) {
        if (!std::isfinite(exploration_c_) || exploration_c_ < 0.0) {
            throw std::invalid_argument("exploration_c must be finite and non-negative");
        }
    }

    std::size_t select_arm() override {
        for (std::size_t a = 0; a < num_arms_; ++a) {
            if (counts_[a] == 0) {
                return a;
            }
        }
        const double log_total = std::log(static_cast<double>(total_pulls_));
        std::size_t chosen = 0;
        double best_ucb = -1.0;
        for (std::size_t a = 0; a < num_arms_; ++a) {
            const double bonus = exploration_c_ *
                                 std::sqrt(log_total / static_cast<double>(counts_[a]));
            const double ucb = values_[a] + bonus;
            if (a == 0 || ucb > best_ucb) {
                best_ucb = ucb;
                chosen = a;
            }
        }
        return chosen;
    }

    double exploration_c() const noexcept { return exploration_c_; }

private:
    double exploration_c_;
};

class ThompsonSamplingBandit : public BanditBase {
public:
    ThompsonSamplingBandit(std::size_t num_arms,
                           double alpha_prior = 1.0,
                           double beta_prior = 1.0,
                           std::uint64_t seed = 42)
        : BanditBase(num_arms),
          alpha_prior_(alpha_prior),
          beta_prior_(beta_prior),
          alphas_(num_arms, alpha_prior),
          betas_(num_arms, beta_prior),
          rng_(seed) {
        if (!std::isfinite(alpha_prior_) || alpha_prior_ <= 0.0 ||
            !std::isfinite(beta_prior_) || beta_prior_ <= 0.0) {
            throw std::invalid_argument("Beta priors alpha and beta must be positive");
        }
        update_posterior_means();
    }

    std::size_t select_arm() override {
        std::size_t chosen = 0;
        double best_sample = -1.0;
        for (std::size_t a = 0; a < num_arms_; ++a) {
            const double sample = sample_beta(alphas_[a], betas_[a]);
            if (a == 0 || sample > best_sample) {
                best_sample = sample;
                chosen = a;
            }
        }
        return chosen;
    }

    void update(std::size_t arm, double reward) override {
        validate_arm(arm);
        if (!std::isfinite(reward) || reward < 0.0 || reward > 1.0) {
            throw std::invalid_argument("ThompsonSamplingBandit requires reward in [0, 1]");
        }
        ++total_pulls_;
        ++counts_[arm];
        cumulative_reward_ += reward;
        alphas_[arm] += reward;
        betas_[arm] += (1.0 - reward);
        values_[arm] = alphas_[arm] / (alphas_[arm] + betas_[arm]);
    }

    void reset() override {
        BanditBase::reset();
        std::fill(alphas_.begin(), alphas_.end(), alpha_prior_);
        std::fill(betas_.begin(), betas_.end(), beta_prior_);
        update_posterior_means();
    }

    const std::vector<double>& alphas() const noexcept { return alphas_; }
    const std::vector<double>& betas() const noexcept { return betas_; }

private:
    double alpha_prior_;
    double beta_prior_;
    std::vector<double> alphas_;
    std::vector<double> betas_;
    std::mt19937_64 rng_;

    double sample_beta(double alpha, double beta) {
        std::gamma_distribution<double> gamma_a(alpha, 1.0);
        std::gamma_distribution<double> gamma_b(beta, 1.0);
        const double x = gamma_a(rng_);
        const double y = gamma_b(rng_);
        const double sum = x + y;
        if (sum <= 0.0) {
            return alpha / (alpha + beta);
        }
        return x / sum;
    }

    void update_posterior_means() {
        for (std::size_t a = 0; a < num_arms_; ++a) {
            values_[a] = alphas_[a] / (alphas_[a] + betas_[a]);
        }
    }
};

class SoftmaxBoltzmannBandit : public BanditBase {
public:
    SoftmaxBoltzmannBandit(std::size_t num_arms,
                           double temperature = 1.0,
                           double min_temperature = 0.01,
                           double temp_decay = 1.0,
                           std::uint64_t seed = 42)
        : BanditBase(num_arms),
          temperature_(temperature),
          min_temperature_(min_temperature),
          temp_decay_(temp_decay),
          initial_temperature_(temperature),
          rng_(seed) {
        if (!std::isfinite(temperature_) || !std::isfinite(min_temperature_) ||
            min_temperature_ <= 0.0 || temperature_ < min_temperature_) {
            throw std::invalid_argument("Temperatures must satisfy 0 < min_temperature <= temperature");
        }
        if (temp_decay_ <= 0.0 || temp_decay_ > 1.0) {
            throw std::invalid_argument("temp_decay must be in (0, 1]");
        }
    }

    std::vector<double> action_probabilities() const {
        std::vector<double> scaled(num_arms_);
        double max_val = values_[0] / temperature_;
        for (std::size_t a = 0; a < num_arms_; ++a) {
            scaled[a] = values_[a] / temperature_;
            if (scaled[a] > max_val) {
                max_val = scaled[a];
            }
        }
        std::vector<double> probs(num_arms_);
        double sum = 0.0;
        for (std::size_t a = 0; a < num_arms_; ++a) {
            probs[a] = std::exp(scaled[a] - max_val);
            sum += probs[a];
        }
        for (double& p : probs) {
            p /= sum;
        }
        return probs;
    }

    std::size_t select_arm() override {
        const std::vector<double> probs = action_probabilities();
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());
        return dist(rng_);
    }

    void update(std::size_t arm, double reward) override {
        BanditBase::update(arm, reward);
        temperature_ = std::max(min_temperature_, temperature_ * temp_decay_);
    }

    void reset() override {
        BanditBase::reset();
        temperature_ = initial_temperature_;
    }

    double temperature() const noexcept { return temperature_; }

private:
    double temperature_;
    double min_temperature_;
    double temp_decay_;
    double initial_temperature_;
    std::mt19937_64 rng_;
};

}
