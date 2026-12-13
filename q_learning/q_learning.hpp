#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai::q_learning {

class TabularAgentBase {
public:
    TabularAgentBase(std::size_t num_states,
                     std::size_t num_actions,
                     double learning_rate = 0.1,
                     double discount_factor = 0.99,
                     double epsilon = 1.0,
                     double epsilon_min = 0.01,
                     double epsilon_decay = 0.995,
                     std::uint64_t seed = 42)
        : num_states_(num_states),
          num_actions_(num_actions),
          learning_rate_(learning_rate),
          discount_factor_(discount_factor),
          epsilon_(epsilon),
          epsilon_min_(epsilon_min),
          epsilon_decay_(epsilon_decay),
          q_table_(num_states * num_actions, 0.0),
          rng_(seed) {
        if (num_states_ == 0 || num_actions_ == 0) {
            throw std::invalid_argument("num_states and num_actions must be positive");
        }
        if (learning_rate_ <= 0.0 || learning_rate_ > 1.0) {
            throw std::invalid_argument("learning_rate must be in (0, 1]");
        }
        if (discount_factor_ < 0.0 || discount_factor_ > 1.0) {
            throw std::invalid_argument("discount_factor must be in [0, 1]");
        }
        if (epsilon_min_ < 0.0 || epsilon_ < epsilon_min_ || epsilon_ > 1.0) {
            throw std::invalid_argument("epsilon values must satisfy 0 <= epsilon_min <= epsilon <= 1");
        }
        if (epsilon_decay_ <= 0.0 || epsilon_decay_ > 1.0) {
            throw std::invalid_argument("epsilon_decay must be in (0, 1]");
        }
    }

    virtual ~TabularAgentBase() = default;

    std::size_t select_action(std::size_t state) {
        validate_state(state);
        std::uniform_real_distribution<double> prob_dist(0.0, 1.0);
        if (prob_dist(rng_) < epsilon_) {
            std::uniform_int_distribution<std::size_t> act_dist(0, num_actions_ - 1);
            return act_dist(rng_);
        }
        return best_action(state);
    }

    std::size_t best_action(std::size_t state) const {
        validate_state(state);
        const std::size_t base = state * num_actions_;
        std::size_t best_act = 0;
        double best_val = q_table_[base];
        for (std::size_t a = 1; a < num_actions_; ++a) {
            if (q_table_[base + a] > best_val) {
                best_val = q_table_[base + a];
                best_act = a;
            }
        }
        return best_act;
    }

    double max_q(std::size_t state) const {
        validate_state(state);
        const std::size_t base = state * num_actions_;
        double best_val = q_table_[base];
        for (std::size_t a = 1; a < num_actions_; ++a) {
            if (q_table_[base + a] > best_val) {
                best_val = q_table_[base + a];
            }
        }
        return best_val;
    }

    void decay_epsilon() noexcept {
        epsilon_ = std::max(epsilon_min_, epsilon_ * epsilon_decay_);
    }

    double q_value(std::size_t state, std::size_t action) const {
        validate_state_action(state, action);
        return q_table_[state * num_actions_ + action];
    }

    void set_q_value(std::size_t state, std::size_t action, double value) {
        validate_state_action(state, action);
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Q-value must be finite");
        }
        q_table_[state * num_actions_ + action] = value;
    }

    void reset_table(double initial_value = 0.0) {
        if (!std::isfinite(initial_value)) {
            throw std::invalid_argument("initial_value must be finite");
        }
        std::fill(q_table_.begin(), q_table_.end(), initial_value);
    }

    void save_table(const std::string& filepath) const {
        std::ofstream out(filepath, std::ios::binary);
        if (!out) {
            throw std::runtime_error("Failed to open file for saving Q-table");
        }
        const std::uint64_t magic = 0x5154424C30303031ULL;
        const std::uint64_t ns = static_cast<std::uint64_t>(num_states_);
        const std::uint64_t na = static_cast<std::uint64_t>(num_actions_);
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        out.write(reinterpret_cast<const char*>(&ns), sizeof(ns));
        out.write(reinterpret_cast<const char*>(&na), sizeof(na));
        out.write(reinterpret_cast<const char*>(q_table_.data()),
                  static_cast<std::streamsize>(q_table_.size() * sizeof(double)));
        if (!out) {
            throw std::runtime_error("Error writing Q-table to file");
        }
    }

    void load_table(const std::string& filepath) {
        std::ifstream in(filepath, std::ios::binary);
        if (!in) {
            throw std::runtime_error("Failed to open file for loading Q-table");
        }
        std::uint64_t magic = 0;
        std::uint64_t ns = 0;
        std::uint64_t na = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&ns), sizeof(ns));
        in.read(reinterpret_cast<char*>(&na), sizeof(na));
        if (!in || magic != 0x5154424C30303031ULL) {
            throw std::runtime_error("Invalid Q-table file format");
        }
        if (ns != num_states_ || na != num_actions_) {
            throw std::invalid_argument("Loaded Q-table dimensions do not match agent");
        }
        in.read(reinterpret_cast<char*>(q_table_.data()),
                static_cast<std::streamsize>(q_table_.size() * sizeof(double)));
        if (!in) {
            throw std::runtime_error("Error reading Q-table data from file");
        }
    }

    std::size_t num_states() const noexcept { return num_states_; }
    std::size_t num_actions() const noexcept { return num_actions_; }
    double learning_rate() const noexcept { return learning_rate_; }
    double discount_factor() const noexcept { return discount_factor_; }
    double epsilon() const noexcept { return epsilon_; }
    double epsilon_min() const noexcept { return epsilon_min_; }
    double epsilon_decay() const noexcept { return epsilon_decay_; }

    void set_epsilon(double epsilon) {
        if (epsilon < epsilon_min_ || epsilon > 1.0) {
            throw std::invalid_argument("epsilon must be in [epsilon_min, 1]");
        }
        epsilon_ = epsilon;
    }

    const std::vector<double>& q_table() const noexcept { return q_table_; }

protected:
    std::size_t num_states_;
    std::size_t num_actions_;
    double learning_rate_;
    double discount_factor_;
    double epsilon_;
    double epsilon_min_;
    double epsilon_decay_;
    std::vector<double> q_table_;
    std::mt19937_64 rng_;

    void validate_state(std::size_t state) const {
        if (state >= num_states_) {
            throw std::out_of_range("State index out of range");
        }
    }

    void validate_state_action(std::size_t state, std::size_t action) const {
        validate_state(state);
        if (action >= num_actions_) {
            throw std::out_of_range("Action index out of range");
        }
    }
};

class QLearningAgent : public TabularAgentBase {
public:
    using TabularAgentBase::TabularAgentBase;

    double update(std::size_t state,
                  std::size_t action,
                  double reward,
                  std::size_t next_state,
                  bool done) {
        validate_state_action(state, action);
        validate_state(next_state);
        if (!std::isfinite(reward)) {
            throw std::invalid_argument("reward must be finite");
        }
        const std::size_t idx = state * num_actions_ + action;
        const double target = done ? reward : reward + discount_factor_ * max_q(next_state);
        const double td_error = target - q_table_[idx];
        q_table_[idx] += learning_rate_ * td_error;
        return td_error;
    }
};

class SARSAAgent : public TabularAgentBase {
public:
    using TabularAgentBase::TabularAgentBase;

    double update(std::size_t state,
                  std::size_t action,
                  double reward,
                  std::size_t next_state,
                  std::size_t next_action,
                  bool done) {
        validate_state_action(state, action);
        validate_state_action(next_state, next_action);
        if (!std::isfinite(reward)) {
            throw std::invalid_argument("reward must be finite");
        }
        const std::size_t idx = state * num_actions_ + action;
        const double next_q = done ? 0.0 : q_table_[next_state * num_actions_ + next_action];
        const double target = reward + discount_factor_ * next_q;
        const double td_error = target - q_table_[idx];
        q_table_[idx] += learning_rate_ * td_error;
        return td_error;
    }
};

}
