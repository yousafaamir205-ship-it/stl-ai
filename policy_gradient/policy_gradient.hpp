#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::policy_gradient {

struct TrajectoryStep {
    std::vector<double> state;
    std::size_t action = 0;
    double reward = 0.0;
};

struct A2CLoss {
    double actor_loss = 0.0;
    double critic_loss = 0.0;
};

class DenseMLP {
public:
    struct Layer {
        std::size_t in_dim = 0;
        std::size_t out_dim = 0;
        bool is_output = false;
        std::vector<double> weights;
        std::vector<double> biases;
        std::vector<double> grad_w;
        std::vector<double> grad_b;
        std::vector<double> last_input;
        std::vector<double> last_pre_act;
    };

    DenseMLP() = default;

    DenseMLP(const std::vector<std::size_t>& layer_sizes, std::uint64_t seed) {
        if (layer_sizes.size() < 2) {
            throw std::invalid_argument("DenseMLP requires at least 2 layer sizes");
        }
        for (std::size_t dim : layer_sizes) {
            if (dim == 0) {
                throw std::invalid_argument("DenseMLP layer sizes must be positive");
            }
        }
        std::mt19937_64 rng(seed);
        const std::size_t n = layer_sizes.size() - 1;
        layers_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            Layer& layer = layers_[i];
            layer.in_dim = layer_sizes[i];
            layer.out_dim = layer_sizes[i + 1];
            layer.is_output = (i + 1 == n);
            layer.weights.resize(layer.in_dim * layer.out_dim);
            layer.biases.assign(layer.out_dim, 0.0);
            layer.grad_w.assign(layer.in_dim * layer.out_dim, 0.0);
            layer.grad_b.assign(layer.out_dim, 0.0);
            const double scale = std::sqrt(2.0 / static_cast<double>(layer.in_dim + layer.out_dim));
            std::normal_distribution<double> dist(0.0, scale);
            for (double& w : layer.weights) {
                w = dist(rng);
            }
        }
    }

    std::vector<double> forward(const std::vector<double>& input) const {
        if (layers_.empty() || input.size() != layers_.front().in_dim) {
            throw std::invalid_argument("Input dimension mismatch");
        }
        std::vector<double> cur = input;
        for (const Layer& layer : layers_) {
            std::vector<double> next(layer.out_dim, 0.0);
            for (std::size_t o = 0; o < layer.out_dim; ++o) {
                double sum = layer.biases[o];
                const std::size_t row = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    sum += layer.weights[row + k] * cur[k];
                }
                next[o] = layer.is_output ? sum : std::tanh(sum);
            }
            cur = std::move(next);
        }
        return cur;
    }

    std::vector<double> forward_train(const std::vector<double>& input) {
        if (layers_.empty() || input.size() != layers_.front().in_dim) {
            throw std::invalid_argument("Input dimension mismatch");
        }
        std::vector<double> cur = input;
        for (Layer& layer : layers_) {
            layer.last_input = cur;
            layer.last_pre_act.resize(layer.out_dim);
            std::vector<double> next(layer.out_dim, 0.0);
            for (std::size_t o = 0; o < layer.out_dim; ++o) {
                double sum = layer.biases[o];
                const std::size_t row = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    sum += layer.weights[row + k] * cur[k];
                }
                layer.last_pre_act[o] = sum;
                next[o] = layer.is_output ? sum : std::tanh(sum);
            }
            cur = std::move(next);
        }
        return cur;
    }

    void zero_grad() {
        for (Layer& layer : layers_) {
            std::fill(layer.grad_w.begin(), layer.grad_w.end(), 0.0);
            std::fill(layer.grad_b.begin(), layer.grad_b.end(), 0.0);
        }
    }

    void backward_accumulate(const std::vector<double>& grad_output) {
        if (layers_.empty() || grad_output.size() != layers_.back().out_dim) {
            throw std::invalid_argument("Output gradient dimension mismatch");
        }
        std::vector<double> delta = grad_output;
        for (std::size_t idx = layers_.size(); idx-- > 0;) {
            Layer& layer = layers_[idx];
            std::vector<double> d_pre(layer.out_dim, 0.0);
            for (std::size_t o = 0; o < layer.out_dim; ++o) {
                double deriv = 1.0;
                if (!layer.is_output) {
                    const double t = std::tanh(layer.last_pre_act[o]);
                    deriv = 1.0 - t * t;
                }
                d_pre[o] = delta[o] * deriv;
                layer.grad_b[o] += d_pre[o];
                const std::size_t row = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    layer.grad_w[row + k] += d_pre[o] * layer.last_input[k];
                }
            }
            if (idx > 0) {
                std::vector<double> prev_delta(layer.in_dim, 0.0);
                for (std::size_t o = 0; o < layer.out_dim; ++o) {
                    const std::size_t row = o * layer.in_dim;
                    for (std::size_t k = 0; k < layer.in_dim; ++k) {
                        prev_delta[k] += layer.weights[row + k] * d_pre[o];
                    }
                }
                delta = std::move(prev_delta);
            }
        }
    }

    void step_sgd(double learning_rate, double grad_clip = 5.0) {
        double norm_sq = 0.0;
        for (const Layer& layer : layers_) {
            for (double g : layer.grad_w) {
                norm_sq += g * g;
            }
            for (double g : layer.grad_b) {
                norm_sq += g * g;
            }
        }
        const double norm = std::sqrt(norm_sq);
        const double scale = (grad_clip > 0.0 && norm > grad_clip) ? (grad_clip / norm) : 1.0;
        for (Layer& layer : layers_) {
            for (std::size_t i = 0; i < layer.weights.size(); ++i) {
                layer.weights[i] -= learning_rate * layer.grad_w[i] * scale;
            }
            for (std::size_t i = 0; i < layer.biases.size(); ++i) {
                layer.biases[i] -= learning_rate * layer.grad_b[i] * scale;
            }
        }
    }

private:
    std::vector<Layer> layers_;
};

inline std::vector<double> softmax(const std::vector<double>& logits) {
    if (logits.empty()) {
        throw std::invalid_argument("Logits vector must not be empty");
    }
    const double max_logit = *std::max_element(logits.begin(), logits.end());
    std::vector<double> probs(logits.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_logit);
        sum += probs[i];
    }
    for (double& p : probs) {
        p /= sum;
    }
    return probs;
}

inline std::vector<double> compute_rewards_to_go(const std::vector<TrajectoryStep>& trajectory,
                                                 double discount_factor,
                                                 double bootstrap_value = 0.0,
                                                 bool normalize = true) {
    if (trajectory.empty()) {
        throw std::invalid_argument("Trajectory must not be empty");
    }
    std::vector<double> returns(trajectory.size(), 0.0);
    double running = bootstrap_value;
    for (std::size_t i = trajectory.size(); i-- > 0;) {
        if (!std::isfinite(trajectory[i].reward)) {
            throw std::invalid_argument("Trajectory reward must be finite");
        }
        running = trajectory[i].reward + discount_factor * running;
        returns[i] = running;
    }
    if (normalize && returns.size() > 1) {
        const double mean = std::accumulate(returns.begin(), returns.end(), 0.0) /
                            static_cast<double>(returns.size());
        double var = 0.0;
        for (double r : returns) {
            const double diff = r - mean;
            var += diff * diff;
        }
        var /= static_cast<double>(returns.size());
        const double inv_std = 1.0 / std::sqrt(var + 1e-8);
        for (double& r : returns) {
            r = (r - mean) * inv_std;
        }
    }
    return returns;
}

class REINFORCEAgent {
public:
    REINFORCEAgent(std::size_t state_dim,
                   std::size_t action_dim,
                   const std::vector<std::size_t>& hidden_dims = {32},
                   double learning_rate = 0.01,
                   double discount_factor = 0.99,
                   bool normalize_returns = true,
                   double entropy_coef = 0.001,
                   std::uint64_t seed = 42)
        : state_dim_(state_dim),
          action_dim_(action_dim),
          learning_rate_(learning_rate),
          discount_factor_(discount_factor),
          normalize_returns_(normalize_returns),
          entropy_coef_(entropy_coef),
          rng_(seed) {
        if (state_dim_ == 0 || action_dim_ == 0) {
            throw std::invalid_argument("state_dim and action_dim must be positive");
        }
        if (learning_rate_ <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (discount_factor_ < 0.0 || discount_factor_ > 1.0) {
            throw std::invalid_argument("discount_factor must be in [0, 1]");
        }
        std::vector<std::size_t> sizes = {state_dim_};
        for (std::size_t h : hidden_dims) {
            if (h == 0) {
                throw std::invalid_argument("hidden layer dimensions must be positive");
            }
            sizes.push_back(h);
        }
        sizes.push_back(action_dim_);
        policy_net_ = DenseMLP(sizes, seed);
    }

    std::vector<double> action_probs(const std::vector<double>& state) const {
        return softmax(policy_net_.forward(state));
    }

    std::size_t select_action(const std::vector<double>& state) {
        const std::vector<double> probs = action_probs(state);
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());
        return dist(rng_);
    }

    std::size_t best_action(const std::vector<double>& state) const {
        const std::vector<double> probs = action_probs(state);
        return static_cast<std::size_t>(
            std::distance(probs.begin(), std::max_element(probs.begin(), probs.end())));
    }

    double update(const std::vector<TrajectoryStep>& trajectory) {
        const std::vector<double> returns =
            compute_rewards_to_go(trajectory, discount_factor_, 0.0, normalize_returns_);
        policy_net_.zero_grad();
        double total_loss = 0.0;
        const double inv_n = 1.0 / static_cast<double>(trajectory.size());

        for (std::size_t t = 0; t < trajectory.size(); ++t) {
            const TrajectoryStep& step = trajectory[t];
            if (step.state.size() != state_dim_) {
                throw std::invalid_argument("State dimension mismatch in trajectory");
            }
            if (step.action >= action_dim_) {
                throw std::out_of_range("Action index out of range in trajectory");
            }

            const std::vector<double> logits = policy_net_.forward_train(step.state);
            const std::vector<double> probs = softmax(logits);
            const double p_a = std::max(probs[step.action], 1e-12);
            const double adv = returns[t];

            double entropy = 0.0;
            for (double p : probs) {
                if (p > 1e-12) {
                    entropy -= p * std::log(p);
                }
            }
            total_loss += -adv * std::log(p_a) - entropy_coef_ * entropy;

            std::vector<double> grad_logits(action_dim_, 0.0);
            for (std::size_t a = 0; a < action_dim_; ++a) {
                const double indicator = (a == step.action) ? 1.0 : 0.0;
                const double grad_neg_log_p = probs[a] - indicator;
                const double log_p = std::log(std::max(probs[a], 1e-12));
                const double grad_neg_entropy = probs[a] * (log_p + entropy);
                grad_logits[a] = (adv * grad_neg_log_p + entropy_coef_ * grad_neg_entropy) * inv_n;
            }
            policy_net_.backward_accumulate(grad_logits);
        }

        policy_net_.step_sgd(learning_rate_);
        return total_loss * inv_n;
    }

private:
    std::size_t state_dim_;
    std::size_t action_dim_;
    double learning_rate_;
    double discount_factor_;
    bool normalize_returns_;
    double entropy_coef_;
    DenseMLP policy_net_;
    std::mt19937_64 rng_;
};

class A2CAgent {
public:
    A2CAgent(std::size_t state_dim,
             std::size_t action_dim,
             const std::vector<std::size_t>& hidden_dims = {32},
             double actor_lr = 0.005,
             double critic_lr = 0.01,
             double discount_factor = 0.99,
             double entropy_coef = 0.001,
             std::uint64_t seed = 42)
        : state_dim_(state_dim),
          action_dim_(action_dim),
          actor_lr_(actor_lr),
          critic_lr_(critic_lr),
          discount_factor_(discount_factor),
          entropy_coef_(entropy_coef),
          rng_(seed) {
        if (state_dim_ == 0 || action_dim_ == 0) {
            throw std::invalid_argument("state_dim and action_dim must be positive");
        }
        if (actor_lr_ <= 0.0 || critic_lr_ <= 0.0) {
            throw std::invalid_argument("actor_lr and critic_lr must be positive");
        }
        if (discount_factor_ < 0.0 || discount_factor_ > 1.0) {
            throw std::invalid_argument("discount_factor must be in [0, 1]");
        }
        std::vector<std::size_t> actor_sizes = {state_dim_};
        std::vector<std::size_t> critic_sizes = {state_dim_};
        for (std::size_t h : hidden_dims) {
            if (h == 0) {
                throw std::invalid_argument("hidden layer dimensions must be positive");
            }
            actor_sizes.push_back(h);
            critic_sizes.push_back(h);
        }
        actor_sizes.push_back(action_dim_);
        critic_sizes.push_back(1);
        actor_net_ = DenseMLP(actor_sizes, seed);
        critic_net_ = DenseMLP(critic_sizes, seed + 1);
    }

    std::vector<double> action_probs(const std::vector<double>& state) const {
        return softmax(actor_net_.forward(state));
    }

    double estimate_value(const std::vector<double>& state) const {
        return critic_net_.forward(state)[0];
    }

    std::size_t select_action(const std::vector<double>& state) {
        const std::vector<double> probs = action_probs(state);
        std::discrete_distribution<std::size_t> dist(probs.begin(), probs.end());
        return dist(rng_);
    }

    std::size_t best_action(const std::vector<double>& state) const {
        const std::vector<double> probs = action_probs(state);
        return static_cast<std::size_t>(
            std::distance(probs.begin(), std::max_element(probs.begin(), probs.end())));
    }

    A2CLoss update(const std::vector<TrajectoryStep>& trajectory,
                   const std::vector<double>& next_state = {},
                   bool done = true) {
        double bootstrap = 0.0;
        if (!done) {
            if (next_state.size() != state_dim_) {
                throw std::invalid_argument("next_state dimension mismatch for non-terminal bootstrap");
            }
            bootstrap = estimate_value(next_state);
        }
        const std::vector<double> returns =
            compute_rewards_to_go(trajectory, discount_factor_, bootstrap, false);

        actor_net_.zero_grad();
        critic_net_.zero_grad();
        double total_actor_loss = 0.0;
        double total_critic_loss = 0.0;
        const double inv_n = 1.0 / static_cast<double>(trajectory.size());

        std::vector<double> advantages(trajectory.size(), 0.0);
        for (std::size_t t = 0; t < trajectory.size(); ++t) {
            const TrajectoryStep& step = trajectory[t];
            if (step.state.size() != state_dim_) {
                throw std::invalid_argument("State dimension mismatch in trajectory");
            }
            if (step.action >= action_dim_) {
                throw std::out_of_range("Action index out of range in trajectory");
            }
            const double val = critic_net_.forward_train(step.state)[0];
            const double adv = returns[t] - val;
            advantages[t] = adv;
            total_critic_loss += 0.5 * adv * adv;
            critic_net_.backward_accumulate({(val - returns[t]) * inv_n});
        }

        for (std::size_t t = 0; t < trajectory.size(); ++t) {
            const TrajectoryStep& step = trajectory[t];
            const std::vector<double> probs = softmax(actor_net_.forward_train(step.state));
            const double p_a = std::max(probs[step.action], 1e-12);
            const double adv = advantages[t];

            double entropy = 0.0;
            for (double p : probs) {
                if (p > 1e-12) {
                    entropy -= p * std::log(p);
                }
            }
            total_actor_loss += -adv * std::log(p_a) - entropy_coef_ * entropy;

            std::vector<double> grad_logits(action_dim_, 0.0);
            for (std::size_t a = 0; a < action_dim_; ++a) {
                const double indicator = (a == step.action) ? 1.0 : 0.0;
                const double grad_neg_log_p = probs[a] - indicator;
                const double log_p = std::log(std::max(probs[a], 1e-12));
                const double grad_neg_entropy = probs[a] * (log_p + entropy);
                grad_logits[a] = (adv * grad_neg_log_p + entropy_coef_ * grad_neg_entropy) * inv_n;
            }
            actor_net_.backward_accumulate(grad_logits);
        }

        critic_net_.step_sgd(critic_lr_);
        actor_net_.step_sgd(actor_lr_);
        return {total_actor_loss * inv_n, total_critic_loss * inv_n};
    }

private:
    std::size_t state_dim_;
    std::size_t action_dim_;
    double actor_lr_;
    double critic_lr_;
    double discount_factor_;
    double entropy_coef_;
    DenseMLP actor_net_;
    DenseMLP critic_net_;
    std::mt19937_64 rng_;
};

}
