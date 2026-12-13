#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::dqn_agent {

enum class Activation {
    ReLU,
    Tanh,
    Sigmoid,
    Linear
};

struct Transition {
    std::vector<double> state;
    std::size_t action = 0;
    double reward = 0.0;
    std::vector<double> next_state;
    bool done = false;
};

struct DQNConfig {
    std::size_t state_dim = 4;
    std::size_t action_dim = 2;
    std::vector<std::size_t> hidden_dims = {64, 64};
    Activation hidden_activation = Activation::ReLU;
    double learning_rate = 0.001;
    double discount_factor = 0.99;
    double epsilon = 1.0;
    double epsilon_min = 0.01;
    double epsilon_decay = 0.995;
    double tau = 0.005;
    double grad_clip = 10.0;
    std::uint64_t seed = 42;
};

class MLP {
public:
    struct Layer {
        std::size_t in_dim = 0;
        std::size_t out_dim = 0;
        Activation activation = Activation::ReLU;
        std::vector<double> weights;
        std::vector<double> biases;
        std::vector<double> grad_w;
        std::vector<double> grad_b;
        std::vector<double> last_input;
        std::vector<double> last_pre_act;
    };

    MLP() = default;

    MLP(const std::vector<std::size_t>& layer_sizes,
        Activation hidden_activation = Activation::ReLU,
        Activation output_activation = Activation::Linear,
        std::uint64_t seed = 42) {
        if (layer_sizes.size() < 2) {
            throw std::invalid_argument("MLP requires at least input and output dimensions");
        }
        for (std::size_t dim : layer_sizes) {
            if (dim == 0) {
                throw std::invalid_argument("MLP layer dimensions must be positive");
            }
        }
        std::mt19937_64 rng(seed);
        const std::size_t num_layers = layer_sizes.size() - 1;
        layers_.resize(num_layers);
        for (std::size_t i = 0; i < num_layers; ++i) {
            Layer& layer = layers_[i];
            layer.in_dim = layer_sizes[i];
            layer.out_dim = layer_sizes[i + 1];
            layer.activation = (i + 1 == num_layers) ? output_activation : hidden_activation;
            layer.weights.resize(layer.in_dim * layer.out_dim);
            layer.biases.assign(layer.out_dim, 0.0);
            layer.grad_w.assign(layer.in_dim * layer.out_dim, 0.0);
            layer.grad_b.assign(layer.out_dim, 0.0);
            const double scale = (layer.activation == Activation::ReLU)
                                     ? std::sqrt(2.0 / static_cast<double>(layer.in_dim))
                                     : std::sqrt(2.0 / static_cast<double>(layer.in_dim + layer.out_dim));
            std::normal_distribution<double> dist(0.0, scale);
            for (double& w : layer.weights) {
                w = dist(rng);
            }
        }
    }

    std::vector<double> forward(const std::vector<double>& input) const {
        if (layers_.empty()) {
            throw std::logic_error("MLP is not initialized");
        }
        if (input.size() != layers_.front().in_dim) {
            throw std::invalid_argument("Input dimension mismatch");
        }
        std::vector<double> current = input;
        for (const Layer& layer : layers_) {
            std::vector<double> next(layer.out_dim, 0.0);
            for (std::size_t o = 0; o < layer.out_dim; ++o) {
                double sum = layer.biases[o];
                const std::size_t row_off = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    sum += layer.weights[row_off + k] * current[k];
                }
                next[o] = apply_activation(sum, layer.activation);
            }
            current = std::move(next);
        }
        return current;
    }

    std::vector<double> forward_train(const std::vector<double>& input) {
        if (layers_.empty()) {
            throw std::logic_error("MLP is not initialized");
        }
        if (input.size() != layers_.front().in_dim) {
            throw std::invalid_argument("Input dimension mismatch");
        }
        std::vector<double> current = input;
        for (Layer& layer : layers_) {
            layer.last_input = current;
            layer.last_pre_act.resize(layer.out_dim);
            std::vector<double> next(layer.out_dim, 0.0);
            for (std::size_t o = 0; o < layer.out_dim; ++o) {
                double sum = layer.biases[o];
                const std::size_t row_off = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    sum += layer.weights[row_off + k] * current[k];
                }
                layer.last_pre_act[o] = sum;
                next[o] = apply_activation(sum, layer.activation);
            }
            current = std::move(next);
        }
        return current;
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
                d_pre[o] = delta[o] * activation_derivative(layer.last_pre_act[o], layer.activation);
                layer.grad_b[o] += d_pre[o];
                const std::size_t row_off = o * layer.in_dim;
                for (std::size_t k = 0; k < layer.in_dim; ++k) {
                    layer.grad_w[row_off + k] += d_pre[o] * layer.last_input[k];
                }
            }
            if (idx > 0) {
                std::vector<double> prev_delta(layer.in_dim, 0.0);
                for (std::size_t o = 0; o < layer.out_dim; ++o) {
                    const std::size_t row_off = o * layer.in_dim;
                    for (std::size_t k = 0; k < layer.in_dim; ++k) {
                        prev_delta[k] += layer.weights[row_off + k] * d_pre[o];
                    }
                }
                delta = std::move(prev_delta);
            }
        }
    }

    void step_sgd(double learning_rate, double grad_clip) {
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

    void copy_weights_from(const MLP& other) {
        if (layers_.size() != other.layers_.size()) {
            throw std::invalid_argument("Network architectures do not match");
        }
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            if (layers_[i].weights.size() != other.layers_[i].weights.size() ||
                layers_[i].biases.size() != other.layers_[i].biases.size()) {
                throw std::invalid_argument("Layer dimensions do not match");
            }
            layers_[i].weights = other.layers_[i].weights;
            layers_[i].biases = other.layers_[i].biases;
        }
    }

    void soft_update_from(const MLP& other, double tau) {
        if (tau < 0.0 || tau > 1.0) {
            throw std::invalid_argument("tau must be in [0, 1]");
        }
        if (layers_.size() != other.layers_.size()) {
            throw std::invalid_argument("Network architectures do not match");
        }
        const double one_minus_tau = 1.0 - tau;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            if (layers_[i].weights.size() != other.layers_[i].weights.size() ||
                layers_[i].biases.size() != other.layers_[i].biases.size()) {
                throw std::invalid_argument("Layer dimensions do not match");
            }
            for (std::size_t j = 0; j < layers_[i].weights.size(); ++j) {
                layers_[i].weights[j] = tau * other.layers_[i].weights[j] +
                                        one_minus_tau * layers_[i].weights[j];
            }
            for (std::size_t j = 0; j < layers_[i].biases.size(); ++j) {
                layers_[i].biases[j] = tau * other.layers_[i].biases[j] +
                                       one_minus_tau * layers_[i].biases[j];
            }
        }
    }

    const std::vector<Layer>& layers() const noexcept { return layers_; }

private:
    std::vector<Layer> layers_;

    static double apply_activation(double x, Activation act) noexcept {
        switch (act) {
            case Activation::ReLU:
                return x > 0.0 ? x : 0.0;
            case Activation::Tanh:
                return std::tanh(x);
            case Activation::Sigmoid: {
                if (x >= 0.0) {
                    const double z = std::exp(-x);
                    return 1.0 / (1.0 + z);
                }
                const double z = std::exp(x);
                return z / (1.0 + z);
            }
            case Activation::Linear:
            default:
                return x;
        }
    }

    static double activation_derivative(double x, Activation act) noexcept {
        switch (act) {
            case Activation::ReLU:
                return x > 0.0 ? 1.0 : 0.0;
            case Activation::Tanh: {
                const double t = std::tanh(x);
                return 1.0 - t * t;
            }
            case Activation::Sigmoid: {
                const double s = apply_activation(x, Activation::Sigmoid);
                return s * (1.0 - s);
            }
            case Activation::Linear:
            default:
                return 1.0;
        }
    }
};

class DQNAgent {
public:
    explicit DQNAgent(const DQNConfig& config)
        : config_(config),
          rng_(config.seed) {
        if (config_.state_dim == 0 || config_.action_dim == 0) {
            throw std::invalid_argument("state_dim and action_dim must be positive");
        }
        if (config_.learning_rate <= 0.0) {
            throw std::invalid_argument("learning_rate must be positive");
        }
        if (config_.discount_factor < 0.0 || config_.discount_factor > 1.0) {
            throw std::invalid_argument("discount_factor must be in [0, 1]");
        }
        if (config_.epsilon_min < 0.0 || config_.epsilon < config_.epsilon_min || config_.epsilon > 1.0) {
            throw std::invalid_argument("epsilon values must satisfy 0 <= epsilon_min <= epsilon <= 1");
        }
        if (config_.epsilon_decay <= 0.0 || config_.epsilon_decay > 1.0) {
            throw std::invalid_argument("epsilon_decay must be in (0, 1]");
        }
        if (config_.tau < 0.0 || config_.tau > 1.0) {
            throw std::invalid_argument("tau must be in [0, 1]");
        }
        std::vector<std::size_t> sizes;
        sizes.push_back(config_.state_dim);
        for (std::size_t h : config_.hidden_dims) {
            if (h == 0) {
                throw std::invalid_argument("hidden layer dimensions must be positive");
            }
            sizes.push_back(h);
        }
        sizes.push_back(config_.action_dim);
        policy_net_ = MLP(sizes, config_.hidden_activation, Activation::Linear, config_.seed);
        target_net_ = MLP(sizes, config_.hidden_activation, Activation::Linear, config_.seed + 1);
        hard_update_target();
    }

    std::vector<double> predict(const std::vector<double>& state) const {
        return policy_net_.forward(state);
    }

    std::size_t select_action(const std::vector<double>& state) {
        std::uniform_real_distribution<double> prob_dist(0.0, 1.0);
        if (prob_dist(rng_) < config_.epsilon) {
            std::uniform_int_distribution<std::size_t> act_dist(0, config_.action_dim - 1);
            return act_dist(rng_);
        }
        return best_action(state);
    }

    std::size_t best_action(const std::vector<double>& state) const {
        const std::vector<double> q_vals = policy_net_.forward(state);
        return static_cast<std::size_t>(
            std::distance(q_vals.begin(), std::max_element(q_vals.begin(), q_vals.end())));
    }

    double train_step(const std::vector<Transition>& batch) {
        if (batch.empty()) {
            throw std::invalid_argument("Transition batch must not be empty");
        }
        policy_net_.zero_grad();
        double total_loss = 0.0;
        const double inv_batch = 1.0 / static_cast<double>(batch.size());

        for (const Transition& tr : batch) {
            if (tr.state.size() != config_.state_dim || tr.next_state.size() != config_.state_dim) {
                throw std::invalid_argument("Transition state dimension mismatch");
            }
            if (tr.action >= config_.action_dim) {
                throw std::out_of_range("Transition action index out of range");
            }
            if (!std::isfinite(tr.reward)) {
                throw std::invalid_argument("Transition reward must be finite");
            }

            const std::vector<double> next_q = target_net_.forward(tr.next_state);
            const double max_next_q = *std::max_element(next_q.begin(), next_q.end());
            const double target_q = tr.done ? tr.reward : (tr.reward + config_.discount_factor * max_next_q);

            const std::vector<double> pred_q = policy_net_.forward_train(tr.state);
            const double td_error = pred_q[tr.action] - target_q;
            total_loss += 0.5 * td_error * td_error;

            std::vector<double> grad_out(config_.action_dim, 0.0);
            grad_out[tr.action] = td_error * inv_batch;
            policy_net_.backward_accumulate(grad_out);
        }

        policy_net_.step_sgd(config_.learning_rate, config_.grad_clip);
        return total_loss * inv_batch;
    }

    void hard_update_target() {
        target_net_.copy_weights_from(policy_net_);
    }

    void soft_update_target() {
        target_net_.soft_update_from(policy_net_, config_.tau);
    }

    void soft_update_target(double tau) {
        target_net_.soft_update_from(policy_net_, tau);
    }

    void decay_epsilon() noexcept {
        config_.epsilon = std::max(config_.epsilon_min, config_.epsilon * config_.epsilon_decay);
    }

    double epsilon() const noexcept { return config_.epsilon; }
    void set_epsilon(double epsilon) {
        if (epsilon < config_.epsilon_min || epsilon > 1.0) {
            throw std::invalid_argument("epsilon must be in [epsilon_min, 1]");
        }
        config_.epsilon = epsilon;
    }

    const DQNConfig& config() const noexcept { return config_; }
    const MLP& policy_network() const noexcept { return policy_net_; }
    const MLP& target_network() const noexcept { return target_net_; }

private:
    DQNConfig config_;
    MLP policy_net_;
    MLP target_net_;
    std::mt19937_64 rng_;
};

}
