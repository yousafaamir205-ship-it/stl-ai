#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::rnn_cell {

inline double sigmoid(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
}

class VanillaRNNCell {
public:
    VanillaRNNCell(std::size_t input_size, std::size_t hidden_size, std::uint64_t seed = 42)
        : input_size_(input_size),
          hidden_size_(hidden_size),
          w_ih_(input_size * hidden_size),
          w_hh_(hidden_size * hidden_size),
          b_h_(hidden_size, 0.0),
          grad_w_ih_(input_size * hidden_size, 0.0),
          grad_w_hh_(hidden_size * hidden_size, 0.0),
          grad_b_h_(hidden_size, 0.0) {
        if (input_size_ == 0 || hidden_size_ == 0) {
            throw std::invalid_argument("input_size and hidden_size must be positive");
        }
        std::mt19937_64 rng(seed);
        const double limit = 1.0 / std::sqrt(static_cast<double>(hidden_size_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : w_ih_) w = dist(rng);
        for (double& w : w_hh_) w = dist(rng);
    }

    std::vector<double> forward_step(const std::vector<double>& x, const std::vector<double>& h_prev) const {
        if (x.size() != input_size_ || h_prev.size() != hidden_size_) {
            throw std::invalid_argument("Dimension mismatch in VanillaRNNCell::forward_step");
        }
        std::vector<double> h_next(hidden_size_, 0.0);
        for (std::size_t j = 0; j < hidden_size_; ++j) {
            double pre = b_h_[j];
            for (std::size_t i = 0; i < input_size_; ++i) {
                pre += x[i] * w_ih_[i * hidden_size_ + j];
            }
            for (std::size_t k = 0; k < hidden_size_; ++k) {
                pre += h_prev[k] * w_hh_[k * hidden_size_ + j];
            }
            h_next[j] = std::tanh(pre);
        }
        return h_next;
    }

    std::vector<std::vector<double>> forward_sequence(const std::vector<std::vector<double>>& seq,
                                                      const std::vector<double>& h0 = {}) const {
        std::vector<double> h = h0.empty() ? std::vector<double>(hidden_size_, 0.0) : h0;
        std::vector<std::vector<double>> outputs;
        outputs.reserve(seq.size());
        for (const auto& x : seq) {
            h = forward_step(x, h);
            outputs.push_back(h);
        }
        return outputs;
    }

    std::vector<std::vector<double>> backward_sequence(const std::vector<std::vector<double>>& seq,
                                                       const std::vector<std::vector<double>>& grad_outputs,
                                                       const std::vector<double>& h0 = {}) {
        if (seq.size() != grad_outputs.size()) {
            throw std::invalid_argument("seq and grad_outputs lengths must match");
        }
        zero_grad();
        std::vector<std::vector<double>> hs;
        hs.reserve(seq.size() + 1);
        hs.push_back(h0.empty() ? std::vector<double>(hidden_size_, 0.0) : h0);
        for (const auto& x : seq) {
            hs.push_back(forward_step(x, hs.back()));
        }

        std::vector<std::vector<double>> grad_inputs(seq.size(), std::vector<double>(input_size_, 0.0));
        std::vector<double> dh_next(hidden_size_, 0.0);

        for (std::size_t idx = seq.size(); idx-- > 0;) {
            std::vector<double> dh(hidden_size_);
            for (std::size_t j = 0; j < hidden_size_; ++j) {
                dh[j] = grad_outputs[idx][j] + dh_next[j];
            }
            std::vector<double> dpre(hidden_size_);
            for (std::size_t j = 0; j < hidden_size_; ++j) {
                const double h_val = hs[idx + 1][j];
                dpre[j] = dh[j] * (1.0 - h_val * h_val);
                grad_b_h_[j] += dpre[j];
            }
            std::fill(dh_next.begin(), dh_next.end(), 0.0);
            for (std::size_t i = 0; i < input_size_; ++i) {
                for (std::size_t j = 0; j < hidden_size_; ++j) {
                    grad_w_ih_[i * hidden_size_ + j] += seq[idx][i] * dpre[j];
                    grad_inputs[idx][i] += dpre[j] * w_ih_[i * hidden_size_ + j];
                }
            }
            for (std::size_t k = 0; k < hidden_size_; ++k) {
                for (std::size_t j = 0; j < hidden_size_; ++j) {
                    grad_w_hh_[k * hidden_size_ + j] += hs[idx][k] * dpre[j];
                    dh_next[k] += dpre[j] * w_hh_[k * hidden_size_ + j];
                }
            }
        }
        return grad_inputs;
    }

    void zero_grad() {
        std::fill(grad_w_ih_.begin(), grad_w_ih_.end(), 0.0);
        std::fill(grad_w_hh_.begin(), grad_w_hh_.end(), 0.0);
        std::fill(grad_b_h_.begin(), grad_b_h_.end(), 0.0);
    }

    std::vector<double>& w_ih() { return w_ih_; }
    std::vector<double>& w_hh() { return w_hh_; }
    std::vector<double>& b_h() { return b_h_; }
    const std::vector<double>& grad_w_ih() const { return grad_w_ih_; }
    const std::vector<double>& grad_w_hh() const { return grad_w_hh_; }
    const std::vector<double>& grad_b_h() const { return grad_b_h_; }

private:
    std::size_t input_size_;
    std::size_t hidden_size_;
    std::vector<double> w_ih_;
    std::vector<double> w_hh_;
    std::vector<double> b_h_;
    std::vector<double> grad_w_ih_;
    std::vector<double> grad_w_hh_;
    std::vector<double> grad_b_h_;
};

struct LSTMState {
    std::vector<double> h;
    std::vector<double> c;
};

class LSTMCell {
public:
    LSTMCell(std::size_t input_size, std::size_t hidden_size, std::uint64_t seed = 42)
        : input_size_(input_size),
          hidden_size_(hidden_size),
          w_ih_(input_size * 4 * hidden_size),
          w_hh_(hidden_size * 4 * hidden_size),
          b_(4 * hidden_size, 0.0),
          grad_w_ih_(input_size * 4 * hidden_size, 0.0),
          grad_w_hh_(hidden_size * 4 * hidden_size, 0.0),
          grad_b_(4 * hidden_size, 0.0) {
        if (input_size_ == 0 || hidden_size_ == 0) {
            throw std::invalid_argument("input_size and hidden_size must be positive");
        }
        std::mt19937_64 rng(seed);
        const double limit = 1.0 / std::sqrt(static_cast<double>(hidden_size_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : w_ih_) w = dist(rng);
        for (double& w : w_hh_) w = dist(rng);
    }

    LSTMState forward_step(const std::vector<double>& x, const LSTMState& prev) const {
        if (x.size() != input_size_ || prev.h.size() != hidden_size_ || prev.c.size() != hidden_size_) {
            throw std::invalid_argument("Dimension mismatch in LSTMCell::forward_step");
        }
        const std::size_t g4 = 4 * hidden_size_;
        std::vector<double> gates(g4, 0.0);
        for (std::size_t j = 0; j < g4; ++j) {
            double sum = b_[j];
            for (std::size_t i = 0; i < input_size_; ++i) {
                sum += x[i] * w_ih_[i * g4 + j];
            }
            for (std::size_t k = 0; k < hidden_size_; ++k) {
                sum += prev.h[k] * w_hh_[k * g4 + j];
            }
            gates[j] = sum;
        }
        LSTMState next{std::vector<double>(hidden_size_), std::vector<double>(hidden_size_)};
        for (std::size_t j = 0; j < hidden_size_; ++j) {
            const double i_g = sigmoid(gates[j]);
            const double f_g = sigmoid(gates[hidden_size_ + j]);
            const double g_g = std::tanh(gates[2 * hidden_size_ + j]);
            const double o_g = sigmoid(gates[3 * hidden_size_ + j]);
            next.c[j] = f_g * prev.c[j] + i_g * g_g;
            next.h[j] = o_g * std::tanh(next.c[j]);
        }
        return next;
    }

    std::vector<std::vector<double>> forward_sequence(const std::vector<std::vector<double>>& seq) const {
        LSTMState state{std::vector<double>(hidden_size_, 0.0), std::vector<double>(hidden_size_, 0.0)};
        std::vector<std::vector<double>> outputs;
        outputs.reserve(seq.size());
        for (const auto& x : seq) {
            state = forward_step(x, state);
            outputs.push_back(state.h);
        }
        return outputs;
    }

    std::vector<std::vector<double>> backward_sequence(const std::vector<std::vector<double>>& seq,
                                                       const std::vector<std::vector<double>>& grad_outputs) {
        if (seq.size() != grad_outputs.size()) {
            throw std::invalid_argument("seq and grad_outputs lengths must match");
        }
        zero_grad();
        const std::size_t T = seq.size();
        const std::size_t g4 = 4 * hidden_size_;
        std::vector<LSTMState> states(T + 1, {std::vector<double>(hidden_size_, 0.0), std::vector<double>(hidden_size_, 0.0)});
        std::vector<std::vector<double>> i_cache(T, std::vector<double>(hidden_size_));
        std::vector<std::vector<double>> f_cache(T, std::vector<double>(hidden_size_));
        std::vector<std::vector<double>> g_cache(T, std::vector<double>(hidden_size_));
        std::vector<std::vector<double>> o_cache(T, std::vector<double>(hidden_size_));

        for (std::size_t t = 0; t < T; ++t) {
            std::vector<double> gates(g4, 0.0);
            for (std::size_t j = 0; j < g4; ++j) {
                double sum = b_[j];
                for (std::size_t i = 0; i < input_size_; ++i) sum += seq[t][i] * w_ih_[i * g4 + j];
                for (std::size_t k = 0; k < hidden_size_; ++k) sum += states[t].h[k] * w_hh_[k * g4 + j];
                gates[j] = sum;
            }
            for (std::size_t j = 0; j < hidden_size_; ++j) {
                i_cache[t][j] = sigmoid(gates[j]);
                f_cache[t][j] = sigmoid(gates[hidden_size_ + j]);
                g_cache[t][j] = std::tanh(gates[2 * hidden_size_ + j]);
                o_cache[t][j] = sigmoid(gates[3 * hidden_size_ + j]);
                states[t + 1].c[j] = f_cache[t][j] * states[t].c[j] + i_cache[t][j] * g_cache[t][j];
                states[t + 1].h[j] = o_cache[t][j] * std::tanh(states[t + 1].c[j]);
            }
        }

        std::vector<std::vector<double>> grad_inputs(T, std::vector<double>(input_size_, 0.0));
        std::vector<double> dh_next(hidden_size_, 0.0);
        std::vector<double> dc_next(hidden_size_, 0.0);

        for (std::size_t t = T; t-- > 0;) {
            std::vector<double> dgates(g4, 0.0);
            for (std::size_t j = 0; j < hidden_size_; ++j) {
                const double dh = grad_outputs[t][j] + dh_next[j];
                const double tanh_c = std::tanh(states[t + 1].c[j]);
                const double dc = dh * o_cache[t][j] * (1.0 - tanh_c * tanh_c) + dc_next[j];

                const double di = dc * g_cache[t][j] * i_cache[t][j] * (1.0 - i_cache[t][j]);
                const double df = dc * states[t].c[j] * f_cache[t][j] * (1.0 - f_cache[t][j]);
                const double dg = dc * i_cache[t][j] * (1.0 - g_cache[t][j] * g_cache[t][j]);
                const double do_gate = dh * tanh_c * o_cache[t][j] * (1.0 - o_cache[t][j]);

                dgates[j] = di;
                dgates[hidden_size_ + j] = df;
                dgates[2 * hidden_size_ + j] = dg;
                dgates[3 * hidden_size_ + j] = do_gate;
                dc_next[j] = dc * f_cache[t][j];
            }
            std::fill(dh_next.begin(), dh_next.end(), 0.0);
            for (std::size_t j = 0; j < g4; ++j) {
                grad_b_[j] += dgates[j];
                for (std::size_t i = 0; i < input_size_; ++i) {
                    grad_w_ih_[i * g4 + j] += seq[t][i] * dgates[j];
                    grad_inputs[t][i] += dgates[j] * w_ih_[i * g4 + j];
                }
                for (std::size_t k = 0; k < hidden_size_; ++k) {
                    grad_w_hh_[k * g4 + j] += states[t].h[k] * dgates[j];
                    dh_next[k] += dgates[j] * w_hh_[k * g4 + j];
                }
            }
        }
        return grad_inputs;
    }

    void zero_grad() {
        std::fill(grad_w_ih_.begin(), grad_w_ih_.end(), 0.0);
        std::fill(grad_w_hh_.begin(), grad_w_hh_.end(), 0.0);
        std::fill(grad_b_.begin(), grad_b_.end(), 0.0);
    }

    const std::vector<double>& grad_w_ih() const { return grad_w_ih_; }
    const std::vector<double>& grad_w_hh() const { return grad_w_hh_; }
    const std::vector<double>& grad_b() const { return grad_b_; }

private:
    std::size_t input_size_;
    std::size_t hidden_size_;
    std::vector<double> w_ih_;
    std::vector<double> w_hh_;
    std::vector<double> b_;
    std::vector<double> grad_w_ih_;
    std::vector<double> grad_w_hh_;
    std::vector<double> grad_b_;
};

class GRUCell {
public:
    GRUCell(std::size_t input_size, std::size_t hidden_size, std::uint64_t seed = 42)
        : input_size_(input_size),
          hidden_size_(hidden_size),
          w_ih_(input_size * 3 * hidden_size),
          w_hh_(hidden_size * 3 * hidden_size),
          b_ih_(3 * hidden_size, 0.0),
          b_hh_(3 * hidden_size, 0.0) {
        if (input_size_ == 0 || hidden_size_ == 0) {
            throw std::invalid_argument("input_size and hidden_size must be positive");
        }
        std::mt19937_64 rng(seed);
        const double limit = 1.0 / std::sqrt(static_cast<double>(hidden_size_));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : w_ih_) w = dist(rng);
        for (double& w : w_hh_) w = dist(rng);
    }

    std::vector<double> forward_step(const std::vector<double>& x, const std::vector<double>& h_prev) const {
        if (x.size() != input_size_ || h_prev.size() != hidden_size_) {
            throw std::invalid_argument("Dimension mismatch in GRUCell::forward_step");
        }
        const std::size_t g3 = 3 * hidden_size_;
        std::vector<double> gi(g3, 0.0);
        std::vector<double> gh(g3, 0.0);
        for (std::size_t j = 0; j < g3; ++j) {
            gi[j] = b_ih_[j];
            gh[j] = b_hh_[j];
            for (std::size_t i = 0; i < input_size_; ++i) gi[j] += x[i] * w_ih_[i * g3 + j];
            for (std::size_t k = 0; k < hidden_size_; ++k) gh[j] += h_prev[k] * w_hh_[k * g3 + j];
        }
        std::vector<double> h_next(hidden_size_);
        for (std::size_t j = 0; j < hidden_size_; ++j) {
            const double r = sigmoid(gi[j] + gh[j]);
            const double z = sigmoid(gi[hidden_size_ + j] + gh[hidden_size_ + j]);
            const double n = std::tanh(gi[2 * hidden_size_ + j] + r * gh[2 * hidden_size_ + j]);
            h_next[j] = (1.0 - z) * n + z * h_prev[j];
        }
        return h_next;
    }

    std::vector<std::vector<double>> forward_sequence(const std::vector<std::vector<double>>& seq) const {
        std::vector<double> h(hidden_size_, 0.0);
        std::vector<std::vector<double>> outputs;
        outputs.reserve(seq.size());
        for (const auto& x : seq) {
            h = forward_step(x, h);
            outputs.push_back(h);
        }
        return outputs;
    }

private:
    std::size_t input_size_;
    std::size_t hidden_size_;
    std::vector<double> w_ih_;
    std::vector<double> w_hh_;
    std::vector<double> b_ih_;
    std::vector<double> b_hh_;
};

}
