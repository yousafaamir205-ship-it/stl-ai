#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::dense_layer {

enum class InitMethod {
    XavierUniform,
    HeNormal,
    Zeros
};

class DenseLayer {
public:
    DenseLayer(std::size_t in_features,
               std::size_t out_features,
               bool use_bias = true,
               InitMethod init = InitMethod::XavierUniform,
               std::uint64_t seed = 42)
        : in_features_(in_features),
          out_features_(out_features),
          use_bias_(use_bias),
          weights_(in_features * out_features, 0.0),
          bias_(use_bias ? out_features : 0, 0.0),
          grad_weights_(in_features * out_features, 0.0),
          grad_bias_(use_bias ? out_features : 0, 0.0),
          last_batch_size_(0) {
        if (in_features_ == 0 || out_features_ == 0) {
            throw std::invalid_argument("in_features and out_features must be positive");
        }
        init_weights(init, seed);
    }

    std::vector<double> forward(const std::vector<double>& input, std::size_t batch_size) {
        if (batch_size == 0) {
            throw std::invalid_argument("batch_size must be positive");
        }
        if (input.size() != batch_size * in_features_) {
            throw std::invalid_argument("Input size does not match batch_size * in_features");
        }
        cached_input_ = input;
        last_batch_size_ = batch_size;

        std::vector<double> output(batch_size * out_features_, 0.0);
        for (std::size_t b = 0; b < batch_size; ++b) {
            const std::size_t in_off = b * in_features_;
            const std::size_t out_off = b * out_features_;
            for (std::size_t o = 0; o < out_features_; ++o) {
                double sum = use_bias_ ? bias_[o] : 0.0;
                for (std::size_t i = 0; i < in_features_; ++i) {
                    sum += input[in_off + i] * weights_[i * out_features_ + o];
                }
                output[out_off + o] = sum;
            }
        }
        return output;
    }

    std::vector<double> backward(const std::vector<double>& grad_output, bool accumulate_grad = false) {
        if (last_batch_size_ == 0) {
            throw std::runtime_error("forward must be called before backward");
        }
        if (grad_output.size() != last_batch_size_ * out_features_) {
            throw std::invalid_argument("grad_output size does not match last_batch_size * out_features");
        }
        if (!accumulate_grad) {
            zero_grad();
        }

        std::vector<double> grad_input(last_batch_size_ * in_features_, 0.0);
        for (std::size_t b = 0; b < last_batch_size_; ++b) {
            const std::size_t in_off = b * in_features_;
            const std::size_t out_off = b * out_features_;
            for (std::size_t o = 0; o < out_features_; ++o) {
                const double go = grad_output[out_off + o];
                if (use_bias_) {
                    grad_bias_[o] += go;
                }
                for (std::size_t i = 0; i < in_features_; ++i) {
                    grad_weights_[i * out_features_ + o] += cached_input_[in_off + i] * go;
                    grad_input[in_off + i] += go * weights_[i * out_features_ + o];
                }
            }
        }
        return grad_input;
    }

    void zero_grad() {
        std::fill(grad_weights_.begin(), grad_weights_.end(), 0.0);
        std::fill(grad_bias_.begin(), grad_bias_.end(), 0.0);
    }

    void step_sgd(double lr) {
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            weights_[i] -= lr * grad_weights_[i];
        }
        if (use_bias_) {
            for (std::size_t i = 0; i < bias_.size(); ++i) {
                bias_[i] -= lr * grad_bias_[i];
            }
        }
    }

    std::size_t in_features() const { return in_features_; }
    std::size_t out_features() const { return out_features_; }
    bool has_bias() const { return use_bias_; }

    std::vector<double>& weights() { return weights_; }
    const std::vector<double>& weights() const { return weights_; }
    std::vector<double>& bias() { return bias_; }
    const std::vector<double>& bias() const { return bias_; }

    std::vector<double>& grad_weights() { return grad_weights_; }
    const std::vector<double>& grad_weights() const { return grad_weights_; }
    std::vector<double>& grad_bias() { return grad_bias_; }
    const std::vector<double>& grad_bias() const { return grad_bias_; }

private:
    void init_weights(InitMethod init, std::uint64_t seed) {
        if (init == InitMethod::Zeros) {
            return;
        }
        std::mt19937_64 rng(seed);
        if (init == InitMethod::XavierUniform) {
            const double limit = std::sqrt(6.0 / static_cast<double>(in_features_ + out_features_));
            std::uniform_real_distribution<double> dist(-limit, limit);
            for (double& w : weights_) {
                w = dist(rng);
            }
        } else {
            const double stddev = std::sqrt(2.0 / static_cast<double>(in_features_));
            std::normal_distribution<double> dist(0.0, stddev);
            for (double& w : weights_) {
                w = dist(rng);
            }
        }
    }

    std::size_t in_features_;
    std::size_t out_features_;
    bool use_bias_;
    std::vector<double> weights_;
    std::vector<double> bias_;
    std::vector<double> grad_weights_;
    std::vector<double> grad_bias_;
    std::vector<double> cached_input_;
    std::size_t last_batch_size_;
};

}
