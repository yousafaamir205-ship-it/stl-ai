#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::conv2d_layer {

class Conv2DLayer {
public:
    Conv2DLayer(std::size_t in_channels,
                std::size_t out_channels,
                std::size_t kernel_h,
                std::size_t kernel_w,
                std::size_t stride = 1,
                std::size_t padding = 0,
                bool use_bias = true,
                std::uint64_t seed = 42)
        : in_channels_(in_channels),
          out_channels_(out_channels),
          kernel_h_(kernel_h),
          kernel_w_(kernel_w),
          stride_(stride),
          padding_(padding),
          use_bias_(use_bias),
          weights_(out_channels * in_channels * kernel_h * kernel_w, 0.0),
          bias_(use_bias ? out_channels : 0, 0.0),
          grad_weights_(out_channels * in_channels * kernel_h * kernel_w, 0.0),
          grad_bias_(use_bias ? out_channels : 0, 0.0),
          last_n_(0),
          last_h_(0),
          last_w_(0),
          last_out_h_(0),
          last_out_w_(0) {
        if (in_channels_ == 0 || out_channels_ == 0 || kernel_h_ == 0 || kernel_w_ == 0 || stride_ == 0) {
            throw std::invalid_argument("Conv2D dimensions and stride must be positive");
        }
        const std::size_t fan_in = in_channels_ * kernel_h_ * kernel_w_;
        const double stddev = std::sqrt(2.0 / static_cast<double>(fan_in));
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> dist(0.0, stddev);
        for (double& w : weights_) {
            w = dist(rng);
        }
    }

    std::size_t output_height(std::size_t in_h) const {
        if (in_h + 2 * padding_ < kernel_h_) {
            throw std::invalid_argument("Input height plus padding is smaller than kernel height");
        }
        return (in_h + 2 * padding_ - kernel_h_) / stride_ + 1;
    }

    std::size_t output_width(std::size_t in_w) const {
        if (in_w + 2 * padding_ < kernel_w_) {
            throw std::invalid_argument("Input width plus padding is smaller than kernel width");
        }
        return (in_w + 2 * padding_ - kernel_w_) / stride_ + 1;
    }

    std::vector<double> forward(const std::vector<double>& input,
                                std::size_t n,
                                std::size_t in_h,
                                std::size_t in_w) {
        if (n == 0 || in_h == 0 || in_w == 0) {
            throw std::invalid_argument("Input tensor dimensions must be positive");
        }
        if (input.size() != n * in_channels_ * in_h * in_w) {
            throw std::invalid_argument("Input size does not match N*C*H*W");
        }
        const std::size_t out_h = output_height(in_h);
        const std::size_t out_w = output_width(in_w);

        cached_input_ = input;
        last_n_ = n;
        last_h_ = in_h;
        last_w_ = in_w;
        last_out_h_ = out_h;
        last_out_w_ = out_w;

        std::vector<double> output(n * out_channels_ * out_h * out_w, 0.0);
        for (std::size_t b = 0; b < n; ++b) {
            for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                const double b_val = use_bias_ ? bias_[oc] : 0.0;
                for (std::size_t oh = 0; oh < out_h; ++oh) {
                    for (std::size_t ow = 0; ow < out_w; ++ow) {
                        double acc = b_val;
                        for (std::size_t ic = 0; ic < in_channels_; ++ic) {
                            for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
                                const long ih = static_cast<long>(oh * stride_ + kh) - static_cast<long>(padding_);
                                if (ih < 0 || ih >= static_cast<long>(in_h)) {
                                    continue;
                                }
                                for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
                                    const long iw = static_cast<long>(ow * stride_ + kw) - static_cast<long>(padding_);
                                    if (iw < 0 || iw >= static_cast<long>(in_w)) {
                                        continue;
                                    }
                                    const std::size_t in_idx = ((b * in_channels_ + ic) * in_h + static_cast<std::size_t>(ih)) * in_w + static_cast<std::size_t>(iw);
                                    const std::size_t w_idx = ((oc * in_channels_ + ic) * kernel_h_ + kh) * kernel_w_ + kw;
                                    acc += input[in_idx] * weights_[w_idx];
                                }
                            }
                        }
                        const std::size_t out_idx = ((b * out_channels_ + oc) * out_h + oh) * out_w + ow;
                        output[out_idx] = acc;
                    }
                }
            }
        }
        return output;
    }

    std::vector<double> backward(const std::vector<double>& grad_output, bool accumulate_grad = false) {
        if (last_n_ == 0) {
            throw std::runtime_error("forward must be called before backward");
        }
        if (grad_output.size() != last_n_ * out_channels_ * last_out_h_ * last_out_w_) {
            throw std::invalid_argument("grad_output size mismatch");
        }
        if (!accumulate_grad) {
            zero_grad();
        }

        std::vector<double> grad_input(last_n_ * in_channels_ * last_h_ * last_w_, 0.0);
        for (std::size_t b = 0; b < last_n_; ++b) {
            for (std::size_t oc = 0; oc < out_channels_; ++oc) {
                for (std::size_t oh = 0; oh < last_out_h_; ++oh) {
                    for (std::size_t ow = 0; ow < last_out_w_; ++ow) {
                        const std::size_t out_idx = ((b * out_channels_ + oc) * last_out_h_ + oh) * last_out_w_ + ow;
                        const double go = grad_output[out_idx];
                        if (use_bias_) {
                            grad_bias_[oc] += go;
                        }
                        for (std::size_t ic = 0; ic < in_channels_; ++ic) {
                            for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
                                const long ih = static_cast<long>(oh * stride_ + kh) - static_cast<long>(padding_);
                                if (ih < 0 || ih >= static_cast<long>(last_h_)) {
                                    continue;
                                }
                                for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
                                    const long iw = static_cast<long>(ow * stride_ + kw) - static_cast<long>(padding_);
                                    if (iw < 0 || iw >= static_cast<long>(last_w_)) {
                                        continue;
                                    }
                                    const std::size_t in_idx = ((b * in_channels_ + ic) * last_h_ + static_cast<std::size_t>(ih)) * last_w_ + static_cast<std::size_t>(iw);
                                    const std::size_t w_idx = ((oc * in_channels_ + ic) * kernel_h_ + kh) * kernel_w_ + kw;
                                    grad_weights_[w_idx] += cached_input_[in_idx] * go;
                                    grad_input[in_idx] += weights_[w_idx] * go;
                                }
                            }
                        }
                    }
                }
            }
        }
        return grad_input;
    }

    void zero_grad() {
        std::fill(grad_weights_.begin(), grad_weights_.end(), 0.0);
        std::fill(grad_bias_.begin(), grad_bias_.end(), 0.0);
    }

    std::vector<double>& weights() { return weights_; }
    const std::vector<double>& weights() const { return weights_; }
    std::vector<double>& bias() { return bias_; }
    const std::vector<double>& bias() const { return bias_; }
    std::vector<double>& grad_weights() { return grad_weights_; }
    const std::vector<double>& grad_weights() const { return grad_weights_; }
    std::vector<double>& grad_bias() { return grad_bias_; }
    const std::vector<double>& grad_bias() const { return grad_bias_; }

private:
    std::size_t in_channels_;
    std::size_t out_channels_;
    std::size_t kernel_h_;
    std::size_t kernel_w_;
    std::size_t stride_;
    std::size_t padding_;
    bool use_bias_;
    std::vector<double> weights_;
    std::vector<double> bias_;
    std::vector<double> grad_weights_;
    std::vector<double> grad_bias_;
    std::vector<double> cached_input_;
    std::size_t last_n_;
    std::size_t last_h_;
    std::size_t last_w_;
    std::size_t last_out_h_;
    std::size_t last_out_w_;
};

}
