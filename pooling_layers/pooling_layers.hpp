#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ai::pooling_layers {

class MaxPool2D {
public:
    MaxPool2D(std::size_t kernel_h, std::size_t kernel_w, std::size_t stride = 0)
        : kernel_h_(kernel_h),
          kernel_w_(kernel_w),
          stride_(stride == 0 ? kernel_h : stride),
          last_n_(0),
          last_c_(0),
          last_h_(0),
          last_w_(0),
          last_out_h_(0),
          last_out_w_(0) {
        if (kernel_h_ == 0 || kernel_w_ == 0 || stride_ == 0) {
            throw std::invalid_argument("Kernel dimensions and stride must be positive");
        }
    }

    std::vector<double> forward(const std::vector<double>& input,
                                std::size_t n,
                                std::size_t c,
                                std::size_t h,
                                std::size_t w) {
        if (n == 0 || c == 0 || h < kernel_h_ || w < kernel_w_) {
            throw std::invalid_argument("Invalid input dimensions for MaxPool2D");
        }
        if (input.size() != n * c * h * w) {
            throw std::invalid_argument("Input size does not match N*C*H*W");
        }
        last_n_ = n;
        last_c_ = c;
        last_h_ = h;
        last_w_ = w;
        last_out_h_ = (h - kernel_h_) / stride_ + 1;
        last_out_w_ = (w - kernel_w_) / stride_ + 1;

        const std::size_t out_size = n * c * last_out_h_ * last_out_w_;
        std::vector<double> output(out_size);
        argmax_indices_.assign(out_size, 0);

        for (std::size_t b = 0; b < n; ++b) {
            for (std::size_t ch = 0; ch < c; ++ch) {
                for (std::size_t oh = 0; oh < last_out_h_; ++oh) {
                    for (std::size_t ow = 0; ow < last_out_w_; ++ow) {
                        double max_val = -std::numeric_limits<double>::infinity();
                        std::size_t best_idx = 0;
                        for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
                            for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
                                const std::size_t ih = oh * stride_ + kh;
                                const std::size_t iw = ow * stride_ + kw;
                                const std::size_t in_idx = ((b * c + ch) * h + ih) * w + iw;
                                if (input[in_idx] > max_val) {
                                    max_val = input[in_idx];
                                    best_idx = in_idx;
                                }
                            }
                        }
                        const std::size_t out_idx = ((b * c + ch) * last_out_h_ + oh) * last_out_w_ + ow;
                        output[out_idx] = max_val;
                        argmax_indices_[out_idx] = best_idx;
                    }
                }
            }
        }
        return output;
    }

    std::vector<double> backward(const std::vector<double>& grad_output) const {
        if (last_n_ == 0) {
            throw std::runtime_error("forward must be called before backward");
        }
        if (grad_output.size() != argmax_indices_.size()) {
            throw std::invalid_argument("grad_output size mismatch");
        }
        std::vector<double> grad_input(last_n_ * last_c_ * last_h_ * last_w_, 0.0);
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            grad_input[argmax_indices_[i]] += grad_output[i];
        }
        return grad_input;
    }

    std::size_t out_height() const { return last_out_h_; }
    std::size_t out_width() const { return last_out_w_; }

private:
    std::size_t kernel_h_;
    std::size_t kernel_w_;
    std::size_t stride_;
    std::vector<std::size_t> argmax_indices_;
    std::size_t last_n_;
    std::size_t last_c_;
    std::size_t last_h_;
    std::size_t last_w_;
    std::size_t last_out_h_;
    std::size_t last_out_w_;
};

class AvgPool2D {
public:
    AvgPool2D(std::size_t kernel_h, std::size_t kernel_w, std::size_t stride = 0)
        : kernel_h_(kernel_h),
          kernel_w_(kernel_w),
          stride_(stride == 0 ? kernel_h : stride),
          last_n_(0),
          last_c_(0),
          last_h_(0),
          last_w_(0),
          last_out_h_(0),
          last_out_w_(0) {
        if (kernel_h_ == 0 || kernel_w_ == 0 || stride_ == 0) {
            throw std::invalid_argument("Kernel dimensions and stride must be positive");
        }
    }

    std::vector<double> forward(const std::vector<double>& input,
                                std::size_t n,
                                std::size_t c,
                                std::size_t h,
                                std::size_t w) {
        if (n == 0 || c == 0 || h < kernel_h_ || w < kernel_w_) {
            throw std::invalid_argument("Invalid input dimensions for AvgPool2D");
        }
        if (input.size() != n * c * h * w) {
            throw std::invalid_argument("Input size does not match N*C*H*W");
        }
        last_n_ = n;
        last_c_ = c;
        last_h_ = h;
        last_w_ = w;
        last_out_h_ = (h - kernel_h_) / stride_ + 1;
        last_out_w_ = (w - kernel_w_) / stride_ + 1;

        const double denom = static_cast<double>(kernel_h_ * kernel_w_);
        std::vector<double> output(n * c * last_out_h_ * last_out_w_, 0.0);
        for (std::size_t b = 0; b < n; ++b) {
            for (std::size_t ch = 0; ch < c; ++ch) {
                for (std::size_t oh = 0; oh < last_out_h_; ++oh) {
                    for (std::size_t ow = 0; ow < last_out_w_; ++ow) {
                        double sum = 0.0;
                        for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
                            for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
                                const std::size_t ih = oh * stride_ + kh;
                                const std::size_t iw = ow * stride_ + kw;
                                sum += input[((b * c + ch) * h + ih) * w + iw];
                            }
                        }
                        output[((b * c + ch) * last_out_h_ + oh) * last_out_w_ + ow] = sum / denom;
                    }
                }
            }
        }
        return output;
    }

    std::vector<double> backward(const std::vector<double>& grad_output) const {
        if (last_n_ == 0) {
            throw std::runtime_error("forward must be called before backward");
        }
        if (grad_output.size() != last_n_ * last_c_ * last_out_h_ * last_out_w_) {
            throw std::invalid_argument("grad_output size mismatch");
        }
        const double scale = 1.0 / static_cast<double>(kernel_h_ * kernel_w_);
        std::vector<double> grad_input(last_n_ * last_c_ * last_h_ * last_w_, 0.0);
        for (std::size_t b = 0; b < last_n_; ++b) {
            for (std::size_t ch = 0; ch < last_c_; ++ch) {
                for (std::size_t oh = 0; oh < last_out_h_; ++oh) {
                    for (std::size_t ow = 0; ow < last_out_w_; ++ow) {
                        const double go = grad_output[((b * last_c_ + ch) * last_out_h_ + oh) * last_out_w_ + ow] * scale;
                        for (std::size_t kh = 0; kh < kernel_h_; ++kh) {
                            for (std::size_t kw = 0; kw < kernel_w_; ++kw) {
                                const std::size_t ih = oh * stride_ + kh;
                                const std::size_t iw = ow * stride_ + kw;
                                grad_input[((b * last_c_ + ch) * last_h_ + ih) * last_w_ + iw] += go;
                            }
                        }
                    }
                }
            }
        }
        return grad_input;
    }

private:
    std::size_t kernel_h_;
    std::size_t kernel_w_;
    std::size_t stride_;
    std::size_t last_n_;
    std::size_t last_c_;
    std::size_t last_h_;
    std::size_t last_w_;
    std::size_t last_out_h_;
    std::size_t last_out_w_;
};

class GlobalAvgPool2D {
public:
    GlobalAvgPool2D() : last_n_(0), last_c_(0), last_h_(0), last_w_(0) {}

    std::vector<double> forward(const std::vector<double>& input,
                                std::size_t n,
                                std::size_t c,
                                std::size_t h,
                                std::size_t w) {
        if (n == 0 || c == 0 || h == 0 || w == 0) {
            throw std::invalid_argument("Input dimensions must be positive");
        }
        if (input.size() != n * c * h * w) {
            throw std::invalid_argument("Input size does not match N*C*H*W");
        }
        last_n_ = n;
        last_c_ = c;
        last_h_ = h;
        last_w_ = w;
        const std::size_t hw = h * w;
        std::vector<double> output(n * c, 0.0);
        for (std::size_t b = 0; b < n; ++b) {
            for (std::size_t ch = 0; ch < c; ++ch) {
                double sum = 0.0;
                const std::size_t base = (b * c + ch) * hw;
                for (std::size_t i = 0; i < hw; ++i) {
                    sum += input[base + i];
                }
                output[b * c + ch] = sum / static_cast<double>(hw);
            }
        }
        return output;
    }

    std::vector<double> backward(const std::vector<double>& grad_output) const {
        if (last_n_ == 0) {
            throw std::runtime_error("forward must be called before backward");
        }
        if (grad_output.size() != last_n_ * last_c_) {
            throw std::invalid_argument("grad_output size mismatch");
        }
        const std::size_t hw = last_h_ * last_w_;
        const double scale = 1.0 / static_cast<double>(hw);
        std::vector<double> grad_input(last_n_ * last_c_ * hw, 0.0);
        for (std::size_t b = 0; b < last_n_; ++b) {
            for (std::size_t ch = 0; ch < last_c_; ++ch) {
                const double g = grad_output[b * last_c_ + ch] * scale;
                const std::size_t base = (b * last_c_ + ch) * hw;
                for (std::size_t i = 0; i < hw; ++i) {
                    grad_input[base + i] = g;
                }
            }
        }
        return grad_input;
    }

private:
    std::size_t last_n_;
    std::size_t last_c_;
    std::size_t last_h_;
    std::size_t last_w_;
};

}
