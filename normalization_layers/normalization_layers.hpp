#pragma once

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ai::normalization_layers {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

class BatchNorm1D {
public:
    explicit BatchNorm1D(std::size_t num_features, double eps = 1e-5, double momentum = 0.1)
        : num_features_(num_features),
          eps_(eps),
          momentum_(momentum),
          training_(true),
          gamma_(num_features, 1.0),
          beta_(num_features, 0.0),
          running_mean_(num_features, 0.0),
          running_var_(num_features, 1.0),
          grad_gamma_(num_features, 0.0),
          grad_beta_(num_features, 0.0) {
        if (num_features_ == 0) {
            throw std::invalid_argument("BatchNorm1D: num_features must be > 0");
        }
        if (eps_ <= 0.0) {
            throw std::invalid_argument("BatchNorm1D: eps must be > 0");
        }
        if (momentum_ < 0.0 || momentum_ > 1.0) {
            throw std::invalid_argument("BatchNorm1D: momentum must be in [0, 1]");
        }
    }

    void set_training(bool training) noexcept {
        training_ = training;
    }

    bool is_training() const noexcept {
        return training_;
    }

    void zero_grad() noexcept {
        std::fill(grad_gamma_.begin(), grad_gamma_.end(), 0.0);
        std::fill(grad_beta_.begin(), grad_beta_.end(), 0.0);
    }

    Mat forward(const Mat& x) {
        validate_matrix(x, "BatchNorm1D::forward");
        const std::size_t n = x.size();
        Mat out(n, Vec(num_features_, 0.0));

        if (!training_) {
            for (std::size_t j = 0; j < num_features_; ++j) {
                const double inv_std = 1.0 / std::sqrt(running_var_[j] + eps_);
                const double mean = running_mean_[j];
                const double g = gamma_[j];
                const double b = beta_[j];
                for (std::size_t i = 0; i < n; ++i) {
                    out[i][j] = g * ((x[i][j] - mean) * inv_std) + b;
                }
            }
            return out;
        }

        x_hat_.assign(n, Vec(num_features_, 0.0));
        inv_std_.assign(num_features_, 0.0);

        const double n_d = static_cast<double>(n);
        for (std::size_t j = 0; j < num_features_; ++j) {
            double mean = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                mean += x[i][j];
            }
            mean /= n_d;

            double var = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double diff = x[i][j] - mean;
                var += diff * diff;
            }
            const double biased_var = var / n_d;
            const double unbiased_var = (n > 1) ? (var / static_cast<double>(n - 1)) : biased_var;

            running_mean_[j] = (1.0 - momentum_) * running_mean_[j] + momentum_ * mean;
            running_var_[j] = (1.0 - momentum_) * running_var_[j] + momentum_ * unbiased_var;

            const double inv_std = 1.0 / std::sqrt(biased_var + eps_);
            inv_std_[j] = inv_std;

            const double g = gamma_[j];
            const double b = beta_[j];
            for (std::size_t i = 0; i < n; ++i) {
                const double xh = (x[i][j] - mean) * inv_std;
                x_hat_[i][j] = xh;
                out[i][j] = g * xh + b;
            }
        }
        return out;
    }

    Mat backward(const Mat& grad_output) {
        validate_matrix(grad_output, "BatchNorm1D::backward");
        const std::size_t n = grad_output.size();
        if (x_hat_.size() != n || inv_std_.size() != num_features_) {
            throw std::logic_error("BatchNorm1D::backward: forward must be called in training mode with matching batch size");
        }

        Mat grad_input(n, Vec(num_features_, 0.0));
        const double n_d = static_cast<double>(n);

        for (std::size_t j = 0; j < num_features_; ++j) {
            double sum_dy = 0.0;
            double sum_dy_xhat = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double dy = grad_output[i][j];
                sum_dy += dy;
                sum_dy_xhat += dy * x_hat_[i][j];
            }
            grad_beta_[j] += sum_dy;
            grad_gamma_[j] += sum_dy_xhat;

            const double scale = (gamma_[j] * inv_std_[j]) / n_d;
            for (std::size_t i = 0; i < n; ++i) {
                grad_input[i][j] = scale * (n_d * grad_output[i][j] - sum_dy - x_hat_[i][j] * sum_dy_xhat);
            }
        }
        return grad_input;
    }

    std::size_t num_features() const noexcept { return num_features_; }
    double eps() const noexcept { return eps_; }
    double momentum() const noexcept { return momentum_; }

    Vec& gamma() noexcept { return gamma_; }
    const Vec& gamma() const noexcept { return gamma_; }
    Vec& beta() noexcept { return beta_; }
    const Vec& beta() const noexcept { return beta_; }

    const Vec& running_mean() const noexcept { return running_mean_; }
    const Vec& running_var() const noexcept { return running_var_; }
    Vec& grad_gamma() noexcept { return grad_gamma_; }
    const Vec& grad_gamma() const noexcept { return grad_gamma_; }
    Vec& grad_beta() noexcept { return grad_beta_; }
    const Vec& grad_beta() const noexcept { return grad_beta_; }

private:
    void validate_matrix(const Mat& m, const char* caller) const {
        if (m.empty()) {
            throw std::invalid_argument(std::string(caller) + ": input batch cannot be empty");
        }
        for (std::size_t i = 0; i < m.size(); ++i) {
            if (m[i].size() != num_features_) {
                throw std::invalid_argument(std::string(caller) + ": feature dimension mismatch");
            }
        }
    }

    std::size_t num_features_;
    double eps_;
    double momentum_;
    bool training_;

    Vec gamma_;
    Vec beta_;
    Vec running_mean_;
    Vec running_var_;
    Vec grad_gamma_;
    Vec grad_beta_;

    Mat x_hat_;
    Vec inv_std_;
};

class LayerNorm {
public:
    explicit LayerNorm(std::size_t normalized_shape, double eps = 1e-5, bool elementwise_affine = true)
        : normalized_shape_(normalized_shape),
          eps_(eps),
          elementwise_affine_(elementwise_affine),
          gamma_(elementwise_affine ? normalized_shape : 0, 1.0),
          beta_(elementwise_affine ? normalized_shape : 0, 0.0),
          grad_gamma_(elementwise_affine ? normalized_shape : 0, 0.0),
          grad_beta_(elementwise_affine ? normalized_shape : 0, 0.0) {
        if (normalized_shape_ == 0) {
            throw std::invalid_argument("LayerNorm: normalized_shape must be > 0");
        }
        if (eps_ <= 0.0) {
            throw std::invalid_argument("LayerNorm: eps must be > 0");
        }
    }

    void zero_grad() noexcept {
        std::fill(grad_gamma_.begin(), grad_gamma_.end(), 0.0);
        std::fill(grad_beta_.begin(), grad_beta_.end(), 0.0);
    }

    Mat forward(const Mat& x) {
        validate_matrix(x, "LayerNorm::forward");
        const std::size_t n = x.size();
        const double d = static_cast<double>(normalized_shape_);

        x_hat_.assign(n, Vec(normalized_shape_, 0.0));
        inv_std_.assign(n, 0.0);
        Mat out(n, Vec(normalized_shape_, 0.0));

        for (std::size_t i = 0; i < n; ++i) {
            double mean = 0.0;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                mean += x[i][j];
            }
            mean /= d;

            double var = 0.0;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double diff = x[i][j] - mean;
                var += diff * diff;
            }
            var /= d;

            const double inv_std = 1.0 / std::sqrt(var + eps_);
            inv_std_[i] = inv_std;

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double xh = (x[i][j] - mean) * inv_std;
                x_hat_[i][j] = xh;
                out[i][j] = elementwise_affine_ ? (gamma_[j] * xh + beta_[j]) : xh;
            }
        }
        return out;
    }

    Vec forward_single(const Vec& x) {
        if (x.size() != normalized_shape_) {
            throw std::invalid_argument("LayerNorm::forward_single: feature dimension mismatch");
        }
        return forward(Mat{x})[0];
    }

    Mat backward(const Mat& grad_output) {
        validate_matrix(grad_output, "LayerNorm::backward");
        const std::size_t n = grad_output.size();
        if (x_hat_.size() != n || inv_std_.size() != n) {
            throw std::logic_error("LayerNorm::backward: forward must be called before backward with matching batch size");
        }

        Mat grad_input(n, Vec(normalized_shape_, 0.0));
        const double d = static_cast<double>(normalized_shape_);

        for (std::size_t i = 0; i < n; ++i) {
            double sum_dxh = 0.0;
            double sum_dxh_xh = 0.0;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double dy = grad_output[i][j];
                if (elementwise_affine_) {
                    grad_beta_[j] += dy;
                    grad_gamma_[j] += dy * x_hat_[i][j];
                }
                const double dxh = elementwise_affine_ ? (dy * gamma_[j]) : dy;
                sum_dxh += dxh;
                sum_dxh_xh += dxh * x_hat_[i][j];
            }

            const double scale = inv_std_[i] / d;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double dxh = elementwise_affine_ ? (grad_output[i][j] * gamma_[j]) : grad_output[i][j];
                grad_input[i][j] = scale * (d * dxh - sum_dxh - x_hat_[i][j] * sum_dxh_xh);
            }
        }
        return grad_input;
    }

    Vec backward_single(const Vec& grad_output) {
        if (grad_output.size() != normalized_shape_) {
            throw std::invalid_argument("LayerNorm::backward_single: feature dimension mismatch");
        }
        return backward(Mat{grad_output})[0];
    }

    std::size_t normalized_shape() const noexcept { return normalized_shape_; }
    double eps() const noexcept { return eps_; }
    bool elementwise_affine() const noexcept { return elementwise_affine_; }

    Vec& gamma() noexcept { return gamma_; }
    const Vec& gamma() const noexcept { return gamma_; }
    Vec& beta() noexcept { return beta_; }
    const Vec& beta() const noexcept { return beta_; }
    Vec& grad_gamma() noexcept { return grad_gamma_; }
    const Vec& grad_gamma() const noexcept { return grad_gamma_; }
    Vec& grad_beta() noexcept { return grad_beta_; }
    const Vec& grad_beta() const noexcept { return grad_beta_; }

private:
    void validate_matrix(const Mat& m, const char* caller) const {
        if (m.empty()) {
            throw std::invalid_argument(std::string(caller) + ": input batch cannot be empty");
        }
        for (std::size_t i = 0; i < m.size(); ++i) {
            if (m[i].size() != normalized_shape_) {
                throw std::invalid_argument(std::string(caller) + ": feature dimension mismatch");
            }
        }
    }

    std::size_t normalized_shape_;
    double eps_;
    bool elementwise_affine_;

    Vec gamma_;
    Vec beta_;
    Vec grad_gamma_;
    Vec grad_beta_;

    Mat x_hat_;
    Vec inv_std_;
};

class RMSNorm {
public:
    explicit RMSNorm(std::size_t normalized_shape, double eps = 1e-6, bool elementwise_affine = true)
        : normalized_shape_(normalized_shape),
          eps_(eps),
          elementwise_affine_(elementwise_affine),
          gamma_(elementwise_affine ? normalized_shape : 0, 1.0),
          grad_gamma_(elementwise_affine ? normalized_shape : 0, 0.0) {
        if (normalized_shape_ == 0) {
            throw std::invalid_argument("RMSNorm: normalized_shape must be > 0");
        }
        if (eps_ <= 0.0) {
            throw std::invalid_argument("RMSNorm: eps must be > 0");
        }
    }

    void zero_grad() noexcept {
        std::fill(grad_gamma_.begin(), grad_gamma_.end(), 0.0);
    }

    Mat forward(const Mat& x) {
        validate_matrix(x, "RMSNorm::forward");
        const std::size_t n = x.size();
        const double d = static_cast<double>(normalized_shape_);

        x_norm_.assign(n, Vec(normalized_shape_, 0.0));
        inv_rms_.assign(n, 0.0);
        Mat out(n, Vec(normalized_shape_, 0.0));

        for (std::size_t i = 0; i < n; ++i) {
            double mean_sq = 0.0;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                mean_sq += x[i][j] * x[i][j];
            }
            mean_sq /= d;

            const double inv_rms = 1.0 / std::sqrt(mean_sq + eps_);
            inv_rms_[i] = inv_rms;

            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double xn = x[i][j] * inv_rms;
                x_norm_[i][j] = xn;
                out[i][j] = elementwise_affine_ ? (gamma_[j] * xn) : xn;
            }
        }
        return out;
    }

    Vec forward_single(const Vec& x) {
        if (x.size() != normalized_shape_) {
            throw std::invalid_argument("RMSNorm::forward_single: feature dimension mismatch");
        }
        return forward(Mat{x})[0];
    }

    Mat backward(const Mat& grad_output) {
        validate_matrix(grad_output, "RMSNorm::backward");
        const std::size_t n = grad_output.size();
        if (x_norm_.size() != n || inv_rms_.size() != n) {
            throw std::logic_error("RMSNorm::backward: forward must be called before backward with matching batch size");
        }

        Mat grad_input(n, Vec(normalized_shape_, 0.0));
        const double d = static_cast<double>(normalized_shape_);

        for (std::size_t i = 0; i < n; ++i) {
            double dot = 0.0;
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double dy = grad_output[i][j];
                if (elementwise_affine_) {
                    grad_gamma_[j] += dy * x_norm_[i][j];
                }
                const double dxn = elementwise_affine_ ? (dy * gamma_[j]) : dy;
                dot += dxn * x_norm_[i][j];
            }
            const double mean_dot = dot / d;
            const double inv_rms = inv_rms_[i];
            for (std::size_t j = 0; j < normalized_shape_; ++j) {
                const double dxn = elementwise_affine_ ? (grad_output[i][j] * gamma_[j]) : grad_output[i][j];
                grad_input[i][j] = inv_rms * (dxn - x_norm_[i][j] * mean_dot);
            }
        }
        return grad_input;
    }

    Vec backward_single(const Vec& grad_output) {
        if (grad_output.size() != normalized_shape_) {
            throw std::invalid_argument("RMSNorm::backward_single: feature dimension mismatch");
        }
        return backward(Mat{grad_output})[0];
    }

    std::size_t normalized_shape() const noexcept { return normalized_shape_; }
    double eps() const noexcept { return eps_; }
    bool elementwise_affine() const noexcept { return elementwise_affine_; }

    Vec& gamma() noexcept { return gamma_; }
    const Vec& gamma() const noexcept { return gamma_; }
    Vec& grad_gamma() noexcept { return grad_gamma_; }
    const Vec& grad_gamma() const noexcept { return grad_gamma_; }

private:
    void validate_matrix(const Mat& m, const char* caller) const {
        if (m.empty()) {
            throw std::invalid_argument(std::string(caller) + ": input batch cannot be empty");
        }
        for (std::size_t i = 0; i < m.size(); ++i) {
            if (m[i].size() != normalized_shape_) {
                throw std::invalid_argument(std::string(caller) + ": feature dimension mismatch");
            }
        }
    }

    std::size_t normalized_shape_;
    double eps_;
    bool elementwise_affine_;

    Vec gamma_;
    Vec grad_gamma_;

    Mat x_norm_;
    Vec inv_rms_;
};

}
