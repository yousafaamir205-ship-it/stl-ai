#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ai::linear_regression {

inline std::vector<double> solve_linear_system(std::vector<std::vector<double>> a, std::vector<double> b) {
    const std::size_t n = a.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t pivot = col;
        double max_val = std::abs(a[col][col]);
        for (std::size_t row = col + 1; row < n; ++row) {
            if (std::abs(a[row][col]) > max_val) {
                max_val = std::abs(a[row][col]);
                pivot = row;
            }
        }
        if (max_val < 1e-12) {
            throw std::runtime_error("Singular matrix in normal equation");
        }
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            std::swap(b[pivot], b[col]);
        }
        const double diag = a[col][col];
        for (std::size_t j = col; j < n; ++j) {
            a[col][j] /= diag;
        }
        b[col] /= diag;
        for (std::size_t row = 0; row < n; ++row) {
            if (row == col) continue;
            const double factor = a[row][col];
            for (std::size_t j = col; j < n; ++j) {
                a[row][j] -= factor * a[col][j];
            }
            b[row] -= factor * b[col];
        }
    }
    return b;
}

class LinearRegression {
public:
    LinearRegression(bool fit_intercept = true, bool use_gradient_descent = false, double lr = 0.01, std::size_t max_iter = 1000)
        : fit_intercept_(fit_intercept),
          use_gd_(use_gradient_descent),
          lr_(lr),
          max_iter_(max_iter),
          intercept_(0.0) {}

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and have matching row counts");
        }
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        if (d == 0) {
            throw std::invalid_argument("Features must be non-empty");
        }
        for (const auto& row : X) {
            if (row.size() != d) throw std::invalid_argument("Inconsistent feature count in X");
        }

        if (!use_gd_) {
            const std::size_t cols = fit_intercept_ ? (d + 1) : d;
            std::vector<std::vector<double>> xtx(cols, std::vector<double>(cols, 0.0));
            std::vector<double> xty(cols, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < cols; ++j) {
                    const double x_ij = (fit_intercept_ && j == d) ? 1.0 : X[i][j];
                    xty[j] += x_ij * y[i];
                    for (std::size_t k = 0; k < cols; ++k) {
                        const double x_ik = (fit_intercept_ && k == d) ? 1.0 : X[i][k];
                        xtx[j][k] += x_ij * x_ik;
                    }
                }
            }
            for (std::size_t j = 0; j < cols; ++j) {
                xtx[j][j] += 1e-10;
            }
            auto theta = solve_linear_system(std::move(xtx), std::move(xty));
            weights_.assign(theta.begin(), theta.begin() + static_cast<std::ptrdiff_t>(d));
            intercept_ = fit_intercept_ ? theta[d] : 0.0;
        } else {
            weights_.assign(d, 0.0);
            intercept_ = 0.0;
            for (std::size_t iter = 0; iter < max_iter_; ++iter) {
                std::vector<double> grad_w(d, 0.0);
                double grad_b = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    double pred = intercept_;
                    for (std::size_t j = 0; j < d; ++j) pred += weights_[j] * X[i][j];
                    const double err = pred - y[i];
                    for (std::size_t j = 0; j < d; ++j) grad_w[j] += err * X[i][j];
                    grad_b += err;
                }
                const double scale = 2.0 / static_cast<double>(n);
                for (std::size_t j = 0; j < d; ++j) weights_[j] -= lr_ * scale * grad_w[j];
                if (fit_intercept_) intercept_ -= lr_ * scale * grad_b;
            }
        }
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (weights_.empty()) throw std::runtime_error("Model must be fitted before predict");
        std::vector<double> preds(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != weights_.size()) throw std::invalid_argument("Feature count mismatch");
            double sum = intercept_;
            for (std::size_t j = 0; j < weights_.size(); ++j) sum += X[i][j] * weights_[j];
            preds[i] = sum;
        }
        return preds;
    }

    double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const {
        auto preds = predict(X);
        double mean_y = 0.0;
        for (double v : y) mean_y += v;
        mean_y /= static_cast<double>(y.size());
        double ss_res = 0.0;
        double ss_tot = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double d_res = y[i] - preds[i];
            const double d_tot = y[i] - mean_y;
            ss_res += d_res * d_res;
            ss_tot += d_tot * d_tot;
        }
        return ss_tot == 0.0 ? 1.0 : (1.0 - ss_res / ss_tot);
    }

    const std::vector<double>& weights() const { return weights_; }
    double intercept() const { return intercept_; }

private:
    bool fit_intercept_;
    bool use_gd_;
    double lr_;
    std::size_t max_iter_;
    std::vector<double> weights_;
    double intercept_;
};

class RidgeRegression {
public:
    explicit RidgeRegression(double alpha = 1.0, bool fit_intercept = true)
        : alpha_(alpha), fit_intercept_(fit_intercept), intercept_(0.0) {
        if (alpha_ < 0.0) throw std::invalid_argument("alpha must be non-negative");
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        if (X.empty() || X.size() != y.size()) throw std::invalid_argument("Invalid X or y");
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        const std::size_t cols = fit_intercept_ ? (d + 1) : d;
        std::vector<std::vector<double>> xtx(cols, std::vector<double>(cols, 0.0));
        std::vector<double> xty(cols, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < cols; ++j) {
                const double x_ij = (fit_intercept_ && j == d) ? 1.0 : X[i][j];
                xty[j] += x_ij * y[i];
                for (std::size_t k = 0; k < cols; ++k) {
                    const double x_ik = (fit_intercept_ && k == d) ? 1.0 : X[i][k];
                    xtx[j][k] += x_ij * x_ik;
                }
            }
        }
        for (std::size_t j = 0; j < d; ++j) {
            xtx[j][j] += alpha_;
        }
        if (fit_intercept_) {
            xtx[d][d] += 1e-10;
        }
        auto theta = solve_linear_system(std::move(xtx), std::move(xty));
        weights_.assign(theta.begin(), theta.begin() + static_cast<std::ptrdiff_t>(d));
        intercept_ = fit_intercept_ ? theta[d] : 0.0;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (weights_.empty()) throw std::runtime_error("Model must be fitted before predict");
        std::vector<double> preds(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            double sum = intercept_;
            for (std::size_t j = 0; j < weights_.size(); ++j) sum += X[i][j] * weights_[j];
            preds[i] = sum;
        }
        return preds;
    }

    const std::vector<double>& weights() const { return weights_; }
    double intercept() const { return intercept_; }

private:
    double alpha_;
    bool fit_intercept_;
    std::vector<double> weights_;
    double intercept_;
};

class LassoRegression {
public:
    explicit LassoRegression(double alpha = 0.1, std::size_t max_iter = 1000, double tol = 1e-6, bool fit_intercept = true)
        : alpha_(alpha), max_iter_(max_iter), tol_(tol), fit_intercept_(fit_intercept), intercept_(0.0) {
        if (alpha_ < 0.0) throw std::invalid_argument("alpha must be non-negative");
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        if (X.empty() || X.size() != y.size()) throw std::invalid_argument("Invalid X or y");
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        weights_.assign(d, 0.0);
        intercept_ = 0.0;

        std::vector<double> col_norm_sq(d, 0.0);
        for (std::size_t j = 0; j < d; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                col_norm_sq[j] += X[i][j] * X[i][j];
            }
        }

        for (std::size_t iter = 0; iter < max_iter_; ++iter) {
            double max_change = 0.0;
            if (fit_intercept_) {
                double sum_res = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    double wx = 0.0;
                    for (std::size_t k = 0; k < d; ++k) wx += weights_[k] * X[i][k];
                    sum_res += (y[i] - wx);
                }
                const double new_b = sum_res / static_cast<double>(n);
                max_change = std::max(max_change, std::abs(new_b - intercept_));
                intercept_ = new_b;
            }
            for (std::size_t j = 0; j < d; ++j) {
                if (col_norm_sq[j] < 1e-12) continue;
                double rho = 0.0;
                for (std::size_t i = 0; i < n; ++i) {
                    double pred_without_j = intercept_;
                    for (std::size_t k = 0; k < d; ++k) {
                        if (k != j) pred_without_j += weights_[k] * X[i][k];
                    }
                    rho += X[i][j] * (y[i] - pred_without_j);
                }
                const double thresh = alpha_ * static_cast<double>(n);
                double new_w = 0.0;
                if (rho < -thresh) new_w = (rho + thresh) / col_norm_sq[j];
                else if (rho > thresh) new_w = (rho - thresh) / col_norm_sq[j];
                max_change = std::max(max_change, std::abs(new_w - weights_[j]));
                weights_[j] = new_w;
            }
            if (max_change < tol_) break;
        }
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (weights_.empty()) throw std::runtime_error("Model must be fitted before predict");
        std::vector<double> preds(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            double sum = intercept_;
            for (std::size_t j = 0; j < weights_.size(); ++j) sum += X[i][j] * weights_[j];
            preds[i] = sum;
        }
        return preds;
    }

    const std::vector<double>& weights() const { return weights_; }
    double intercept() const { return intercept_; }

private:
    double alpha_;
    std::size_t max_iter_;
    double tol_;
    bool fit_intercept_;
    std::vector<double> weights_;
    double intercept_;
};

}
