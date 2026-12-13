#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ai::logistic_regression {

inline double sigmoid(double z) {
    return (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z))) : (std::exp(z) / (1.0 + std::exp(z)));
}

class LogisticRegression {
public:
    LogisticRegression(double lr = 0.1,
                       std::size_t max_iter = 1000,
                       double l2_reg = 0.0,
                       double tol = 1e-6)
        : lr_(lr), max_iter_(max_iter), l2_reg_(l2_reg), tol_(tol), bias_(0.0) {
        if (lr_ <= 0.0 || l2_reg_ < 0.0) {
            throw std::invalid_argument("lr must be positive and l2_reg non-negative");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("X and y must be non-empty and match in size");
        }
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        weights_.assign(d, 0.0);
        bias_ = 0.0;

        for (std::size_t iter = 0; iter < max_iter_; ++iter) {
            std::vector<double> grad_w(d, 0.0);
            double grad_b = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                if (X[i].size() != d) throw std::invalid_argument("Inconsistent feature dimensions");
                double z = bias_;
                for (std::size_t j = 0; j < d; ++j) z += weights_[j] * X[i][j];
                const double p = sigmoid(z);
                const double diff = p - static_cast<double>(y[i]);
                for (std::size_t j = 0; j < d; ++j) grad_w[j] += diff * X[i][j];
                grad_b += diff;
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            double max_step = 0.0;
            for (std::size_t j = 0; j < d; ++j) {
                const double g = grad_w[j] * inv_n + l2_reg_ * weights_[j];
                const double step = lr_ * g;
                weights_[j] -= step;
                max_step = std::max(max_step, std::abs(step));
            }
            const double step_b = lr_ * grad_b * inv_n;
            bias_ -= step_b;
            max_step = std::max(max_step, std::abs(step_b));
            if (max_step < tol_) break;
        }
    }

    std::vector<double> predict_proba(const std::vector<std::vector<double>>& X) const {
        if (weights_.empty()) throw std::runtime_error("Model must be fitted first");
        std::vector<double> probs(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != weights_.size()) throw std::invalid_argument("Feature count mismatch");
            double z = bias_;
            for (std::size_t j = 0; j < weights_.size(); ++j) z += weights_[j] * X[i][j];
            probs[i] = sigmoid(z);
        }
        return probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X, double threshold = 0.5) const {
        auto probs = predict_proba(X);
        std::vector<int> preds(probs.size());
        for (std::size_t i = 0; i < probs.size(); ++i) {
            preds[i] = (probs[i] >= threshold) ? 1 : 0;
        }
        return preds;
    }

    double accuracy(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const {
        auto preds = predict(X);
        if (preds.size() != y.size() || y.empty()) throw std::invalid_argument("Size mismatch");
        std::size_t correct = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            if (preds[i] == y[i]) ++correct;
        }
        return static_cast<double>(correct) / static_cast<double>(y.size());
    }

    const std::vector<double>& weights() const { return weights_; }
    double bias() const { return bias_; }

private:
    double lr_;
    std::size_t max_iter_;
    double l2_reg_;
    double tol_;
    std::vector<double> weights_;
    double bias_;
};

class SoftmaxRegression {
public:
    SoftmaxRegression(std::size_t num_classes,
                      double lr = 0.1,
                      std::size_t max_iter = 1000,
                      double l2_reg = 0.0)
        : num_classes_(num_classes), lr_(lr), max_iter_(max_iter), l2_reg_(l2_reg), n_features_(0) {
        if (num_classes_ < 2 || lr_ <= 0.0 || l2_reg_ < 0.0) {
            throw std::invalid_argument("Invalid SoftmaxRegression hyperparameters");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<std::size_t>& y) {
        if (X.empty() || X.size() != y.size()) throw std::invalid_argument("Invalid X or y");
        const std::size_t n = X.size();
        n_features_ = X[0].size();
        weights_.assign(num_classes_ * n_features_, 0.0);
        bias_.assign(num_classes_, 0.0);

        for (std::size_t iter = 0; iter < max_iter_; ++iter) {
            std::vector<double> grad_w(num_classes_ * n_features_, 0.0);
            std::vector<double> grad_b(num_classes_, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                if (y[i] >= num_classes_) throw std::invalid_argument("Class label out of range");
                std::vector<double> logits(num_classes_, 0.0);
                double max_l = -1e18;
                for (std::size_t c = 0; c < num_classes_; ++c) {
                    double z = bias_[c];
                    for (std::size_t j = 0; j < n_features_; ++j) z += weights_[c * n_features_ + j] * X[i][j];
                    logits[c] = z;
                    if (z > max_l) max_l = z;
                }
                double sum_exp = 0.0;
                for (std::size_t c = 0; c < num_classes_; ++c) {
                    logits[c] = std::exp(logits[c] - max_l);
                    sum_exp += logits[c];
                }
                for (std::size_t c = 0; c < num_classes_; ++c) {
                    const double prob = logits[c] / sum_exp;
                    const double diff = prob - (c == y[i] ? 1.0 : 0.0);
                    grad_b[c] += diff;
                    for (std::size_t j = 0; j < n_features_; ++j) {
                        grad_w[c * n_features_ + j] += diff * X[i][j];
                    }
                }
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            for (std::size_t c = 0; c < num_classes_; ++c) {
                bias_[c] -= lr_ * grad_b[c] * inv_n;
                for (std::size_t j = 0; j < n_features_; ++j) {
                    const std::size_t idx = c * n_features_ + j;
                    weights_[idx] -= lr_ * (grad_w[idx] * inv_n + l2_reg_ * weights_[idx]);
                }
            }
        }
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        if (weights_.empty()) throw std::runtime_error("Model must be fitted first");
        std::vector<std::vector<double>> probs(X.size(), std::vector<double>(num_classes_));
        for (std::size_t i = 0; i < X.size(); ++i) {
            double max_l = -1e18;
            for (std::size_t c = 0; c < num_classes_; ++c) {
                double z = bias_[c];
                for (std::size_t j = 0; j < n_features_; ++j) z += weights_[c * n_features_ + j] * X[i][j];
                probs[i][c] = z;
                if (z > max_l) max_l = z;
            }
            double sum_exp = 0.0;
            for (std::size_t c = 0; c < num_classes_; ++c) {
                probs[i][c] = std::exp(probs[i][c] - max_l);
                sum_exp += probs[i][c];
            }
            for (std::size_t c = 0; c < num_classes_; ++c) probs[i][c] /= sum_exp;
        }
        return probs;
    }

    std::vector<std::size_t> predict(const std::vector<std::vector<double>>& X) const {
        auto probs = predict_proba(X);
        std::vector<std::size_t> preds(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            preds[i] = static_cast<std::size_t>(
                std::distance(probs[i].begin(), std::max_element(probs[i].begin(), probs[i].end())));
        }
        return preds;
    }

private:
    std::size_t num_classes_;
    double lr_;
    std::size_t max_iter_;
    double l2_reg_;
    std::size_t n_features_;
    std::vector<double> weights_;
    std::vector<double> bias_;
};

}
