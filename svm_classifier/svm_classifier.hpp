#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::svm_classifier {

enum class KernelType {
    Linear,
    RBF,
    Polynomial
};

class SVC {
public:
    SVC(double C = 1.0,
        KernelType kernel = KernelType::RBF,
        double gamma = -1.0,
        int degree = 3,
        double coef0 = 0.0,
        double tol = 1e-3,
        std::size_t max_passes = 10,
        std::size_t max_iter = 20000,
        unsigned int random_state = 42)
        : C_(C),
          kernel_(kernel),
          gamma_(gamma),
          degree_(degree),
          coef0_(coef0),
          tol_(tol),
          max_passes_(max_passes),
          max_iter_(max_iter),
          random_state_(random_state) {
        if (C_ <= 0.0 || !std::isfinite(C_)) {
            throw std::invalid_argument("C must be positive and finite");
        }
        if (degree_ < 1) {
            throw std::invalid_argument("degree must be at least 1");
        }
        if (tol_ <= 0.0 || !std::isfinite(tol_)) {
            throw std::invalid_argument("tol must be positive and finite");
        }
        if (max_passes_ == 0 || max_iter_ == 0) {
            throw std::invalid_argument("max_passes and max_iter must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
        if (X.empty() || X.size() != y.size() || X[0].empty()) {
            throw std::invalid_argument("Invalid training data X or y");
        }
        n_features_ = X[0].size();
        const std::size_t n_samples = X.size();
        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Inconsistent feature count in X");
            }
            for (double v : row) {
                if (!std::isfinite(v)) {
                    throw std::invalid_argument("Input features must be finite");
                }
            }
        }

        classes_ = y;
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        if (classes_.size() != 2) {
            throw std::invalid_argument("SVC supports strictly binary classification");
        }

        std::vector<double> y_bin(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            y_bin[i] = (y[i] == classes_[1]) ? 1.0 : -1.0;
        }

        if (gamma_ <= 0.0) {
            double total_mean = 0.0;
            const double total_count = static_cast<double>(n_samples * n_features_);
            for (const auto& row : X) {
                for (double v : row) {
                    total_mean += v;
                }
            }
            total_mean /= total_count;
            double var = 0.0;
            for (const auto& row : X) {
                for (double v : row) {
                    double d = v - total_mean;
                    var += d * d;
                }
            }
            var /= total_count;
            effective_gamma_ = (var > 1e-12)
                                   ? (1.0 / (static_cast<double>(n_features_) * var))
                                   : (1.0 / static_cast<double>(n_features_));
        } else {
            effective_gamma_ = gamma_;
        }

        std::vector<std::vector<double>> K(n_samples, std::vector<double>(n_samples, 0.0));
        for (std::size_t i = 0; i < n_samples; ++i) {
            K[i][i] = compute_kernel(X[i], X[i]);
            for (std::size_t j = i + 1; j < n_samples; ++j) {
                double val = compute_kernel(X[i], X[j]);
                K[i][j] = val;
                K[j][i] = val;
            }
        }

        std::vector<double> alphas(n_samples, 0.0);
        double b = 0.0;
        std::vector<double> errors(n_samples, 0.0);
        for (std::size_t i = 0; i < n_samples; ++i) {
            errors[i] = -y_bin[i];
        }

        std::mt19937 rng(random_state_);
        std::uniform_int_distribution<std::size_t> dist(0, n_samples - 1);

        std::size_t passes = 0;
        std::size_t iter = 0;

        while (passes < max_passes_ && iter < max_iter_) {
            std::size_t num_changed = 0;
            for (std::size_t i = 0; i < n_samples && iter < max_iter_; ++i) {
                ++iter;
                double f_i = b;
                for (std::size_t k = 0; k < n_samples; ++k) {
                    if (alphas[k] > 0.0) {
                        f_i += alphas[k] * y_bin[k] * K[k][i];
                    }
                }
                const double E_i = f_i - y_bin[i];
                errors[i] = E_i;

                if ((y_bin[i] * E_i < -tol_ && alphas[i] < C_) ||
                    (y_bin[i] * E_i > tol_ && alphas[i] > 0.0)) {
                    if (n_samples < 2) {
                        continue;
                    }
                    std::size_t j = dist(rng);
                    if (j == i) {
                        j = (i + 1) % n_samples;
                    }

                    double f_j = b;
                    for (std::size_t k = 0; k < n_samples; ++k) {
                        if (alphas[k] > 0.0) {
                            f_j += alphas[k] * y_bin[k] * K[k][j];
                        }
                    }
                    const double E_j = f_j - y_bin[j];
                    errors[j] = E_j;

                    const double alpha_i_old = alphas[i];
                    const double alpha_j_old = alphas[j];

                    double L = 0.0;
                    double H = C_;
                    if (y_bin[i] != y_bin[j]) {
                        L = std::max(0.0, alpha_j_old - alpha_i_old);
                        H = std::min(C_, C_ + alpha_j_old - alpha_i_old);
                    } else {
                        L = std::max(0.0, alpha_i_old + alpha_j_old - C_);
                        H = std::min(C_, alpha_i_old + alpha_j_old);
                    }
                    if (H - L <= 1e-12) {
                        continue;
                    }

                    const double eta = K[i][i] + K[j][j] - 2.0 * K[i][j];
                    if (eta <= 1e-12) {
                        continue;
                    }

                    double alpha_j_new = alpha_j_old + y_bin[j] * (E_i - E_j) / eta;
                    if (alpha_j_new > H) {
                        alpha_j_new = H;
                    } else if (alpha_j_new < L) {
                        alpha_j_new = L;
                    }

                    if (std::abs(alpha_j_new - alpha_j_old) < 1e-7) {
                        continue;
                    }

                    const double alpha_i_new = alpha_i_old + y_bin[i] * y_bin[j] * (alpha_j_old - alpha_j_new);

                    const double b1 = b - E_i - y_bin[i] * (alpha_i_new - alpha_i_old) * K[i][i] -
                                      y_bin[j] * (alpha_j_new - alpha_j_old) * K[i][j];
                    const double b2 = b - E_j - y_bin[i] * (alpha_i_new - alpha_i_old) * K[i][j] -
                                      y_bin[j] * (alpha_j_new - alpha_j_old) * K[j][j];

                    if (alpha_i_new > 0.0 && alpha_i_new < C_) {
                        b = b1;
                    } else if (alpha_j_new > 0.0 && alpha_j_new < C_) {
                        b = b2;
                    } else {
                        b = 0.5 * (b1 + b2);
                    }

                    alphas[i] = alpha_i_new;
                    alphas[j] = alpha_j_new;
                    ++num_changed;
                }
            }
            if (num_changed == 0) {
                ++passes;
            } else {
                passes = 0;
            }
        }

        support_vectors_.clear();
        support_dual_coef_.clear();
        for (std::size_t i = 0; i < n_samples; ++i) {
            if (alphas[i] > 1e-10) {
                support_vectors_.push_back(X[i]);
                support_dual_coef_.push_back(alphas[i] * y_bin[i]);
            }
        }
        intercept_ = b;
        fitted_ = true;
    }

    std::vector<double> decision_function(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("SVC is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        std::vector<double> scores;
        scores.reserve(X.size());
        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in decision_function");
            }
            double val = intercept_;
            for (std::size_t i = 0; i < support_vectors_.size(); ++i) {
                val += support_dual_coef_[i] * compute_kernel(support_vectors_[i], row);
            }
            scores.push_back(val);
        }
        return scores;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto scores = decision_function(X);
        std::vector<int> preds;
        preds.reserve(scores.size());
        for (double s : scores) {
            preds.push_back(s >= 0.0 ? classes_[1] : classes_[0]);
        }
        return preds;
    }

    double accuracy(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const {
        if (X.size() != y.size()) {
            throw std::invalid_argument("X and y must have the same number of samples");
        }
        auto preds = predict(X);
        std::size_t correct = 0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            if (preds[i] == y[i]) {
                ++correct;
            }
        }
        return static_cast<double>(correct) / static_cast<double>(y.size());
    }

    const std::vector<int>& classes() const {
        if (!fitted_) {
            throw std::runtime_error("SVC is not fitted");
        }
        return classes_;
    }

    const std::vector<std::vector<double>>& support_vectors() const {
        if (!fitted_) {
            throw std::runtime_error("SVC is not fitted");
        }
        return support_vectors_;
    }

    const std::vector<double>& support_dual_coef() const {
        if (!fitted_) {
            throw std::runtime_error("SVC is not fitted");
        }
        return support_dual_coef_;
    }

    double intercept() const {
        if (!fitted_) {
            throw std::runtime_error("SVC is not fitted");
        }
        return intercept_;
    }

    double effective_gamma() const {
        return effective_gamma_;
    }

private:
    double C_;
    KernelType kernel_;
    double gamma_;
    int degree_;
    double coef0_;
    double tol_;
    std::size_t max_passes_;
    std::size_t max_iter_;
    unsigned int random_state_;

    bool fitted_ = false;
    std::size_t n_features_ = 0;
    double effective_gamma_ = 1.0;
    double intercept_ = 0.0;
    std::vector<int> classes_;
    std::vector<std::vector<double>> support_vectors_;
    std::vector<double> support_dual_coef_;

    double compute_kernel(const std::vector<double>& a, const std::vector<double>& b) const {
        if (kernel_ == KernelType::Linear) {
            double dot = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                dot += a[i] * b[i];
            }
            return dot;
        } else if (kernel_ == KernelType::RBF) {
            double sq_dist = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                double d = a[i] - b[i];
                sq_dist += d * d;
            }
            return std::exp(-effective_gamma_ * sq_dist);
        } else {
            double dot = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                dot += a[i] * b[i];
            }
            return std::pow(effective_gamma_ * dot + coef0_, static_cast<double>(degree_));
        }
    }
};

}
