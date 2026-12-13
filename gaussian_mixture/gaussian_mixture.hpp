#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::gaussian_mixture {

class GaussianMixture {
public:
    GaussianMixture(std::size_t n_components,
                    std::size_t max_iter = 100,
                    double tol = 1e-4,
                    double reg_covar = 1e-6,
                    std::uint64_t seed = 42)
        : n_components_(n_components),
          max_iter_(max_iter),
          tol_(tol),
          reg_covar_(reg_covar),
          seed_(seed),
          n_features_(0),
          log_likelihood_(0.0) {
        if (n_components_ == 0 || reg_covar_ <= 0.0) {
            throw std::invalid_argument("n_components and reg_covar must be positive");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        if (X.empty() || X.size() < n_components_) {
            throw std::invalid_argument("X must have at least n_components samples");
        }
        const std::size_t n = X.size();
        n_features_ = X[0].size();
        if (n_features_ == 0) throw std::invalid_argument("Feature dimension must be positive");
        for (const auto& row : X) {
            if (row.size() != n_features_) throw std::invalid_argument("Inconsistent feature dimensions");
        }

        std::mt19937_64 rng(seed_);
        std::vector<std::size_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) idx[i] = i;
        std::shuffle(idx.begin(), idx.end(), rng);

        weights_.assign(n_components_, 1.0 / static_cast<double>(n_components_));
        means_.resize(n_components_);
        variances_.assign(n_components_, std::vector<double>(n_features_, 1.0));
        for (std::size_t k = 0; k < n_components_; ++k) {
            means_[k] = X[idx[k]];
        }

        std::vector<std::vector<double>> resp(n, std::vector<double>(n_components_, 0.0));
        double prev_ll = -std::numeric_limits<double>::infinity();

        for (std::size_t iter = 0; iter < max_iter_; ++iter) {
            double total_ll = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                std::vector<double> log_probs(n_components_);
                double max_lp = -std::numeric_limits<double>::infinity();
                for (std::size_t k = 0; k < n_components_; ++k) {
                    log_probs[k] = std::log(std::max(weights_[k], 1e-12)) + log_gaussian_diag(X[i], means_[k], variances_[k]);
                    if (log_probs[k] > max_lp) max_lp = log_probs[k];
                }
                double sum_exp = 0.0;
                for (std::size_t k = 0; k < n_components_; ++k) {
                    resp[i][k] = std::exp(log_probs[k] - max_lp);
                    sum_exp += resp[i][k];
                }
                const double log_norm = max_lp + std::log(std::max(sum_exp, 1e-300));
                total_ll += log_norm;
                for (std::size_t k = 0; k < n_components_; ++k) {
                    resp[i][k] /= sum_exp;
                }
            }

            log_likelihood_ = total_ll;
            if (std::abs(total_ll - prev_ll) < tol_) {
                break;
            }
            prev_ll = total_ll;

            for (std::size_t k = 0; k < n_components_; ++k) {
                double nk = 0.0;
                for (std::size_t i = 0; i < n; ++i) nk += resp[i][k];
                nk = std::max(nk, 1e-10);
                weights_[k] = nk / static_cast<double>(n);

                std::fill(means_[k].begin(), means_[k].end(), 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t d = 0; d < n_features_; ++d) {
                        means_[k][d] += resp[i][k] * X[i][d];
                    }
                }
                for (std::size_t d = 0; d < n_features_; ++d) {
                    means_[k][d] /= nk;
                }

                std::fill(variances_[k].begin(), variances_[k].end(), 0.0);
                for (std::size_t i = 0; i < n; ++i) {
                    for (std::size_t d = 0; d < n_features_; ++d) {
                        const double diff = X[i][d] - means_[k][d];
                        variances_[k][d] += resp[i][k] * diff * diff;
                    }
                }
                for (std::size_t d = 0; d < n_features_; ++d) {
                    variances_[k][d] = variances_[k][d] / nk + reg_covar_;
                }
            }
        }
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        if (means_.empty()) throw std::runtime_error("Model must be fitted first");
        std::vector<std::vector<double>> probs(X.size(), std::vector<double>(n_components_));
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != n_features_) throw std::invalid_argument("Feature count mismatch");
            double max_lp = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < n_components_; ++k) {
                probs[i][k] = std::log(std::max(weights_[k], 1e-12)) + log_gaussian_diag(X[i], means_[k], variances_[k]);
                if (probs[i][k] > max_lp) max_lp = probs[i][k];
            }
            double sum_exp = 0.0;
            for (std::size_t k = 0; k < n_components_; ++k) {
                probs[i][k] = std::exp(probs[i][k] - max_lp);
                sum_exp += probs[i][k];
            }
            for (std::size_t k = 0; k < n_components_; ++k) probs[i][k] /= sum_exp;
        }
        return probs;
    }

    std::vector<std::size_t> predict(const std::vector<std::vector<double>>& X) const {
        auto probs = predict_proba(X);
        std::vector<std::size_t> labels(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            labels[i] = static_cast<std::size_t>(
                std::distance(probs[i].begin(), std::max_element(probs[i].begin(), probs[i].end())));
        }
        return labels;
    }

    std::vector<double> score_samples(const std::vector<std::vector<double>>& X) const {
        if (means_.empty()) throw std::runtime_error("Model must be fitted first");
        std::vector<double> scores(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            std::vector<double> lp(n_components_);
            double max_lp = -std::numeric_limits<double>::infinity();
            for (std::size_t k = 0; k < n_components_; ++k) {
                lp[k] = std::log(std::max(weights_[k], 1e-12)) + log_gaussian_diag(X[i], means_[k], variances_[k]);
                if (lp[k] > max_lp) max_lp = lp[k];
            }
            double sum_exp = 0.0;
            for (std::size_t k = 0; k < n_components_; ++k) sum_exp += std::exp(lp[k] - max_lp);
            scores[i] = max_lp + std::log(std::max(sum_exp, 1e-300));
        }
        return scores;
    }

    double aic(std::size_t n_samples) const {
        const std::size_t n_params = (n_components_ - 1) + 2 * n_components_ * n_features_;
        return 2.0 * static_cast<double>(n_params) - 2.0 * log_likelihood_;
    }

    double bic(std::size_t n_samples) const {
        const std::size_t n_params = (n_components_ - 1) + 2 * n_components_ * n_features_;
        return static_cast<double>(n_params) * std::log(static_cast<double>(n_samples)) - 2.0 * log_likelihood_;
    }

    const std::vector<double>& weights() const { return weights_; }
    const std::vector<std::vector<double>>& means() const { return means_; }
    const std::vector<std::vector<double>>& variances() const { return variances_; }
    double log_likelihood() const { return log_likelihood_; }

private:
    double log_gaussian_diag(const std::vector<double>& x,
                             const std::vector<double>& mean,
                             const std::vector<double>& var) const {
        constexpr double log_2pi = 1.8378770664093453;
        double sum = 0.0;
        for (std::size_t d = 0; d < n_features_; ++d) {
            const double diff = x[d] - mean[d];
            sum += log_2pi + std::log(var[d]) + (diff * diff) / var[d];
        }
        return -0.5 * sum;
    }

    std::size_t n_components_;
    std::size_t max_iter_;
    double tol_;
    double reg_covar_;
    std::uint64_t seed_;
    std::size_t n_features_;
    std::vector<double> weights_;
    std::vector<std::vector<double>> means_;
    std::vector<std::vector<double>> variances_;
    double log_likelihood_;
};

}
