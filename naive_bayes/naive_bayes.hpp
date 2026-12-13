#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ai::naive_bayes {

namespace detail {

inline std::vector<double> log_sum_exp_normalize(const std::vector<double>& log_probs) {
    double max_lp = *std::max_element(log_probs.begin(), log_probs.end());
    double sum_exp = 0.0;
    for (double lp : log_probs) {
        sum_exp += std::exp(lp - max_lp);
    }
    double log_norm = max_lp + std::log(sum_exp);
    std::vector<double> out(log_probs.size());
    for (std::size_t i = 0; i < log_probs.size(); ++i) {
        out[i] = log_probs[i] - log_norm;
    }
    return out;
}

}

class GaussianNB {
public:
    explicit GaussianNB(double var_smoothing = 1e-9) : var_smoothing_(var_smoothing) {
        if (var_smoothing_ < 0.0 || !std::isfinite(var_smoothing_)) {
            throw std::invalid_argument("var_smoothing must be non-negative and finite");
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
        const std::size_t n_classes = classes_.size();

        std::vector<double> global_mean(n_features_, 0.0);
        for (const auto& row : X) {
            for (std::size_t j = 0; j < n_features_; ++j) {
                global_mean[j] += row[j];
            }
        }
        for (std::size_t j = 0; j < n_features_; ++j) {
            global_mean[j] /= static_cast<double>(n_samples);
        }
        double max_global_var = 0.0;
        for (std::size_t j = 0; j < n_features_; ++j) {
            double v = 0.0;
            for (const auto& row : X) {
                double d = row[j] - global_mean[j];
                v += d * d;
            }
            v /= static_cast<double>(n_samples);
            if (v > max_global_var) {
                max_global_var = v;
            }
        }
        const double epsilon = var_smoothing_ * (max_global_var > 0.0 ? max_global_var : 1.0);

        std::vector<std::size_t> class_counts(n_classes, 0);
        theta_.assign(n_classes, std::vector<double>(n_features_, 0.0));
        var_.assign(n_classes, std::vector<double>(n_features_, 0.0));

        for (std::size_t i = 0; i < n_samples; ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            std::size_t c = static_cast<std::size_t>(std::distance(classes_.begin(), it));
            ++class_counts[c];
            for (std::size_t j = 0; j < n_features_; ++j) {
                theta_[c][j] += X[i][j];
            }
        }
        for (std::size_t c = 0; c < n_classes; ++c) {
            double inv_c = 1.0 / static_cast<double>(class_counts[c]);
            for (std::size_t j = 0; j < n_features_; ++j) {
                theta_[c][j] *= inv_c;
            }
        }
        for (std::size_t i = 0; i < n_samples; ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            std::size_t c = static_cast<std::size_t>(std::distance(classes_.begin(), it));
            for (std::size_t j = 0; j < n_features_; ++j) {
                double d = X[i][j] - theta_[c][j];
                var_[c][j] += d * d;
            }
        }
        class_priors_.resize(n_classes);
        class_log_prior_.resize(n_classes);
        for (std::size_t c = 0; c < n_classes; ++c) {
            class_priors_[c] = static_cast<double>(class_counts[c]) / static_cast<double>(n_samples);
            class_log_prior_[c] = std::log(class_priors_[c]);
            double inv_c = 1.0 / static_cast<double>(class_counts[c]);
            for (std::size_t j = 0; j < n_features_; ++j) {
                var_[c][j] = var_[c][j] * inv_c + epsilon;
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("GaussianNB is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        constexpr double two_pi = 6.28318530717958647692;
        const std::size_t n_classes = classes_.size();
        std::vector<std::vector<double>> log_probs;
        log_probs.reserve(X.size());

        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict_log_proba");
            }
            std::vector<double> joint(n_classes);
            for (std::size_t c = 0; c < n_classes; ++c) {
                double lp = class_log_prior_[c];
                for (std::size_t j = 0; j < n_features_; ++j) {
                    double v = var_[c][j];
                    double d = row[j] - theta_[c][j];
                    lp -= 0.5 * std::log(two_pi * v) + 0.5 * (d * d) / v;
                }
                joint[c] = lp;
            }
            log_probs.push_back(detail::log_sum_exp_normalize(joint));
        }
        return log_probs;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        for (auto& row : log_probs) {
            for (double& v : row) {
                v = std::exp(v);
            }
        }
        return log_probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        std::vector<int> preds;
        preds.reserve(log_probs.size());
        for (const auto& lp : log_probs) {
            auto best = std::max_element(lp.begin(), lp.end());
            std::size_t idx = static_cast<std::size_t>(std::distance(lp.begin(), best));
            preds.push_back(classes_[idx]);
        }
        return preds;
    }

    double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const {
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
        return classes_;
    }

    const std::vector<double>& class_priors() const {
        return class_priors_;
    }

    const std::vector<std::vector<double>>& theta() const {
        return theta_;
    }

    const std::vector<std::vector<double>>& var() const {
        return var_;
    }

private:
    double var_smoothing_;
    bool fitted_ = false;
    std::size_t n_features_ = 0;
    std::vector<int> classes_;
    std::vector<double> class_priors_;
    std::vector<double> class_log_prior_;
    std::vector<std::vector<double>> theta_;
    std::vector<std::vector<double>> var_;
};

class MultinomialNB {
public:
    MultinomialNB(double alpha = 1.0, bool fit_prior = true)
        : alpha_(alpha), fit_prior_(fit_prior) {
        if (alpha_ < 0.0 || !std::isfinite(alpha_)) {
            throw std::invalid_argument("alpha must be non-negative and finite");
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
                if (!std::isfinite(v) || v < 0.0) {
                    throw std::invalid_argument("MultinomialNB requires finite non-negative features");
                }
            }
        }

        classes_ = y;
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        const std::size_t n_classes = classes_.size();

        std::vector<std::size_t> class_counts(n_classes, 0);
        std::vector<std::vector<double>> feature_counts(n_classes, std::vector<double>(n_features_, 0.0));
        std::vector<double> class_feature_totals(n_classes, 0.0);

        for (std::size_t i = 0; i < n_samples; ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            std::size_t c = static_cast<std::size_t>(std::distance(classes_.begin(), it));
            ++class_counts[c];
            for (std::size_t j = 0; j < n_features_; ++j) {
                feature_counts[c][j] += X[i][j];
                class_feature_totals[c] += X[i][j];
            }
        }

        class_log_prior_.resize(n_classes);
        for (std::size_t c = 0; c < n_classes; ++c) {
            if (fit_prior_) {
                class_log_prior_[c] =
                    std::log(static_cast<double>(class_counts[c]) / static_cast<double>(n_samples));
            } else {
                class_log_prior_[c] = -std::log(static_cast<double>(n_classes));
            }
        }

        const double eff_alpha = std::max(alpha_, 1e-12);
        feature_log_prob_.assign(n_classes, std::vector<double>(n_features_, 0.0));
        for (std::size_t c = 0; c < n_classes; ++c) {
            double denom = class_feature_totals[c] + eff_alpha * static_cast<double>(n_features_);
            for (std::size_t j = 0; j < n_features_; ++j) {
                feature_log_prob_[c][j] = std::log((feature_counts[c][j] + eff_alpha) / denom);
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("MultinomialNB is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        const std::size_t n_classes = classes_.size();
        std::vector<std::vector<double>> log_probs;
        log_probs.reserve(X.size());

        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict_log_proba");
            }
            std::vector<double> joint(n_classes);
            for (std::size_t c = 0; c < n_classes; ++c) {
                double lp = class_log_prior_[c];
                for (std::size_t j = 0; j < n_features_; ++j) {
                    if (row[j] < 0.0 || !std::isfinite(row[j])) {
                        throw std::invalid_argument("MultinomialNB requires finite non-negative features");
                    }
                    lp += row[j] * feature_log_prob_[c][j];
                }
                joint[c] = lp;
            }
            log_probs.push_back(detail::log_sum_exp_normalize(joint));
        }
        return log_probs;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        for (auto& row : log_probs) {
            for (double& v : row) {
                v = std::exp(v);
            }
        }
        return log_probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        std::vector<int> preds;
        preds.reserve(log_probs.size());
        for (const auto& lp : log_probs) {
            auto best = std::max_element(lp.begin(), lp.end());
            std::size_t idx = static_cast<std::size_t>(std::distance(lp.begin(), best));
            preds.push_back(classes_[idx]);
        }
        return preds;
    }

    double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const {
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
        return classes_;
    }

    const std::vector<double>& class_log_prior() const {
        return class_log_prior_;
    }

    const std::vector<std::vector<double>>& feature_log_prob() const {
        return feature_log_prob_;
    }

private:
    double alpha_;
    bool fit_prior_;
    bool fitted_ = false;
    std::size_t n_features_ = 0;
    std::vector<int> classes_;
    std::vector<double> class_log_prior_;
    std::vector<std::vector<double>> feature_log_prob_;
};

class BernoulliNB {
public:
    BernoulliNB(double alpha = 1.0, double binarize = 0.0, bool fit_prior = true)
        : alpha_(alpha), binarize_(binarize), fit_prior_(fit_prior) {
        if (alpha_ < 0.0 || !std::isfinite(alpha_)) {
            throw std::invalid_argument("alpha must be non-negative and finite");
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
        const std::size_t n_classes = classes_.size();

        std::vector<std::size_t> class_counts(n_classes, 0);
        std::vector<std::vector<double>> pos_counts(n_classes, std::vector<double>(n_features_, 0.0));

        for (std::size_t i = 0; i < n_samples; ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            std::size_t c = static_cast<std::size_t>(std::distance(classes_.begin(), it));
            ++class_counts[c];
            for (std::size_t j = 0; j < n_features_; ++j) {
                pos_counts[c][j] += binarize_val(X[i][j]);
            }
        }

        class_log_prior_.resize(n_classes);
        for (std::size_t c = 0; c < n_classes; ++c) {
            if (fit_prior_) {
                class_log_prior_[c] =
                    std::log(static_cast<double>(class_counts[c]) / static_cast<double>(n_samples));
            } else {
                class_log_prior_[c] = -std::log(static_cast<double>(n_classes));
            }
        }

        const double eff_alpha = std::max(alpha_, 1e-12);
        feature_log_prob_.assign(n_classes, std::vector<double>(n_features_, 0.0));
        feature_neg_log_prob_.assign(n_classes, std::vector<double>(n_features_, 0.0));
        for (std::size_t c = 0; c < n_classes; ++c) {
            double denom = static_cast<double>(class_counts[c]) + 2.0 * eff_alpha;
            for (std::size_t j = 0; j < n_features_; ++j) {
                double p = (pos_counts[c][j] + eff_alpha) / denom;
                p = std::min(1.0 - 1e-15, std::max(1e-15, p));
                feature_log_prob_[c][j] = std::log(p);
                feature_neg_log_prob_[c][j] = std::log(1.0 - p);
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("BernoulliNB is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        const std::size_t n_classes = classes_.size();
        std::vector<std::vector<double>> log_probs;
        log_probs.reserve(X.size());

        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict_log_proba");
            }
            std::vector<double> joint(n_classes);
            for (std::size_t c = 0; c < n_classes; ++c) {
                double lp = class_log_prior_[c];
                for (std::size_t j = 0; j < n_features_; ++j) {
                    double b = binarize_val(row[j]);
                    lp += b * feature_log_prob_[c][j] + (1.0 - b) * feature_neg_log_prob_[c][j];
                }
                joint[c] = lp;
            }
            log_probs.push_back(detail::log_sum_exp_normalize(joint));
        }
        return log_probs;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        for (auto& row : log_probs) {
            for (double& v : row) {
                v = std::exp(v);
            }
        }
        return log_probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto log_probs = predict_log_proba(X);
        std::vector<int> preds;
        preds.reserve(log_probs.size());
        for (const auto& lp : log_probs) {
            auto best = std::max_element(lp.begin(), lp.end());
            std::size_t idx = static_cast<std::size_t>(std::distance(lp.begin(), best));
            preds.push_back(classes_[idx]);
        }
        return preds;
    }

    double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const {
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
        return classes_;
    }

    const std::vector<double>& class_log_prior() const {
        return class_log_prior_;
    }

    const std::vector<std::vector<double>>& feature_log_prob() const {
        return feature_log_prob_;
    }

private:
    double alpha_;
    double binarize_;
    bool fit_prior_;
    bool fitted_ = false;
    std::size_t n_features_ = 0;
    std::vector<int> classes_;
    std::vector<double> class_log_prior_;
    std::vector<std::vector<double>> feature_log_prob_;
    std::vector<std::vector<double>> feature_neg_log_prob_;

    double binarize_val(double x) const {
        if (std::isnan(binarize_)) {
            return x != 0.0 ? 1.0 : 0.0;
        }
        return x > binarize_ ? 1.0 : 0.0;
    }
};

}
