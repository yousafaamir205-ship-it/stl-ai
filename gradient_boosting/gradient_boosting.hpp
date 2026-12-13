#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::gradient_boosting {

namespace detail {

struct GBDTNode {
    bool is_leaf = true;
    std::size_t feature_index = 0;
    double threshold = 0.0;
    std::size_t left_child = 0;
    std::size_t right_child = 0;
    double value = 0.0;
};

class RegressionStumpTree {
public:
    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& residuals,
             const std::vector<std::size_t>& sample_indices,
             int max_depth,
             std::size_t min_samples_split,
             std::size_t min_samples_leaf) {
        n_features_ = X[0].size();
        nodes_.clear();
        feature_importances_.assign(n_features_, 0.0);

        std::vector<std::size_t> indices = sample_indices;
        build_node(X, residuals, indices, 0, indices.size(), 0,
                   max_depth, min_samples_split, min_samples_leaf);

        double sum = std::accumulate(feature_importances_.begin(), feature_importances_.end(), 0.0);
        if (sum > 0.0) {
            for (double& v : feature_importances_) {
                v /= sum;
            }
        }
    }

    void update_leaves_logloss(const std::vector<std::vector<double>>& X,
                               const std::vector<double>& y_binary,
                               const std::vector<double>& probs,
                               const std::vector<std::size_t>& sample_indices) {
        std::vector<double> num(nodes_.size(), 0.0);
        std::vector<double> den(nodes_.size(), 0.0);
        for (std::size_t idx : sample_indices) {
            std::size_t leaf = find_leaf_index(X[idx]);
            double p = probs[idx];
            num[leaf] += (y_binary[idx] - p);
            den[leaf] += p * (1.0 - p);
        }
        for (std::size_t i = 0; i < nodes_.size(); ++i) {
            if (nodes_[i].is_leaf) {
                if (den[i] > 1e-12) {
                    nodes_[i].value = num[i] / den[i];
                } else {
                    nodes_[i].value = 0.0;
                }
            }
        }
    }

    double predict_row(const std::vector<double>& row) const {
        return nodes_[find_leaf_index(row)].value;
    }

    const std::vector<double>& feature_importances() const {
        return feature_importances_;
    }

private:
    std::size_t n_features_ = 0;
    std::vector<GBDTNode> nodes_;
    std::vector<double> feature_importances_;

    std::size_t find_leaf_index(const std::vector<double>& row) const {
        std::size_t idx = 0;
        while (!nodes_[idx].is_leaf) {
            if (row[nodes_[idx].feature_index] <= nodes_[idx].threshold) {
                idx = nodes_[idx].left_child;
            } else {
                idx = nodes_[idx].right_child;
            }
        }
        return idx;
    }

    std::size_t build_node(const std::vector<std::vector<double>>& X,
                           const std::vector<double>& y,
                           std::vector<std::size_t>& indices,
                           std::size_t begin,
                           std::size_t end,
                           int depth,
                           int max_depth,
                           std::size_t min_samples_split,
                           std::size_t min_samples_leaf) {
        const std::size_t node_idx = nodes_.size();
        nodes_.emplace_back();

        const std::size_t n_samples = end - begin;
        double sum_y = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            sum_y += y[indices[i]];
        }
        const double mean_y = sum_y / static_cast<double>(n_samples);
        nodes_[node_idx].value = mean_y;

        double total_sse = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            double d = y[indices[i]] - mean_y;
            total_sse += d * d;
        }
        const double node_mse = total_sse / static_cast<double>(n_samples);

        if (total_sse <= 1e-15 || (max_depth >= 0 && depth >= max_depth) ||
            n_samples < min_samples_split || n_samples < 2 * min_samples_leaf) {
            nodes_[node_idx].is_leaf = true;
            return node_idx;
        }

        double best_gain = 0.0;
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        bool found = false;

        std::vector<std::size_t> sorted_idx(indices.begin() + static_cast<std::ptrdiff_t>(begin),
                                            indices.begin() + static_cast<std::ptrdiff_t>(end));

        for (std::size_t feat = 0; feat < n_features_; ++feat) {
            std::sort(sorted_idx.begin(), sorted_idx.end(), [&](std::size_t a, std::size_t b) {
                return X[a][feat] < X[b][feat];
            });

            double left_sum = 0.0;
            double left_sq = 0.0;
            double right_sum = 0.0;
            double right_sq = total_sse;
            std::size_t left_n = 0;
            std::size_t right_n = n_samples;

            for (std::size_t i = 0; i + 1 < n_samples; ++i) {
                const std::size_t sid = sorted_idx[i];
                const double yc = y[sid] - mean_y;
                left_sum += yc;
                left_sq += yc * yc;
                right_sum -= yc;
                right_sq -= yc * yc;
                ++left_n;
                --right_n;

                const double vc = X[sid][feat];
                const double vn = X[sorted_idx[i + 1]][feat];
                if (vn - vc <= 1e-12) {
                    continue;
                }
                if (left_n < min_samples_leaf || right_n < min_samples_leaf) {
                    continue;
                }

                const double left_sse = std::max(0.0, left_sq - (left_sum * left_sum) / static_cast<double>(left_n));
                const double right_sse = std::max(0.0, right_sq - (right_sum * right_sum) / static_cast<double>(right_n));
                const double w_mse = (left_sse + right_sse) / static_cast<double>(n_samples);
                const double gain = node_mse - w_mse;

                if (gain > best_gain + 1e-15) {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = vc + 0.5 * (vn - vc);
                    found = true;
                }
            }
        }

        if (!found) {
            nodes_[node_idx].is_leaf = true;
            return node_idx;
        }

        feature_importances_[best_feature] += static_cast<double>(n_samples) * best_gain;

        auto mid_it = std::partition(
            indices.begin() + static_cast<std::ptrdiff_t>(begin),
            indices.begin() + static_cast<std::ptrdiff_t>(end),
            [&](std::size_t idx) { return X[idx][best_feature] <= best_threshold; });
        const std::size_t mid = static_cast<std::size_t>(std::distance(indices.begin(), mid_it));

        if (mid == begin || mid == end) {
            nodes_[node_idx].is_leaf = true;
            return node_idx;
        }

        nodes_[node_idx].is_leaf = false;
        nodes_[node_idx].feature_index = best_feature;
        nodes_[node_idx].threshold = best_threshold;
        nodes_[node_idx].left_child = build_node(
            X, y, indices, begin, mid, depth + 1, max_depth, min_samples_split, min_samples_leaf);
        nodes_[node_idx].right_child = build_node(
            X, y, indices, mid, end, depth + 1, max_depth, min_samples_split, min_samples_leaf);
        return node_idx;
    }
};

}

class GradientBoostingRegressor {
public:
    GradientBoostingRegressor(std::size_t n_estimators = 100,
                              double learning_rate = 0.1,
                              int max_depth = 3,
                              std::size_t min_samples_split = 2,
                              std::size_t min_samples_leaf = 1,
                              double subsample = 1.0,
                              unsigned int random_state = 42)
        : n_estimators_(n_estimators),
          learning_rate_(learning_rate),
          max_depth_(max_depth),
          min_samples_split_(min_samples_split),
          min_samples_leaf_(min_samples_leaf),
          subsample_(subsample),
          random_state_(random_state) {
        if (n_estimators_ == 0) {
            throw std::invalid_argument("n_estimators must be at least 1");
        }
        if (learning_rate_ <= 0.0 || !std::isfinite(learning_rate_)) {
            throw std::invalid_argument("learning_rate must be positive and finite");
        }
        if (subsample_ <= 0.0 || subsample_ > 1.0) {
            throw std::invalid_argument("subsample must be in (0.0, 1.0]");
        }
        if (min_samples_split_ < 2) {
            throw std::invalid_argument("min_samples_split must be at least 2");
        }
        if (min_samples_leaf_ < 1) {
            throw std::invalid_argument("min_samples_leaf must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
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
        for (double t : y) {
            if (!std::isfinite(t)) {
                throw std::invalid_argument("Target values must be finite");
            }
        }

        init_value_ = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(n_samples);
        std::vector<double> current_pred(n_samples, init_value_);
        std::vector<double> residuals(n_samples);

        trees_.clear();
        trees_.resize(n_estimators_);
        train_loss_.clear();
        train_loss_.reserve(n_estimators_);
        feature_importances_.assign(n_features_, 0.0);

        std::vector<std::size_t> all_indices(n_samples);
        std::iota(all_indices.begin(), all_indices.end(), 0);
        const std::size_t sub_n = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::round(subsample_ * static_cast<double>(n_samples))));
        std::mt19937 rng(random_state_);

        for (std::size_t m = 0; m < n_estimators_; ++m) {
            for (std::size_t i = 0; i < n_samples; ++i) {
                residuals[i] = y[i] - current_pred[i];
            }

            std::vector<std::size_t> stage_indices;
            if (sub_n < n_samples) {
                std::shuffle(all_indices.begin(), all_indices.end(), rng);
                stage_indices.assign(all_indices.begin(), all_indices.begin() + static_cast<std::ptrdiff_t>(sub_n));
            } else {
                stage_indices = all_indices;
            }

            trees_[m].fit(X, residuals, stage_indices, max_depth_, min_samples_split_, min_samples_leaf_);

            double mse = 0.0;
            for (std::size_t i = 0; i < n_samples; ++i) {
                current_pred[i] += learning_rate_ * trees_[m].predict_row(X[i]);
                double err = y[i] - current_pred[i];
                mse += err * err;
            }
            train_loss_.push_back(mse / static_cast<double>(n_samples));

            const auto& imp = trees_[m].feature_importances();
            for (std::size_t f = 0; f < n_features_; ++f) {
                feature_importances_[f] += imp[f];
            }
        }

        double imp_sum = std::accumulate(feature_importances_.begin(), feature_importances_.end(), 0.0);
        if (imp_sum > 0.0) {
            for (double& v : feature_importances_) {
                v /= imp_sum;
            }
        }
        fitted_ = true;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("GradientBoostingRegressor is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        std::vector<double> preds(X.size(), init_value_);
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict");
            }
            double val = init_value_;
            for (const auto& tree : trees_) {
                val += learning_rate_ * tree.predict_row(X[i]);
            }
            preds[i] = val;
        }
        return preds;
    }

    double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const {
        if (X.size() != y.size()) {
            throw std::invalid_argument("X and y must have the same number of samples");
        }
        auto preds = predict(X);
        double mean_y = std::accumulate(y.begin(), y.end(), 0.0) / static_cast<double>(y.size());
        double ss_res = 0.0;
        double ss_tot = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            double diff = y[i] - preds[i];
            double tot = y[i] - mean_y;
            ss_res += diff * diff;
            ss_tot += tot * tot;
        }
        if (ss_tot == 0.0) {
            return ss_res == 0.0 ? 1.0 : 0.0;
        }
        return 1.0 - (ss_res / ss_tot);
    }

    const std::vector<double>& train_loss() const {
        return train_loss_;
    }

    const std::vector<double>& feature_importances() const {
        if (!fitted_) {
            throw std::runtime_error("GradientBoostingRegressor is not fitted");
        }
        return feature_importances_;
    }

    std::size_t n_features() const {
        return n_features_;
    }

private:
    std::size_t n_estimators_;
    double learning_rate_;
    int max_depth_;
    std::size_t min_samples_split_;
    std::size_t min_samples_leaf_;
    double subsample_;
    unsigned int random_state_;

    bool fitted_ = false;
    std::size_t n_features_ = 0;
    double init_value_ = 0.0;
    std::vector<detail::RegressionStumpTree> trees_;
    std::vector<double> train_loss_;
    std::vector<double> feature_importances_;
};

class GradientBoostingClassifier {
public:
    GradientBoostingClassifier(std::size_t n_estimators = 100,
                               double learning_rate = 0.1,
                               int max_depth = 3,
                               std::size_t min_samples_split = 2,
                               std::size_t min_samples_leaf = 1,
                               double subsample = 1.0,
                               unsigned int random_state = 42)
        : n_estimators_(n_estimators),
          learning_rate_(learning_rate),
          max_depth_(max_depth),
          min_samples_split_(min_samples_split),
          min_samples_leaf_(min_samples_leaf),
          subsample_(subsample),
          random_state_(random_state) {
        if (n_estimators_ == 0) {
            throw std::invalid_argument("n_estimators must be at least 1");
        }
        if (learning_rate_ <= 0.0 || !std::isfinite(learning_rate_)) {
            throw std::invalid_argument("learning_rate must be positive and finite");
        }
        if (subsample_ <= 0.0 || subsample_ > 1.0) {
            throw std::invalid_argument("subsample must be in (0.0, 1.0]");
        }
        if (min_samples_split_ < 2) {
            throw std::invalid_argument("min_samples_split must be at least 2");
        }
        if (min_samples_leaf_ < 1) {
            throw std::invalid_argument("min_samples_leaf must be at least 1");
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
            throw std::invalid_argument("GradientBoostingClassifier supports strictly binary classification");
        }

        std::vector<double> y_bin(n_samples);
        double pos_count = 0.0;
        for (std::size_t i = 0; i < n_samples; ++i) {
            if (y[i] == classes_[1]) {
                y_bin[i] = 1.0;
                pos_count += 1.0;
            } else {
                y_bin[i] = 0.0;
            }
        }

        double p0 = pos_count / static_cast<double>(n_samples);
        p0 = std::min(1.0 - 1e-15, std::max(1e-15, p0));
        init_log_odds_ = std::log(p0 / (1.0 - p0));

        std::vector<double> raw_scores(n_samples, init_log_odds_);
        std::vector<double> probs(n_samples);
        std::vector<double> residuals(n_samples);

        trees_.clear();
        trees_.resize(n_estimators_);
        train_loss_.clear();
        train_loss_.reserve(n_estimators_);
        feature_importances_.assign(n_features_, 0.0);

        std::vector<std::size_t> all_indices(n_samples);
        std::iota(all_indices.begin(), all_indices.end(), 0);
        const std::size_t sub_n = std::max<std::size_t>(
            1, static_cast<std::size_t>(std::round(subsample_ * static_cast<double>(n_samples))));
        std::mt19937 rng(random_state_);

        for (std::size_t m = 0; m < n_estimators_; ++m) {
            for (std::size_t i = 0; i < n_samples; ++i) {
                probs[i] = sigmoid(raw_scores[i]);
                residuals[i] = y_bin[i] - probs[i];
            }

            std::vector<std::size_t> stage_indices;
            if (sub_n < n_samples) {
                std::shuffle(all_indices.begin(), all_indices.end(), rng);
                stage_indices.assign(all_indices.begin(), all_indices.begin() + static_cast<std::ptrdiff_t>(sub_n));
            } else {
                stage_indices = all_indices;
            }

            trees_[m].fit(X, residuals, stage_indices, max_depth_, min_samples_split_, min_samples_leaf_);
            trees_[m].update_leaves_logloss(X, y_bin, probs, stage_indices);

            double log_loss = 0.0;
            for (std::size_t i = 0; i < n_samples; ++i) {
                raw_scores[i] += learning_rate_ * trees_[m].predict_row(X[i]);
                double p = std::min(1.0 - 1e-15, std::max(1e-15, sigmoid(raw_scores[i])));
                log_loss -= y_bin[i] * std::log(p) + (1.0 - y_bin[i]) * std::log(1.0 - p);
            }
            train_loss_.push_back(log_loss / static_cast<double>(n_samples));

            const auto& imp = trees_[m].feature_importances();
            for (std::size_t f = 0; f < n_features_; ++f) {
                feature_importances_[f] += imp[f];
            }
        }

        double imp_sum = std::accumulate(feature_importances_.begin(), feature_importances_.end(), 0.0);
        if (imp_sum > 0.0) {
            for (double& v : feature_importances_) {
                v /= imp_sum;
            }
        }
        fitted_ = true;
    }

    std::vector<double> decision_function(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("GradientBoostingClassifier is not fitted");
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
            double val = init_log_odds_;
            for (const auto& tree : trees_) {
                val += learning_rate_ * tree.predict_row(row);
            }
            scores.push_back(val);
        }
        return scores;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        auto scores = decision_function(X);
        std::vector<std::vector<double>> probs;
        probs.reserve(scores.size());
        for (double s : scores) {
            double p1 = sigmoid(s);
            probs.push_back({1.0 - p1, p1});
        }
        return probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto probs = predict_proba(X);
        std::vector<int> preds;
        preds.reserve(probs.size());
        for (const auto& p : probs) {
            preds.push_back(p[1] >= 0.5 ? classes_[1] : classes_[0]);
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
        if (!fitted_) {
            throw std::runtime_error("GradientBoostingClassifier is not fitted");
        }
        return classes_;
    }

    const std::vector<double>& train_loss() const {
        return train_loss_;
    }

    const std::vector<double>& feature_importances() const {
        if (!fitted_) {
            throw std::runtime_error("GradientBoostingClassifier is not fitted");
        }
        return feature_importances_;
    }

    std::size_t n_features() const {
        return n_features_;
    }

private:
    std::size_t n_estimators_;
    double learning_rate_;
    int max_depth_;
    std::size_t min_samples_split_;
    std::size_t min_samples_leaf_;
    double subsample_;
    unsigned int random_state_;

    bool fitted_ = false;
    std::size_t n_features_ = 0;
    double init_log_odds_ = 0.0;
    std::vector<int> classes_;
    std::vector<detail::RegressionStumpTree> trees_;
    std::vector<double> train_loss_;
    std::vector<double> feature_importances_;

    static double sigmoid(double x) {
        if (x >= 0.0) {
            double z = std::exp(-x);
            return 1.0 / (1.0 + z);
        } else {
            double z = std::exp(x);
            return z / (1.0 + z);
        }
    }
};

}
