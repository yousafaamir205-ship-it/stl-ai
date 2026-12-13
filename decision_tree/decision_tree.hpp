#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::decision_tree {

enum class Criterion {
    Gini,
    Entropy
};

class DecisionTreeClassifier {
public:
    DecisionTreeClassifier(int max_depth = -1,
                           std::size_t min_samples_split = 2,
                           std::size_t min_samples_leaf = 1,
                           Criterion criterion = Criterion::Gini,
                           int max_features = -1,
                           unsigned int random_state = 42)
        : max_depth_(max_depth),
          min_samples_split_(min_samples_split),
          min_samples_leaf_(min_samples_leaf),
          criterion_(criterion),
          max_features_(max_features),
          random_state_(random_state) {
        if (min_samples_split_ < 2) {
            throw std::invalid_argument("min_samples_split must be at least 2");
        }
        if (min_samples_leaf_ < 1) {
            throw std::invalid_argument("min_samples_leaf must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
        validate_input(X, y);

        n_features_ = X[0].size();
        const std::size_t n_samples = X.size();

        classes_ = y;
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
        const std::size_t n_classes = classes_.size();

        std::vector<std::size_t> y_mapped(n_samples);
        for (std::size_t i = 0; i < n_samples; ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            y_mapped[i] = static_cast<std::size_t>(std::distance(classes_.begin(), it));
        }

        nodes_.clear();
        feature_importances_.assign(n_features_, 0.0);

        std::vector<std::size_t> indices(n_samples);
        std::iota(indices.begin(), indices.end(), 0);

        std::mt19937 rng(random_state_);
        build_node(X, y_mapped, indices, 0, n_samples, 0, n_classes, rng);

        double importance_sum = std::accumulate(feature_importances_.begin(), feature_importances_.end(), 0.0);
        if (importance_sum > 0.0) {
            for (double& val : feature_importances_) {
                val /= importance_sum;
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("DecisionTreeClassifier is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        std::vector<std::vector<double>> probs;
        probs.reserve(X.size());
        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict_proba");
            }
            const Node& leaf = traverse(row);
            probs.push_back(leaf.class_probs);
        }
        return probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto probs = predict_proba(X);
        std::vector<int> preds;
        preds.reserve(probs.size());
        for (const auto& p : probs) {
            auto best_it = std::max_element(p.begin(), p.end());
            std::size_t idx = static_cast<std::size_t>(std::distance(p.begin(), best_it));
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

    const std::vector<double>& feature_importances() const {
        if (!fitted_) {
            throw std::runtime_error("DecisionTreeClassifier is not fitted");
        }
        return feature_importances_;
    }

    const std::vector<int>& classes() const {
        if (!fitted_) {
            throw std::runtime_error("DecisionTreeClassifier is not fitted");
        }
        return classes_;
    }

    std::size_t n_features() const {
        return n_features_;
    }

private:
    struct Node {
        bool is_leaf = true;
        std::size_t feature_index = 0;
        double threshold = 0.0;
        std::size_t left_child = 0;
        std::size_t right_child = 0;
        std::vector<double> class_probs;
    };

    int max_depth_;
    std::size_t min_samples_split_;
    std::size_t min_samples_leaf_;
    Criterion criterion_;
    int max_features_;
    unsigned int random_state_;

    bool fitted_ = false;
    std::size_t n_features_ = 0;
    std::vector<int> classes_;
    std::vector<Node> nodes_;
    std::vector<double> feature_importances_;

    static void validate_input(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
        if (X.empty()) {
            throw std::invalid_argument("Training data X must not be empty");
        }
        if (X.size() != y.size()) {
            throw std::invalid_argument("X and y must have the same number of samples");
        }
        const std::size_t n_feat = X[0].size();
        if (n_feat == 0) {
            throw std::invalid_argument("Features must not be empty");
        }
        for (const auto& row : X) {
            if (row.size() != n_feat) {
                throw std::invalid_argument("All rows in X must have the same number of features");
            }
            for (double v : row) {
                if (!std::isfinite(v)) {
                    throw std::invalid_argument("Input features must be finite");
                }
            }
        }
    }

    double compute_impurity(const std::vector<std::size_t>& counts, std::size_t total) const {
        if (total == 0) {
            return 0.0;
        }
        const double inv_total = 1.0 / static_cast<double>(total);
        if (criterion_ == Criterion::Gini) {
            double sum_sq = 0.0;
            for (std::size_t c : counts) {
                double p = static_cast<double>(c) * inv_total;
                sum_sq += p * p;
            }
            return 1.0 - sum_sq;
        } else {
            double entropy = 0.0;
            for (std::size_t c : counts) {
                if (c > 0) {
                    double p = static_cast<double>(c) * inv_total;
                    entropy -= p * std::log2(p);
                }
            }
            return entropy;
        }
    }

    std::size_t build_node(const std::vector<std::vector<double>>& X,
                           const std::vector<std::size_t>& y_mapped,
                           std::vector<std::size_t>& indices,
                           std::size_t begin,
                           std::size_t end,
                           int depth,
                           std::size_t n_classes,
                           std::mt19937& rng) {
        const std::size_t node_idx = nodes_.size();
        nodes_.emplace_back();

        const std::size_t n_samples = end - begin;
        std::vector<std::size_t> class_counts(n_classes, 0);
        for (std::size_t i = begin; i < end; ++i) {
            ++class_counts[y_mapped[indices[i]]];
        }

        nodes_[node_idx].class_probs.resize(n_classes);
        for (std::size_t c = 0; c < n_classes; ++c) {
            nodes_[node_idx].class_probs[c] =
                static_cast<double>(class_counts[c]) / static_cast<double>(n_samples);
        }

        const double node_impurity = compute_impurity(class_counts, n_samples);

        bool pure = false;
        for (std::size_t c : class_counts) {
            if (c == n_samples) {
                pure = true;
                break;
            }
        }

        if (pure || (max_depth_ >= 0 && depth >= max_depth_) ||
            n_samples < min_samples_split_ || n_samples < 2 * min_samples_leaf_) {
            nodes_[node_idx].is_leaf = true;
            return node_idx;
        }

        std::vector<std::size_t> feature_candidates(n_features_);
        std::iota(feature_candidates.begin(), feature_candidates.end(), 0);
        if (max_features_ > 0 && static_cast<std::size_t>(max_features_) < n_features_) {
            std::shuffle(feature_candidates.begin(), feature_candidates.end(), rng);
            feature_candidates.resize(static_cast<std::size_t>(max_features_));
        }

        double best_gain = 0.0;
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        bool found_split = false;

        std::vector<std::size_t> sorted_idx(indices.begin() + static_cast<std::ptrdiff_t>(begin),
                                            indices.begin() + static_cast<std::ptrdiff_t>(end));

        for (std::size_t feat : feature_candidates) {
            std::sort(sorted_idx.begin(), sorted_idx.end(), [&](std::size_t a, std::size_t b) {
                return X[a][feat] < X[b][feat];
            });

            std::vector<std::size_t> left_counts(n_classes, 0);
            std::vector<std::size_t> right_counts = class_counts;
            std::size_t left_n = 0;
            std::size_t right_n = n_samples;

            for (std::size_t i = 0; i + 1 < n_samples; ++i) {
                const std::size_t sample_id = sorted_idx[i];
                const std::size_t cls = y_mapped[sample_id];
                ++left_counts[cls];
                --right_counts[cls];
                ++left_n;
                --right_n;

                const double val_curr = X[sample_id][feat];
                const double val_next = X[sorted_idx[i + 1]][feat];
                if (val_next - val_curr <= 1e-12) {
                    continue;
                }
                if (left_n < min_samples_leaf_ || right_n < min_samples_leaf_) {
                    continue;
                }

                const double left_imp = compute_impurity(left_counts, left_n);
                const double right_imp = compute_impurity(right_counts, right_n);
                const double weighted_imp =
                    (static_cast<double>(left_n) * left_imp + static_cast<double>(right_n) * right_imp) /
                    static_cast<double>(n_samples);
                const double gain = node_impurity - weighted_imp;

                if (gain > best_gain + 1e-15) {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = val_curr + 0.5 * (val_next - val_curr);
                    found_split = true;
                }
            }
        }

        if (!found_split) {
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

        const std::size_t left_id =
            build_node(X, y_mapped, indices, begin, mid, depth + 1, n_classes, rng);
        const std::size_t right_id =
            build_node(X, y_mapped, indices, mid, end, depth + 1, n_classes, rng);

        nodes_[node_idx].left_child = left_id;
        nodes_[node_idx].right_child = right_id;

        return node_idx;
    }

    const Node& traverse(const std::vector<double>& row) const {
        std::size_t idx = 0;
        while (!nodes_[idx].is_leaf) {
            if (row[nodes_[idx].feature_index] <= nodes_[idx].threshold) {
                idx = nodes_[idx].left_child;
            } else {
                idx = nodes_[idx].right_child;
            }
        }
        return nodes_[idx];
    }
};

class DecisionTreeRegressor {
public:
    DecisionTreeRegressor(int max_depth = -1,
                          std::size_t min_samples_split = 2,
                          std::size_t min_samples_leaf = 1,
                          int max_features = -1,
                          unsigned int random_state = 42)
        : max_depth_(max_depth),
          min_samples_split_(min_samples_split),
          min_samples_leaf_(min_samples_leaf),
          max_features_(max_features),
          random_state_(random_state) {
        if (min_samples_split_ < 2) {
            throw std::invalid_argument("min_samples_split must be at least 2");
        }
        if (min_samples_leaf_ < 1) {
            throw std::invalid_argument("min_samples_leaf must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        validate_input(X, y);

        n_features_ = X[0].size();
        const std::size_t n_samples = X.size();

        nodes_.clear();
        feature_importances_.assign(n_features_, 0.0);

        std::vector<std::size_t> indices(n_samples);
        std::iota(indices.begin(), indices.end(), 0);

        std::mt19937 rng(random_state_);
        build_node(X, y, indices, 0, n_samples, 0, rng);

        double importance_sum = std::accumulate(feature_importances_.begin(), feature_importances_.end(), 0.0);
        if (importance_sum > 0.0) {
            for (double& val : feature_importances_) {
                val /= importance_sum;
            }
        }
        fitted_ = true;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("DecisionTreeRegressor is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }
        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            if (row.size() != n_features_) {
                throw std::invalid_argument("Feature count mismatch in predict");
            }
            preds.push_back(traverse(row).value);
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

    const std::vector<double>& feature_importances() const {
        if (!fitted_) {
            throw std::runtime_error("DecisionTreeRegressor is not fitted");
        }
        return feature_importances_;
    }

    std::size_t n_features() const {
        return n_features_;
    }

private:
    struct Node {
        bool is_leaf = true;
        std::size_t feature_index = 0;
        double threshold = 0.0;
        std::size_t left_child = 0;
        std::size_t right_child = 0;
        double value = 0.0;
    };

    int max_depth_;
    std::size_t min_samples_split_;
    std::size_t min_samples_leaf_;
    int max_features_;
    unsigned int random_state_;

    bool fitted_ = false;
    std::size_t n_features_ = 0;
    std::vector<Node> nodes_;
    std::vector<double> feature_importances_;

    static void validate_input(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        if (X.empty()) {
            throw std::invalid_argument("Training data X must not be empty");
        }
        if (X.size() != y.size()) {
            throw std::invalid_argument("X and y must have the same number of samples");
        }
        const std::size_t n_feat = X[0].size();
        if (n_feat == 0) {
            throw std::invalid_argument("Features must not be empty");
        }
        for (const auto& row : X) {
            if (row.size() != n_feat) {
                throw std::invalid_argument("All rows in X must have the same number of features");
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
    }

    std::size_t build_node(const std::vector<std::vector<double>>& X,
                           const std::vector<double>& y,
                           std::vector<std::size_t>& indices,
                           std::size_t begin,
                           std::size_t end,
                           int depth,
                           std::mt19937& rng) {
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

        if (total_sse <= 1e-15 || (max_depth_ >= 0 && depth >= max_depth_) ||
            n_samples < min_samples_split_ || n_samples < 2 * min_samples_leaf_) {
            nodes_[node_idx].is_leaf = true;
            return node_idx;
        }

        std::vector<std::size_t> feature_candidates(n_features_);
        std::iota(feature_candidates.begin(), feature_candidates.end(), 0);
        if (max_features_ > 0 && static_cast<std::size_t>(max_features_) < n_features_) {
            std::shuffle(feature_candidates.begin(), feature_candidates.end(), rng);
            feature_candidates.resize(static_cast<std::size_t>(max_features_));
        }

        double best_gain = 0.0;
        std::size_t best_feature = 0;
        double best_threshold = 0.0;
        bool found_split = false;

        std::vector<std::size_t> sorted_idx(indices.begin() + static_cast<std::ptrdiff_t>(begin),
                                            indices.begin() + static_cast<std::ptrdiff_t>(end));

        for (std::size_t feat : feature_candidates) {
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
                const std::size_t sample_id = sorted_idx[i];
                const double yc = y[sample_id] - mean_y;
                left_sum += yc;
                left_sq += yc * yc;
                right_sum -= yc;
                right_sq -= yc * yc;
                ++left_n;
                --right_n;

                const double val_curr = X[sample_id][feat];
                const double val_next = X[sorted_idx[i + 1]][feat];
                if (val_next - val_curr <= 1e-12) {
                    continue;
                }
                if (left_n < min_samples_leaf_ || right_n < min_samples_leaf_) {
                    continue;
                }

                const double left_sse = std::max(0.0, left_sq - (left_sum * left_sum) / static_cast<double>(left_n));
                const double right_sse = std::max(0.0, right_sq - (right_sum * right_sum) / static_cast<double>(right_n));
                const double weighted_mse = (left_sse + right_sse) / static_cast<double>(n_samples);
                const double gain = node_mse - weighted_mse;

                if (gain > best_gain + 1e-15) {
                    best_gain = gain;
                    best_feature = feat;
                    best_threshold = val_curr + 0.5 * (val_next - val_curr);
                    found_split = true;
                }
            }
        }

        if (!found_split) {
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

        const std::size_t left_id = build_node(X, y, indices, begin, mid, depth + 1, rng);
        const std::size_t right_id = build_node(X, y, indices, mid, end, depth + 1, rng);

        nodes_[node_idx].left_child = left_id;
        nodes_[node_idx].right_child = right_id;

        return node_idx;
    }

    const Node& traverse(const std::vector<double>& row) const {
        std::size_t idx = 0;
        while (!nodes_[idx].is_leaf) {
            if (row[nodes_[idx].feature_index] <= nodes_[idx].threshold) {
                idx = nodes_[idx].left_child;
            } else {
                idx = nodes_[idx].right_child;
            }
        }
        return nodes_[idx];
    }
};

}
