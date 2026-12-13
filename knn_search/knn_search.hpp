#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::knn_search {

enum class Metric {
    Euclidean,
    Manhattan,
    Cosine
};

enum class Weights {
    Uniform,
    Distance
};

struct Neighbor {
    std::size_t index = 0;
    double distance = 0.0;
};

class KDTree {
public:
    KDTree() = default;

    void build(const std::vector<std::vector<double>>& points, Metric metric = Metric::Euclidean) {
        if (points.empty() || points[0].empty()) {
            throw std::invalid_argument("Points must not be empty");
        }
        n_features_ = points[0].size();
        n_points_ = points.size();
        metric_ = metric;

        for (const auto& p : points) {
            if (p.size() != n_features_) {
                throw std::invalid_argument("All points must have the same dimensionality");
            }
            for (double v : p) {
                if (!std::isfinite(v)) {
                    throw std::invalid_argument("Point coordinates must be finite");
                }
            }
        }

        raw_points_ = points;
        nodes_.clear();
        zero_norm_indices_.clear();
        root_ = npos;

        if (metric_ == Metric::Cosine) {
            normalized_points_.resize(n_points_, std::vector<double>(n_features_, 0.0));
            std::vector<std::size_t> nonzero_indices;
            nonzero_indices.reserve(n_points_);
            for (std::size_t i = 0; i < n_points_; ++i) {
                double norm_sq = 0.0;
                for (double v : points[i]) {
                    norm_sq += v * v;
                }
                if (norm_sq > 1e-24) {
                    double inv_norm = 1.0 / std::sqrt(norm_sq);
                    for (std::size_t d = 0; d < n_features_; ++d) {
                        normalized_points_[i][d] = points[i][d] * inv_norm;
                    }
                    nonzero_indices.push_back(i);
                } else {
                    zero_norm_indices_.push_back(i);
                }
            }
            if (!nonzero_indices.empty()) {
                root_ = build_node(nonzero_indices, 0, nonzero_indices.size(), 0);
            }
        } else {
            std::vector<std::size_t> indices(n_points_);
            std::iota(indices.begin(), indices.end(), 0);
            root_ = build_node(indices, 0, indices.size(), 0);
        }
        built_ = true;
    }

    std::vector<Neighbor> k_nearest(const std::vector<double>& query, std::size_t k) const {
        if (!built_) {
            throw std::runtime_error("KDTree is not built");
        }
        if (query.size() != n_features_) {
            throw std::invalid_argument("Query dimensionality mismatch");
        }
        for (double v : query) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("Query coordinates must be finite");
            }
        }
        if (k == 0) {
            throw std::invalid_argument("k must be at least 1");
        }
        const std::size_t eff_k = std::min(k, n_points_);

        if (metric_ == Metric::Cosine) {
            double norm_sq = 0.0;
            for (double v : query) {
                norm_sq += v * v;
            }
            if (norm_sq <= 1e-24) {
                std::vector<Neighbor> res;
                res.reserve(eff_k);
                for (std::size_t i = 0; i < eff_k; ++i) {
                    res.push_back(Neighbor{i, 1.0});
                }
                return res;
            }
            std::vector<double> q_norm(n_features_);
            double inv_norm = 1.0 / std::sqrt(norm_sq);
            for (std::size_t d = 0; d < n_features_; ++d) {
                q_norm[d] = query[d] * inv_norm;
            }

            MaxHeap heap;
            if (root_ != npos) {
                search_knn(root_, q_norm, eff_k, heap);
            }
            for (std::size_t idx : zero_norm_indices_) {
                double d_l2 = 1.0;
                if (heap.size() < eff_k) {
                    heap.push(HeapItem{d_l2, idx});
                } else if (d_l2 < heap.top().tree_dist) {
                    heap.pop();
                    heap.push(HeapItem{d_l2, idx});
                }
            }

            std::vector<Neighbor> res;
            res.reserve(heap.size());
            while (!heap.empty()) {
                std::size_t idx = heap.top().index;
                heap.pop();
                double cos_dist = compute_distance(query, raw_points_[idx]);
                res.push_back(Neighbor{idx, cos_dist});
            }
            std::sort(res.begin(), res.end(), [](const Neighbor& a, const Neighbor& b) {
                if (a.distance != b.distance) {
                    return a.distance < b.distance;
                }
                return a.index < b.index;
            });
            return res;
        }

        MaxHeap heap;
        if (root_ != npos) {
            search_knn(root_, query, eff_k, heap);
        }

        std::vector<Neighbor> res;
        res.reserve(heap.size());
        while (!heap.empty()) {
            res.push_back(Neighbor{heap.top().index, heap.top().tree_dist});
            heap.pop();
        }
        std::sort(res.begin(), res.end(), [](const Neighbor& a, const Neighbor& b) {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.index < b.index;
        });
        return res;
    }

    std::vector<Neighbor> radius_search(const std::vector<double>& query, double radius) const {
        if (!built_) {
            throw std::runtime_error("KDTree is not built");
        }
        if (query.size() != n_features_) {
            throw std::invalid_argument("Query dimensionality mismatch");
        }
        if (radius < 0.0 || !std::isfinite(radius)) {
            throw std::invalid_argument("Radius must be non-negative and finite");
        }
        std::vector<Neighbor> res;
        if (metric_ == Metric::Cosine) {
            double norm_sq = 0.0;
            for (double v : query) {
                norm_sq += v * v;
            }
            if (norm_sq <= 1e-24) {
                if (1.0 <= radius + 1e-12) {
                    for (std::size_t i = 0; i < n_points_; ++i) {
                        res.push_back(Neighbor{i, 1.0});
                    }
                }
                return res;
            }
            std::vector<double> q_norm(n_features_);
            double inv_norm = 1.0 / std::sqrt(norm_sq);
            for (std::size_t d = 0; d < n_features_; ++d) {
                q_norm[d] = query[d] * inv_norm;
            }
            double l2_radius = std::sqrt(std::max(0.0, 2.0 * std::min(2.0, radius)));
            if (root_ != npos) {
                search_radius(root_, q_norm, l2_radius + 1e-12, res);
            }
            for (auto& item : res) {
                item.distance = compute_distance(query, raw_points_[item.index]);
            }
            if (1.0 <= radius + 1e-12) {
                for (std::size_t idx : zero_norm_indices_) {
                    res.push_back(Neighbor{idx, 1.0});
                }
            }
            res.erase(
                std::remove_if(res.begin(), res.end(),
                               [&](const Neighbor& n) { return n.distance > radius + 1e-12; }),
                res.end());
        } else {
            if (root_ != npos) {
                search_radius(root_, query, radius, res);
            }
        }
        std::sort(res.begin(), res.end(), [](const Neighbor& a, const Neighbor& b) {
            if (a.distance != b.distance) {
                return a.distance < b.distance;
            }
            return a.index < b.index;
        });
        return res;
    }

    std::size_t size() const {
        return n_points_;
    }

    std::size_t n_features() const {
        return n_features_;
    }

    Metric metric() const {
        return metric_;
    }

private:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    struct Node {
        std::size_t point_index = 0;
        std::size_t split_dim = 0;
        double split_val = 0.0;
        std::size_t left = npos;
        std::size_t right = npos;
    };

    struct HeapItem {
        double tree_dist;
        std::size_t index;
        bool operator<(const HeapItem& other) const {
            return tree_dist < other.tree_dist;
        }
    };
    using MaxHeap = std::priority_queue<HeapItem>;

    bool built_ = false;
    std::size_t n_points_ = 0;
    std::size_t n_features_ = 0;
    Metric metric_ = Metric::Euclidean;
    std::vector<std::vector<double>> raw_points_;
    std::vector<std::vector<double>> normalized_points_;
    std::vector<std::size_t> zero_norm_indices_;
    std::vector<Node> nodes_;
    std::size_t root_ = npos;

    const std::vector<double>& tree_point(std::size_t idx) const {
        return (metric_ == Metric::Cosine) ? normalized_points_[idx] : raw_points_[idx];
    }

    double tree_distance(const std::vector<double>& a, const std::vector<double>& b) const {
        if (metric_ == Metric::Manhattan) {
            double sum = 0.0;
            for (std::size_t d = 0; d < n_features_; ++d) {
                sum += std::abs(a[d] - b[d]);
            }
            return sum;
        } else {
            double sum = 0.0;
            for (std::size_t d = 0; d < n_features_; ++d) {
                double diff = a[d] - b[d];
                sum += diff * diff;
            }
            return std::sqrt(sum);
        }
    }

    double compute_distance(const std::vector<double>& a, const std::vector<double>& b) const {
        if (metric_ == Metric::Euclidean) {
            double sum = 0.0;
            for (std::size_t d = 0; d < n_features_; ++d) {
                double diff = a[d] - b[d];
                sum += diff * diff;
            }
            return std::sqrt(sum);
        } else if (metric_ == Metric::Manhattan) {
            double sum = 0.0;
            for (std::size_t d = 0; d < n_features_; ++d) {
                sum += std::abs(a[d] - b[d]);
            }
            return sum;
        } else {
            double dot = 0.0;
            double na = 0.0;
            double nb = 0.0;
            for (std::size_t d = 0; d < n_features_; ++d) {
                dot += a[d] * b[d];
                na += a[d] * a[d];
                nb += b[d] * b[d];
            }
            if (na <= 1e-24 || nb <= 1e-24) {
                return 1.0;
            }
            double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
            cos_sim = std::min(1.0, std::max(-1.0, cos_sim));
            return 1.0 - cos_sim;
        }
    }

    std::size_t build_node(std::vector<std::size_t>& indices,
                           std::size_t begin,
                           std::size_t end,
                           std::size_t depth) {
        if (begin >= end) {
            return npos;
        }
        const std::size_t dim = depth % n_features_;
        const std::size_t mid = begin + (end - begin) / 2;

        std::nth_element(
            indices.begin() + static_cast<std::ptrdiff_t>(begin),
            indices.begin() + static_cast<std::ptrdiff_t>(mid),
            indices.begin() + static_cast<std::ptrdiff_t>(end),
            [&](std::size_t a, std::size_t b) {
                return tree_point(a)[dim] < tree_point(b)[dim];
            });

        const std::size_t node_idx = nodes_.size();
        nodes_.emplace_back();
        nodes_[node_idx].point_index = indices[mid];
        nodes_[node_idx].split_dim = dim;
        nodes_[node_idx].split_val = tree_point(indices[mid])[dim];

        const std::size_t left_id = build_node(indices, begin, mid, depth + 1);
        const std::size_t right_id = build_node(indices, mid + 1, end, depth + 1);
        nodes_[node_idx].left = left_id;
        nodes_[node_idx].right = right_id;

        return node_idx;
    }

    void search_knn(std::size_t node_idx,
                    const std::vector<double>& query,
                    std::size_t k,
                    MaxHeap& heap) const {
        if (node_idx == npos) {
            return;
        }
        const Node& node = nodes_[node_idx];
        const double dist = tree_distance(query, tree_point(node.point_index));

        if (heap.size() < k) {
            heap.push(HeapItem{dist, node.point_index});
        } else if (dist < heap.top().tree_dist) {
            heap.pop();
            heap.push(HeapItem{dist, node.point_index});
        }

        const double diff = query[node.split_dim] - node.split_val;
        const std::size_t near_child = (diff <= 0.0) ? node.left : node.right;
        const std::size_t far_child = (diff <= 0.0) ? node.right : node.left;

        search_knn(near_child, query, k, heap);

        const double plane_dist = std::abs(diff);
        if (heap.size() < k || plane_dist <= heap.top().tree_dist) {
            search_knn(far_child, query, k, heap);
        }
    }

    void search_radius(std::size_t node_idx,
                       const std::vector<double>& query,
                       double radius,
                       std::vector<Neighbor>& out) const {
        if (node_idx == npos) {
            return;
        }
        const Node& node = nodes_[node_idx];
        const double dist = tree_distance(query, tree_point(node.point_index));
        if (dist <= radius) {
            out.push_back(Neighbor{node.point_index, dist});
        }

        const double diff = query[node.split_dim] - node.split_val;
        const std::size_t near_child = (diff <= 0.0) ? node.left : node.right;
        const std::size_t far_child = (diff <= 0.0) ? node.right : node.left;

        search_radius(near_child, query, radius, out);
        if (std::abs(diff) <= radius) {
            search_radius(far_child, query, radius, out);
        }
    }
};

class KNNClassifier {
public:
    KNNClassifier(std::size_t n_neighbors = 5,
                  Metric metric = Metric::Euclidean,
                  Weights weights = Weights::Uniform)
        : n_neighbors_(n_neighbors), metric_(metric), weights_(weights) {
        if (n_neighbors_ == 0) {
            throw std::invalid_argument("n_neighbors must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("Invalid training data X or y");
        }
        if (n_neighbors_ > X.size()) {
            throw std::invalid_argument("n_neighbors cannot exceed the number of training samples");
        }

        tree_.build(X, metric_);
        y_train_ = y;

        classes_ = y;
        std::sort(classes_.begin(), classes_.end());
        classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());

        y_mapped_.resize(y.size());
        for (std::size_t i = 0; i < y.size(); ++i) {
            auto it = std::lower_bound(classes_.begin(), classes_.end(), y[i]);
            y_mapped_[i] = static_cast<std::size_t>(std::distance(classes_.begin(), it));
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("KNNClassifier is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }

        const std::size_t n_classes = classes_.size();
        std::vector<std::vector<double>> probs;
        probs.reserve(X.size());

        for (const auto& row : X) {
            auto neighbors = tree_.k_nearest(row, n_neighbors_);
            std::vector<double> class_weights(n_classes, 0.0);

            if (weights_ == Weights::Uniform) {
                for (const auto& nb : neighbors) {
                    class_weights[y_mapped_[nb.index]] += 1.0;
                }
            } else {
                bool has_zero = false;
                for (const auto& nb : neighbors) {
                    if (nb.distance <= 1e-12) {
                        has_zero = true;
                        break;
                    }
                }
                if (has_zero) {
                    for (const auto& nb : neighbors) {
                        if (nb.distance <= 1e-12) {
                            class_weights[y_mapped_[nb.index]] += 1.0;
                        }
                    }
                } else {
                    for (const auto& nb : neighbors) {
                        class_weights[y_mapped_[nb.index]] += 1.0 / nb.distance;
                    }
                }
            }

            double total = std::accumulate(class_weights.begin(), class_weights.end(), 0.0);
            if (total > 0.0) {
                for (double& w : class_weights) {
                    w /= total;
                }
            }
            probs.push_back(std::move(class_weights));
        }
        return probs;
    }

    std::vector<int> predict(const std::vector<std::vector<double>>& X) const {
        auto probs = predict_proba(X);
        std::vector<int> preds;
        preds.reserve(probs.size());
        for (const auto& p : probs) {
            auto best = std::max_element(p.begin(), p.end());
            std::size_t idx = static_cast<std::size_t>(std::distance(p.begin(), best));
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

    std::vector<Neighbor> kneighbors(const std::vector<double>& query) const {
        if (!fitted_) {
            throw std::runtime_error("KNNClassifier is not fitted");
        }
        return tree_.k_nearest(query, n_neighbors_);
    }

    const std::vector<int>& classes() const {
        if (!fitted_) {
            throw std::runtime_error("KNNClassifier is not fitted");
        }
        return classes_;
    }

private:
    std::size_t n_neighbors_;
    Metric metric_;
    Weights weights_;
    bool fitted_ = false;
    KDTree tree_;
    std::vector<int> y_train_;
    std::vector<int> classes_;
    std::vector<std::size_t> y_mapped_;
};

class KNNRegressor {
public:
    KNNRegressor(std::size_t n_neighbors = 5,
                 Metric metric = Metric::Euclidean,
                 Weights weights = Weights::Uniform)
        : n_neighbors_(n_neighbors), metric_(metric), weights_(weights) {
        if (n_neighbors_ == 0) {
            throw std::invalid_argument("n_neighbors must be at least 1");
        }
    }

    void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
        if (X.empty() || X.size() != y.size()) {
            throw std::invalid_argument("Invalid training data X or y");
        }
        if (n_neighbors_ > X.size()) {
            throw std::invalid_argument("n_neighbors cannot exceed the number of training samples");
        }
        for (double t : y) {
            if (!std::isfinite(t)) {
                throw std::invalid_argument("Target values must be finite");
            }
        }

        tree_.build(X, metric_);
        y_train_ = y;
        fitted_ = true;
    }

    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::runtime_error("KNNRegressor is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("Input X must not be empty");
        }

        std::vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            auto neighbors = tree_.k_nearest(row, n_neighbors_);
            if (weights_ == Weights::Uniform) {
                double sum = 0.0;
                for (const auto& nb : neighbors) {
                    sum += y_train_[nb.index];
                }
                preds.push_back(sum / static_cast<double>(neighbors.size()));
            } else {
                double zero_sum = 0.0;
                std::size_t zero_count = 0;
                for (const auto& nb : neighbors) {
                    if (nb.distance <= 1e-12) {
                        zero_sum += y_train_[nb.index];
                        ++zero_count;
                    }
                }
                if (zero_count > 0) {
                    preds.push_back(zero_sum / static_cast<double>(zero_count));
                } else {
                    double w_sum = 0.0;
                    double val_sum = 0.0;
                    for (const auto& nb : neighbors) {
                        double w = 1.0 / nb.distance;
                        w_sum += w;
                        val_sum += w * y_train_[nb.index];
                    }
                    preds.push_back(val_sum / w_sum);
                }
            }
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

    std::vector<Neighbor> kneighbors(const std::vector<double>& query) const {
        if (!fitted_) {
            throw std::runtime_error("KNNRegressor is not fitted");
        }
        return tree_.k_nearest(query, n_neighbors_);
    }

private:
    std::size_t n_neighbors_;
    Metric metric_;
    Weights weights_;
    bool fitted_ = false;
    KDTree tree_;
    std::vector<double> y_train_;
};

}
