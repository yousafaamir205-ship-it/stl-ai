#pragma once

#include <cmath>
#include <cstddef>
#include <queue>
#include <stdexcept>
#include <vector>

namespace ai::dbscan_clustering {

enum class DistanceMetric {
    Euclidean,
    Manhattan,
    Cosine
};

class DBSCAN {
public:
    DBSCAN(double eps = 0.5,
           std::size_t min_samples = 5,
           DistanceMetric metric = DistanceMetric::Euclidean)
        : eps_(eps), min_samples_(min_samples), metric_(metric) {
        if (eps_ <= 0.0 || min_samples_ == 0) {
            throw std::invalid_argument("eps must be positive and min_samples >= 1");
        }
    }

    std::vector<int> fit_predict(const std::vector<std::vector<double>>& X) const {
        if (X.empty()) return {};
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        for (const auto& row : X) {
            if (row.size() != d) throw std::invalid_argument("Inconsistent feature dimensions");
        }

        std::vector<int> labels(n, -2);
        int cluster_id = 0;

        for (std::size_t i = 0; i < n; ++i) {
            if (labels[i] != -2) continue;
            auto neighbors = region_query(X, i);
            if (neighbors.size() < min_samples_) {
                labels[i] = -1;
                continue;
            }
            labels[i] = cluster_id;
            std::queue<std::size_t> seeds;
            for (std::size_t nb : neighbors) {
                if (nb != i) seeds.push(nb);
            }
            while (!seeds.empty()) {
                const std::size_t curr = seeds.front();
                seeds.pop();
                if (labels[curr] == -1) {
                    labels[curr] = cluster_id;
                }
                if (labels[curr] != -2) continue;
                labels[curr] = cluster_id;
                auto curr_neighbors = region_query(X, curr);
                if (curr_neighbors.size() >= min_samples_) {
                    for (std::size_t nb : curr_neighbors) {
                        if (labels[nb] == -2 || labels[nb] == -1) {
                            seeds.push(nb);
                        }
                    }
                }
            }
            ++cluster_id;
        }
        return labels;
    }

private:
    double distance(const std::vector<double>& a, const std::vector<double>& b) const {
        if (metric_ == DistanceMetric::Euclidean) {
            double sum = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const double d = a[i] - b[i];
                sum += d * d;
            }
            return std::sqrt(sum);
        }
        if (metric_ == DistanceMetric::Manhattan) {
            double sum = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) sum += std::abs(a[i] - b[i]);
            return sum;
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        const double denom = std::sqrt(na) * std::sqrt(nb);
        if (denom < 1e-12) return 1.0;
        return 1.0 - std::max(-1.0, std::min(1.0, dot / denom));
    }

    std::vector<std::size_t> region_query(const std::vector<std::vector<double>>& X, std::size_t idx) const {
        std::vector<std::size_t> neighbors;
        for (std::size_t j = 0; j < X.size(); ++j) {
            if (distance(X[idx], X[j]) <= eps_) {
                neighbors.push_back(j);
            }
        }
        return neighbors;
    }

    double eps_;
    std::size_t min_samples_;
    DistanceMetric metric_;
};

}
