#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace ai::kmeans_clustering {

enum class InitStrategy {
    KMeansPlusPlus,
    Random
};

class KMeans {
public:
    KMeans(std::size_t n_clusters,
           std::size_t max_iter = 300,
           double tol = 1e-4,
           InitStrategy init = InitStrategy::KMeansPlusPlus,
           std::uint64_t seed = 42)
        : n_clusters_(n_clusters),
          max_iter_(max_iter),
          tol_(tol),
          init_(init),
          seed_(seed),
          inertia_(0.0) {
        if (n_clusters_ == 0) {
            throw std::invalid_argument("n_clusters must be positive");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        if (X.empty() || X.size() < n_clusters_) {
            throw std::invalid_argument("Number of samples must be at least n_clusters");
        }
        const std::size_t n = X.size();
        const std::size_t d = X[0].size();
        if (d == 0) throw std::invalid_argument("Feature dimension must be positive");
        for (const auto& row : X) {
            if (row.size() != d) throw std::invalid_argument("Inconsistent feature dimensions");
        }

        std::mt19937_64 rng(seed_);
        initialize_centroids(X, rng);

        std::vector<std::size_t> labels(n, 0);
        for (std::size_t iter = 0; iter < max_iter_; ++iter) {
            inertia_ = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                double best_dist = std::numeric_limits<double>::infinity();
                std::size_t best_c = 0;
                for (std::size_t c = 0; c < n_clusters_; ++c) {
                    const double dist = squared_distance(X[i], centroids_[c]);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }
                labels[i] = best_c;
                inertia_ += best_dist;
            }

            std::vector<std::vector<double>> new_centroids(n_clusters_, std::vector<double>(d, 0.0));
            std::vector<std::size_t> counts(n_clusters_, 0);
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t c = labels[i];
                ++counts[c];
                for (std::size_t j = 0; j < d; ++j) {
                    new_centroids[c][j] += X[i][j];
                }
            }

            double max_shift = 0.0;
            for (std::size_t c = 0; c < n_clusters_; ++c) {
                if (counts[c] == 0) {
                    std::uniform_int_distribution<std::size_t> dist_idx(0, n - 1);
                    new_centroids[c] = X[dist_idx(rng)];
                } else {
                    for (std::size_t j = 0; j < d; ++j) {
                        new_centroids[c][j] /= static_cast<double>(counts[c]);
                    }
                }
                max_shift = std::max(max_shift, std::sqrt(squared_distance(centroids_[c], new_centroids[c])));
            }
            centroids_ = std::move(new_centroids);
            if (max_shift <= tol_) {
                break;
            }
        }
    }

    std::vector<std::size_t> predict(const std::vector<std::vector<double>>& X) const {
        if (centroids_.empty()) throw std::runtime_error("Model must be fitted before predict");
        std::vector<std::size_t> labels(X.size());
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != centroids_[0].size()) throw std::invalid_argument("Feature count mismatch");
            double best_dist = std::numeric_limits<double>::infinity();
            std::size_t best_c = 0;
            for (std::size_t c = 0; c < n_clusters_; ++c) {
                const double dist = squared_distance(X[i], centroids_[c]);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            labels[i] = best_c;
        }
        return labels;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        if (centroids_.empty()) throw std::runtime_error("Model must be fitted before transform");
        std::vector<std::vector<double>> dists(X.size(), std::vector<double>(n_clusters_));
        for (std::size_t i = 0; i < X.size(); ++i) {
            for (std::size_t c = 0; c < n_clusters_; ++c) {
                dists[i][c] = std::sqrt(squared_distance(X[i], centroids_[c]));
            }
        }
        return dists;
    }

    const std::vector<std::vector<double>>& centroids() const { return centroids_; }
    double inertia() const { return inertia_; }

private:
    static double squared_distance(const std::vector<double>& a, const std::vector<double>& b) {
        double sum = 0.0;
        for (std::size_t j = 0; j < a.size(); ++j) {
            const double d = a[j] - b[j];
            sum += d * d;
        }
        return sum;
    }

    void initialize_centroids(const std::vector<std::vector<double>>& X, std::mt19937_64& rng) {
        const std::size_t n = X.size();
        centroids_.clear();
        centroids_.reserve(n_clusters_);

        if (init_ == InitStrategy::Random) {
            std::vector<std::size_t> idx(n);
            for (std::size_t i = 0; i < n; ++i) idx[i] = i;
            std::shuffle(idx.begin(), idx.end(), rng);
            for (std::size_t c = 0; c < n_clusters_; ++c) {
                centroids_.push_back(X[idx[c]]);
            }
            return;
        }

        std::uniform_int_distribution<std::size_t> first_dist(0, n - 1);
        centroids_.push_back(X[first_dist(rng)]);
        std::vector<double> min_sq_dists(n, std::numeric_limits<double>::infinity());

        for (std::size_t c = 1; c < n_clusters_; ++c) {
            double total = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double d = squared_distance(X[i], centroids_.back());
                if (d < min_sq_dists[i]) min_sq_dists[i] = d;
                total += min_sq_dists[i];
            }
            if (total <= 0.0) {
                centroids_.push_back(X[first_dist(rng)]);
                continue;
            }
            std::discrete_distribution<std::size_t> weighted(min_sq_dists.begin(), min_sq_dists.end());
            centroids_.push_back(X[weighted(rng)]);
        }
    }

    std::size_t n_clusters_;
    std::size_t max_iter_;
    double tol_;
    InitStrategy init_;
    std::uint64_t seed_;
    std::vector<std::vector<double>> centroids_;
    double inertia_;
};

}
