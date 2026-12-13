#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::pca_decomposition {

class PCA {
public:
    explicit PCA(std::size_t n_components) : n_components_(n_components), n_features_(0) {
        if (n_components_ == 0) {
            throw std::invalid_argument("n_components must be positive");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        if (X.size() < 2) {
            throw std::invalid_argument("PCA requires at least 2 samples");
        }
        const std::size_t n = X.size();
        n_features_ = X[0].size();
        if (n_features_ == 0 || n_components_ > n_features_) {
            throw std::invalid_argument("n_components must be in [1, n_features]");
        }
        for (const auto& row : X) {
            if (row.size() != n_features_) throw std::invalid_argument("Inconsistent feature dimensions");
        }

        mean_.assign(n_features_, 0.0);
        for (const auto& row : X) {
            for (std::size_t j = 0; j < n_features_; ++j) {
                mean_[j] += row[j];
            }
        }
        for (double& m : mean_) {
            m /= static_cast<double>(n);
        }

        std::vector<std::vector<double>> cov(n_features_, std::vector<double>(n_features_, 0.0));
        const double inv_n_minus_1 = 1.0 / static_cast<double>(n - 1);
        for (const auto& row : X) {
            for (std::size_t i = 0; i < n_features_; ++i) {
                const double ci = row[i] - mean_[i];
                for (std::size_t j = i; j < n_features_; ++j) {
                    cov[i][j] += ci * (row[j] - mean_[j]);
                }
            }
        }
        for (std::size_t i = 0; i < n_features_; ++i) {
            for (std::size_t j = i; j < n_features_; ++j) {
                cov[i][j] *= inv_n_minus_1;
                cov[j][i] = cov[i][j];
            }
        }

        std::vector<double> eigvals;
        std::vector<std::vector<double>> eigvecs;
        jacobi_eigen(cov, eigvals, eigvecs);

        std::vector<std::size_t> order(n_features_);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return eigvals[a] > eigvals[b];
        });

        double total_var = 0.0;
        for (double v : eigvals) {
            total_var += std::max(0.0, v);
        }

        components_.assign(n_components_, std::vector<double>(n_features_, 0.0));
        explained_variance_.assign(n_components_, 0.0);
        explained_variance_ratio_.assign(n_components_, 0.0);

        for (std::size_t c = 0; c < n_components_; ++c) {
            const std::size_t idx = order[c];
            explained_variance_[c] = std::max(0.0, eigvals[idx]);
            explained_variance_ratio_[c] = total_var > 0.0 ? (explained_variance_[c] / total_var) : 0.0;
            for (std::size_t j = 0; j < n_features_; ++j) {
                components_[c][j] = eigvecs[j][idx];
            }
        }
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        if (components_.empty()) throw std::runtime_error("PCA must be fitted before transform");
        std::vector<std::vector<double>> proj(X.size(), std::vector<double>(n_components_, 0.0));
        for (std::size_t i = 0; i < X.size(); ++i) {
            if (X[i].size() != n_features_) throw std::invalid_argument("Feature count mismatch");
            for (std::size_t c = 0; c < n_components_; ++c) {
                double dot = 0.0;
                for (std::size_t j = 0; j < n_features_; ++j) {
                    dot += (X[i][j] - mean_[j]) * components_[c][j];
                }
                proj[i][c] = dot;
            }
        }
        return proj;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& Z) const {
        if (components_.empty()) throw std::runtime_error("PCA must be fitted before inverse_transform");
        std::vector<std::vector<double>> rec(Z.size(), std::vector<double>(n_features_, 0.0));
        for (std::size_t i = 0; i < Z.size(); ++i) {
            if (Z[i].size() != n_components_) throw std::invalid_argument("Component count mismatch");
            for (std::size_t j = 0; j < n_features_; ++j) {
                double val = mean_[j];
                for (std::size_t c = 0; c < n_components_; ++c) {
                    val += Z[i][c] * components_[c][j];
                }
                rec[i][j] = val;
            }
        }
        return rec;
    }

    const std::vector<std::vector<double>>& components() const { return components_; }
    const std::vector<double>& explained_variance() const { return explained_variance_; }
    const std::vector<double>& explained_variance_ratio() const { return explained_variance_ratio_; }
    const std::vector<double>& mean() const { return mean_; }

private:
    static void jacobi_eigen(std::vector<std::vector<double>> a,
                             std::vector<double>& eigenvalues,
                             std::vector<std::vector<double>>& eigenvectors,
                             std::size_t max_sweeps = 100) {
        const std::size_t n = a.size();
        eigenvectors.assign(n, std::vector<double>(n, 0.0));
        for (std::size_t i = 0; i < n; ++i) eigenvectors[i][i] = 1.0;

        for (std::size_t sweep = 0; sweep < max_sweeps; ++sweep) {
            double max_off = 0.0;
            std::size_t p = 0, q = 0;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = i + 1; j < n; ++j) {
                    const double val = std::abs(a[i][j]);
                    if (val > max_off) {
                        max_off = val;
                        p = i;
                        q = j;
                    }
                }
            }
            if (max_off < 1e-12) break;

            const double app = a[p][p];
            const double aqq = a[q][q];
            const double apq = a[p][q];
            const double tau = (aqq - app) / (2.0 * apq);
            const double t = (tau >= 0.0)
                ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            for (std::size_t r = 0; r < n; ++r) {
                if (r == p || r == q) continue;
                const double arp = a[r][p];
                const double arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            for (std::size_t r = 0; r < n; ++r) {
                const double vrp = eigenvectors[r][p];
                const double vrq = eigenvectors[r][q];
                eigenvectors[r][p] = c * vrp - s * vrq;
                eigenvectors[r][q] = s * vrp + c * vrq;
            }
        }
        eigenvalues.resize(n);
        for (std::size_t i = 0; i < n; ++i) eigenvalues[i] = a[i][i];
    }

    std::size_t n_components_;
    std::size_t n_features_;
    std::vector<double> mean_;
    std::vector<std::vector<double>> components_;
    std::vector<double> explained_variance_;
    std::vector<double> explained_variance_ratio_;
};

}
