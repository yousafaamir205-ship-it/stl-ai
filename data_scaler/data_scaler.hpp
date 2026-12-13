#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace ai {
namespace data_scaler {

namespace detail {

inline void validate_non_empty_matrix(const std::vector<std::vector<double>>& X, const char* caller) {
    if (X.empty()) {
        throw std::invalid_argument(std::string(caller) + ": input matrix must not be empty");
    }
    const std::size_t n_cols = X[0].size();
    if (n_cols == 0) {
        throw std::invalid_argument(std::string(caller) + ": feature dimension must be > 0");
    }
    for (std::size_t i = 0; i < X.size(); ++i) {
        if (X[i].size() != n_cols) {
            throw std::invalid_argument(std::string(caller) + ": inconsistent row lengths");
        }
        for (std::size_t j = 0; j < n_cols; ++j) {
            if (!std::isfinite(X[i][j])) {
                throw std::invalid_argument(std::string(caller) + ": non-finite value encountered");
            }
        }
    }
}

inline void validate_feature_count(const std::vector<std::vector<double>>& X, std::size_t expected, const char* caller) {
    validate_non_empty_matrix(X, caller);
    if (X[0].size() != expected) {
        throw std::invalid_argument(std::string(caller) + ": feature count mismatch");
    }
}

inline double linear_quantile(std::vector<double>& sorted_vals, double percentile) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    if (sorted_vals.size() == 1) {
        return sorted_vals[0];
    }
    const double pos = (percentile / 100.0) * static_cast<double>(sorted_vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

}

class StandardScaler {
public:
    explicit StandardScaler(bool with_mean = true, bool with_std = true, double eps = 1e-12)
        : with_mean_(with_mean), with_std_(with_std), eps_(eps), fitted_(false) {
        if (!(eps_ > 0.0) || !std::isfinite(eps_)) {
            throw std::invalid_argument("StandardScaler: eps must be positive and finite");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        detail::validate_non_empty_matrix(X, "StandardScaler::fit");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = X[0].size();

        mean_.assign(n_cols, 0.0);
        scale_.assign(n_cols, 1.0);
        std::vector<double> m2(n_cols, 0.0);

        for (std::size_t i = 0; i < n_rows; ++i) {
            const double count = static_cast<double>(i + 1);
            for (std::size_t j = 0; j < n_cols; ++j) {
                const double delta = X[i][j] - mean_[j];
                mean_[j] += delta / count;
                const double delta2 = X[i][j] - mean_[j];
                m2[j] += delta * delta2;
            }
        }

        if (with_std_) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                const double var = m2[j] / static_cast<double>(n_rows);
                const double s = std::sqrt(var);
                scale_[j] = (s <= eps_) ? 1.0 : s;
            }
        }
        if (!with_mean_) {
            std::fill(mean_.begin(), mean_.end(), 0.0);
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("StandardScaler::transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, mean_.size(), "StandardScaler::transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = mean_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                double val = X[i][j];
                if (with_mean_) {
                    val -= mean_[j];
                }
                if (with_std_) {
                    val /= scale_[j];
                }
                out[i][j] = val;
            }
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("StandardScaler::inverse_transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, mean_.size(), "StandardScaler::inverse_transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = mean_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                double val = X[i][j];
                if (with_std_) {
                    val *= scale_[j];
                }
                if (with_mean_) {
                    val += mean_[j];
                }
                out[i][j] = val;
            }
        }
        return out;
    }

    const std::vector<double>& mean() const { return mean_; }
    const std::vector<double>& scale() const { return scale_; }
    bool is_fitted() const { return fitted_; }
    std::size_t n_features() const { return mean_.size(); }

private:
    bool with_mean_;
    bool with_std_;
    double eps_;
    bool fitted_;
    std::vector<double> mean_;
    std::vector<double> scale_;
};

class MinMaxScaler {
public:
    explicit MinMaxScaler(double feature_min = 0.0, double feature_max = 1.0, double eps = 1e-12)
        : feature_min_(feature_min), feature_max_(feature_max), eps_(eps), fitted_(false) {
        if (!std::isfinite(feature_min_) || !std::isfinite(feature_max_) || feature_min_ >= feature_max_) {
            throw std::invalid_argument("MinMaxScaler: feature_min must be < feature_max and finite");
        }
        if (!(eps_ > 0.0) || !std::isfinite(eps_)) {
            throw std::invalid_argument("MinMaxScaler: eps must be positive and finite");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        detail::validate_non_empty_matrix(X, "MinMaxScaler::fit");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = X[0].size();

        data_min_.assign(n_cols, std::numeric_limits<double>::infinity());
        data_max_.assign(n_cols, -std::numeric_limits<double>::infinity());
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                if (X[i][j] < data_min_[j]) {
                    data_min_[j] = X[i][j];
                }
                if (X[i][j] > data_max_[j]) {
                    data_max_[j] = X[i][j];
                }
            }
        }

        scale_.resize(n_cols);
        min_offset_.resize(n_cols);
        const double target_range = feature_max_ - feature_min_;
        for (std::size_t j = 0; j < n_cols; ++j) {
            const double data_range = data_max_[j] - data_min_[j];
            if (data_range <= eps_) {
                scale_[j] = 1.0;
                min_offset_[j] = feature_min_ - data_min_[j];
            } else {
                scale_[j] = target_range / data_range;
                min_offset_[j] = feature_min_ - data_min_[j] * scale_[j];
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("MinMaxScaler::transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, data_min_.size(), "MinMaxScaler::transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = data_min_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                if (data_max_[j] - data_min_[j] <= eps_) {
                    out[i][j] = feature_min_;
                } else {
                    out[i][j] = X[i][j] * scale_[j] + min_offset_[j];
                }
            }
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("MinMaxScaler::inverse_transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, data_min_.size(), "MinMaxScaler::inverse_transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = data_min_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                out[i][j] = (X[i][j] - min_offset_[j]) / scale_[j];
            }
        }
        return out;
    }

    const std::vector<double>& data_min() const { return data_min_; }
    const std::vector<double>& data_max() const { return data_max_; }
    const std::vector<double>& scale() const { return scale_; }
    const std::vector<double>& offset() const { return min_offset_; }
    bool is_fitted() const { return fitted_; }
    std::size_t n_features() const { return data_min_.size(); }

private:
    double feature_min_;
    double feature_max_;
    double eps_;
    bool fitted_;
    std::vector<double> data_min_;
    std::vector<double> data_max_;
    std::vector<double> scale_;
    std::vector<double> min_offset_;
};

class RobustScaler {
public:
    explicit RobustScaler(
        double q_low = 25.0,
        double q_high = 75.0,
        bool with_centering = true,
        bool with_scaling = true,
        double eps = 1e-12)
        : q_low_(q_low),
          q_high_(q_high),
          with_centering_(with_centering),
          with_scaling_(with_scaling),
          eps_(eps),
          fitted_(false) {
        if (!std::isfinite(q_low_) || !std::isfinite(q_high_) || q_low_ < 0.0 || q_high_ > 100.0 || q_low_ >= q_high_) {
            throw std::invalid_argument("RobustScaler: quantiles must satisfy 0 <= q_low < q_high <= 100");
        }
        if (!(eps_ > 0.0) || !std::isfinite(eps_)) {
            throw std::invalid_argument("RobustScaler: eps must be positive and finite");
        }
    }

    void fit(const std::vector<std::vector<double>>& X) {
        detail::validate_non_empty_matrix(X, "RobustScaler::fit");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = X[0].size();

        center_.assign(n_cols, 0.0);
        scale_.assign(n_cols, 1.0);
        std::vector<double> col(n_rows);

        for (std::size_t j = 0; j < n_cols; ++j) {
            for (std::size_t i = 0; i < n_rows; ++i) {
                col[i] = X[i][j];
            }
            std::sort(col.begin(), col.end());
            if (with_centering_) {
                center_[j] = detail::linear_quantile(col, 50.0);
            }
            if (with_scaling_) {
                const double low = detail::linear_quantile(col, q_low_);
                const double high = detail::linear_quantile(col, q_high_);
                const double iqr = high - low;
                scale_[j] = (iqr <= eps_) ? 1.0 : iqr;
            }
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("RobustScaler::transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, center_.size(), "RobustScaler::transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = center_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                double val = X[i][j];
                if (with_centering_) {
                    val -= center_[j];
                }
                if (with_scaling_) {
                    val /= scale_[j];
                }
                out[i][j] = val;
            }
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("RobustScaler::inverse_transform: scaler is not fitted");
        }
        detail::validate_feature_count(X, center_.size(), "RobustScaler::inverse_transform");
        const std::size_t n_rows = X.size();
        const std::size_t n_cols = center_.size();
        std::vector<std::vector<double>> out(n_rows, std::vector<double>(n_cols, 0.0));
        for (std::size_t i = 0; i < n_rows; ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                double val = X[i][j];
                if (with_scaling_) {
                    val *= scale_[j];
                }
                if (with_centering_) {
                    val += center_[j];
                }
                out[i][j] = val;
            }
        }
        return out;
    }

    const std::vector<double>& center() const { return center_; }
    const std::vector<double>& scale() const { return scale_; }
    bool is_fitted() const { return fitted_; }
    std::size_t n_features() const { return center_.size(); }

private:
    double q_low_;
    double q_high_;
    bool with_centering_;
    bool with_scaling_;
    double eps_;
    bool fitted_;
    std::vector<double> center_;
    std::vector<double> scale_;
};

class LabelEncoder {
public:
    LabelEncoder() : fitted_(false) {}

    void fit(const std::vector<std::string>& y) {
        if (y.empty()) {
            throw std::invalid_argument("LabelEncoder::fit: input labels must not be empty");
        }
        std::set<std::string> unique_labels(y.begin(), y.end());
        classes_.assign(unique_labels.begin(), unique_labels.end());
        label_to_id_.clear();
        for (std::size_t i = 0; i < classes_.size(); ++i) {
            label_to_id_[classes_[i]] = static_cast<int>(i);
        }
        fitted_ = true;
    }

    std::vector<int> transform(const std::vector<std::string>& y) const {
        if (!fitted_) {
            throw std::logic_error("LabelEncoder::transform: encoder is not fitted");
        }
        std::vector<int> out;
        out.reserve(y.size());
        for (const auto& label : y) {
            auto it = label_to_id_.find(label);
            if (it == label_to_id_.end()) {
                throw std::invalid_argument("LabelEncoder::transform: unseen label '" + label + "'");
            }
            out.push_back(it->second);
        }
        return out;
    }

    std::vector<int> fit_transform(const std::vector<std::string>& y) {
        fit(y);
        return transform(y);
    }

    std::vector<std::string> inverse_transform(const std::vector<int>& y) const {
        if (!fitted_) {
            throw std::logic_error("LabelEncoder::inverse_transform: encoder is not fitted");
        }
        std::vector<std::string> out;
        out.reserve(y.size());
        for (int id : y) {
            if (id < 0 || static_cast<std::size_t>(id) >= classes_.size()) {
                throw std::out_of_range("LabelEncoder::inverse_transform: label id out of range");
            }
            out.push_back(classes_[static_cast<std::size_t>(id)]);
        }
        return out;
    }

    const std::vector<std::string>& classes() const { return classes_; }
    bool is_fitted() const { return fitted_; }

private:
    bool fitted_;
    std::vector<std::string> classes_;
    std::map<std::string, int> label_to_id_;
};

class OneHotEncoder {
public:
    explicit OneHotEncoder(bool handle_unknown_ignore = false)
        : handle_unknown_ignore_(handle_unknown_ignore), total_features_(0), fitted_(false) {}

    void fit(const std::vector<std::vector<std::string>>& X) {
        if (X.empty() || X[0].empty()) {
            throw std::invalid_argument("OneHotEncoder::fit: input matrix must not be empty");
        }
        const std::size_t n_cols = X[0].size();
        for (const auto& row : X) {
            if (row.size() != n_cols) {
                throw std::invalid_argument("OneHotEncoder::fit: inconsistent row lengths");
            }
        }

        categories_.assign(n_cols, {});
        cat_to_offset_.assign(n_cols, {});
        total_features_ = 0;

        for (std::size_t j = 0; j < n_cols; ++j) {
            std::set<std::string> unique_cats;
            for (std::size_t i = 0; i < X.size(); ++i) {
                unique_cats.insert(X[i][j]);
            }
            categories_[j].assign(unique_cats.begin(), unique_cats.end());
            for (std::size_t k = 0; k < categories_[j].size(); ++k) {
                cat_to_offset_[j][categories_[j][k]] = total_features_ + k;
            }
            total_features_ += categories_[j].size();
        }
        fitted_ = true;
    }

    std::vector<std::vector<double>> transform(const std::vector<std::vector<std::string>>& X) const {
        if (!fitted_) {
            throw std::logic_error("OneHotEncoder::transform: encoder is not fitted");
        }
        if (X.empty()) {
            throw std::invalid_argument("OneHotEncoder::transform: input matrix must not be empty");
        }
        const std::size_t n_cols = categories_.size();
        for (const auto& row : X) {
            if (row.size() != n_cols) {
                throw std::invalid_argument("OneHotEncoder::transform: feature count mismatch");
            }
        }

        std::vector<std::vector<double>> out(X.size(), std::vector<double>(total_features_, 0.0));
        for (std::size_t i = 0; i < X.size(); ++i) {
            for (std::size_t j = 0; j < n_cols; ++j) {
                auto it = cat_to_offset_[j].find(X[i][j]);
                if (it == cat_to_offset_[j].end()) {
                    if (!handle_unknown_ignore_) {
                        throw std::invalid_argument("OneHotEncoder::transform: unknown category '" + X[i][j] + "'");
                    }
                } else {
                    out[i][it->second] = 1.0;
                }
            }
        }
        return out;
    }

    std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<std::string>>& X) {
        fit(X);
        return transform(X);
    }

    std::vector<std::vector<std::string>> inverse_transform(const std::vector<std::vector<double>>& X) const {
        if (!fitted_) {
            throw std::logic_error("OneHotEncoder::inverse_transform: encoder is not fitted");
        }
        detail::validate_feature_count(X, total_features_, "OneHotEncoder::inverse_transform");
        const std::size_t n_cols = categories_.size();
        std::vector<std::vector<std::string>> out(X.size(), std::vector<std::string>(n_cols));

        for (std::size_t i = 0; i < X.size(); ++i) {
            std::size_t offset = 0;
            for (std::size_t j = 0; j < n_cols; ++j) {
                const std::size_t k_len = categories_[j].size();
                std::size_t best_k = 0;
                double best_val = X[i][offset];
                for (std::size_t k = 1; k < k_len; ++k) {
                    if (X[i][offset + k] > best_val) {
                        best_val = X[i][offset + k];
                        best_k = k;
                    }
                }
                out[i][j] = categories_[j][best_k];
                offset += k_len;
            }
        }
        return out;
    }

    const std::vector<std::vector<std::string>>& categories() const { return categories_; }
    std::size_t total_encoded_features() const { return total_features_; }
    bool is_fitted() const { return fitted_; }

private:
    bool handle_unknown_ignore_;
    std::size_t total_features_;
    bool fitted_;
    std::vector<std::vector<std::string>> categories_;
    std::vector<std::map<std::string, std::size_t>> cat_to_offset_;
};

}
}
