#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai {
namespace model_metrics {

enum class Average {
    Binary,
    Macro
};

struct ConfusionMatrixResult {
    std::vector<int> labels;
    std::vector<std::vector<std::size_t>> matrix;
};

namespace detail {

template <typename T>
inline void validate_pair(const std::vector<int>& y_true, const std::vector<T>& y_pred, const char* caller) {
    if (y_true.empty()) {
        throw std::invalid_argument(std::string(caller) + ": input vectors must not be empty");
    }
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument(std::string(caller) + ": y_true and y_pred sizes must match");
    }
}

inline void validate_regression_pair(const std::vector<double>& y_true, const std::vector<double>& y_pred, const char* caller) {
    if (y_true.empty()) {
        throw std::invalid_argument(std::string(caller) + ": input vectors must not be empty");
    }
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument(std::string(caller) + ": y_true and y_pred sizes must match");
    }
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (!std::isfinite(y_true[i]) || !std::isfinite(y_pred[i])) {
            throw std::invalid_argument(std::string(caller) + ": non-finite value encountered");
        }
    }
}

}

inline double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred) {
    detail::validate_pair(y_true, y_pred, "accuracy");
    std::size_t correct = 0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_true[i] == y_pred[i]) {
            ++correct;
        }
    }
    return static_cast<double>(correct) / static_cast<double>(y_true.size());
}

inline ConfusionMatrixResult confusion_matrix(
    const std::vector<int>& y_true,
    const std::vector<int>& y_pred,
    const std::vector<int>& labels = {}) {
    detail::validate_pair(y_true, y_pred, "confusion_matrix");

    ConfusionMatrixResult res;
    if (labels.empty()) {
        std::set<int> uniq;
        uniq.insert(y_true.begin(), y_true.end());
        uniq.insert(y_pred.begin(), y_pred.end());
        res.labels.assign(uniq.begin(), uniq.end());
    } else {
        std::set<int> seen;
        for (int lbl : labels) {
            if (!seen.insert(lbl).second) {
                throw std::invalid_argument("confusion_matrix: duplicate labels provided");
            }
        }
        res.labels = labels;
    }

    const std::size_t k = res.labels.size();
    std::map<int, std::size_t> label_to_idx;
    for (std::size_t i = 0; i < k; ++i) {
        label_to_idx[res.labels[i]] = i;
    }

    res.matrix.assign(k, std::vector<std::size_t>(k, 0));
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        auto it_t = label_to_idx.find(y_true[i]);
        auto it_p = label_to_idx.find(y_pred[i]);
        if (it_t != label_to_idx.end() && it_p != label_to_idx.end()) {
            res.matrix[it_t->second][it_p->second] += 1;
        }
    }
    return res;
}

inline double precision(
    const std::vector<int>& y_true,
    const std::vector<int>& y_pred,
    Average avg = Average::Binary,
    int pos_label = 1,
    double zero_division = 0.0) {
    detail::validate_pair(y_true, y_pred, "precision");
    if (avg == Average::Binary) {
        std::size_t tp = 0;
        std::size_t fp = 0;
        for (std::size_t i = 0; i < y_true.size(); ++i) {
            if (y_pred[i] == pos_label) {
                if (y_true[i] == pos_label) {
                    ++tp;
                } else {
                    ++fp;
                }
            }
        }
        const std::size_t denom = tp + fp;
        return denom == 0 ? zero_division : static_cast<double>(tp) / static_cast<double>(denom);
    }

    const auto cm = confusion_matrix(y_true, y_pred);
    const std::size_t k = cm.labels.size();
    double sum = 0.0;
    for (std::size_t c = 0; c < k; ++c) {
        const std::size_t tp = cm.matrix[c][c];
        std::size_t col_sum = 0;
        for (std::size_t r = 0; r < k; ++r) {
            col_sum += cm.matrix[r][c];
        }
        sum += (col_sum == 0) ? zero_division : static_cast<double>(tp) / static_cast<double>(col_sum);
    }
    return sum / static_cast<double>(k);
}

inline double recall(
    const std::vector<int>& y_true,
    const std::vector<int>& y_pred,
    Average avg = Average::Binary,
    int pos_label = 1,
    double zero_division = 0.0) {
    detail::validate_pair(y_true, y_pred, "recall");
    if (avg == Average::Binary) {
        std::size_t tp = 0;
        std::size_t fn = 0;
        for (std::size_t i = 0; i < y_true.size(); ++i) {
            if (y_true[i] == pos_label) {
                if (y_pred[i] == pos_label) {
                    ++tp;
                } else {
                    ++fn;
                }
            }
        }
        const std::size_t denom = tp + fn;
        return denom == 0 ? zero_division : static_cast<double>(tp) / static_cast<double>(denom);
    }

    const auto cm = confusion_matrix(y_true, y_pred);
    const std::size_t k = cm.labels.size();
    double sum = 0.0;
    for (std::size_t r = 0; r < k; ++r) {
        const std::size_t tp = cm.matrix[r][r];
        std::size_t row_sum = 0;
        for (std::size_t c = 0; c < k; ++c) {
            row_sum += cm.matrix[r][c];
        }
        sum += (row_sum == 0) ? zero_division : static_cast<double>(tp) / static_cast<double>(row_sum);
    }
    return sum / static_cast<double>(k);
}

inline double f1_score(
    const std::vector<int>& y_true,
    const std::vector<int>& y_pred,
    Average avg = Average::Binary,
    int pos_label = 1,
    double zero_division = 0.0) {
    detail::validate_pair(y_true, y_pred, "f1_score");
    if (avg == Average::Binary) {
        std::size_t tp = 0;
        std::size_t fp = 0;
        std::size_t fn = 0;
        for (std::size_t i = 0; i < y_true.size(); ++i) {
            const bool t_pos = (y_true[i] == pos_label);
            const bool p_pos = (y_pred[i] == pos_label);
            if (t_pos && p_pos) {
                ++tp;
            } else if (!t_pos && p_pos) {
                ++fp;
            } else if (t_pos && !p_pos) {
                ++fn;
            }
        }
        const std::size_t denom = 2 * tp + fp + fn;
        return denom == 0 ? zero_division : static_cast<double>(2 * tp) / static_cast<double>(denom);
    }

    const auto cm = confusion_matrix(y_true, y_pred);
    const std::size_t k = cm.labels.size();
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const std::size_t tp = cm.matrix[i][i];
        std::size_t row_sum = 0;
        std::size_t col_sum = 0;
        for (std::size_t j = 0; j < k; ++j) {
            row_sum += cm.matrix[i][j];
            col_sum += cm.matrix[j][i];
        }
        const std::size_t denom = row_sum + col_sum;
        sum += (denom == 0) ? zero_division : static_cast<double>(2 * tp) / static_cast<double>(denom);
    }
    return sum / static_cast<double>(k);
}

inline double roc_auc(
    const std::vector<int>& y_true,
    const std::vector<double>& y_score,
    int pos_label = 1) {
    detail::validate_pair(y_true, y_score, "roc_auc");
    for (double s : y_score) {
        if (!std::isfinite(s)) {
            throw std::invalid_argument("roc_auc: non-finite score encountered");
        }
    }

    std::size_t n_pos = 0;
    std::size_t n_neg = 0;
    std::vector<std::pair<double, int>> items;
    items.reserve(y_true.size());
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const int is_pos = (y_true[i] == pos_label) ? 1 : 0;
        if (is_pos == 1) {
            ++n_pos;
        } else {
            ++n_neg;
        }
        items.emplace_back(y_score[i], is_pos);
    }

    if (n_pos == 0 || n_neg == 0) {
        throw std::invalid_argument("roc_auc: both positive and negative classes must be present");
    }

    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    double auc = 0.0;
    double tp = 0.0;
    double fp = 0.0;
    double prev_tp = 0.0;
    double prev_fp = 0.0;

    std::size_t i = 0;
    while (i < items.size()) {
        std::size_t j = i;
        while (j < items.size() && items[j].first == items[i].first) {
            if (items[j].second == 1) {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            ++j;
        }
        const double tpr_prev = prev_tp / static_cast<double>(n_pos);
        const double tpr_curr = tp / static_cast<double>(n_pos);
        const double fpr_prev = prev_fp / static_cast<double>(n_neg);
        const double fpr_curr = fp / static_cast<double>(n_neg);
        auc += 0.5 * (fpr_curr - fpr_prev) * (tpr_curr + tpr_prev);
        prev_tp = tp;
        prev_fp = fp;
        i = j;
    }

    return auc;
}

inline double log_loss(
    const std::vector<int>& y_true,
    const std::vector<double>& y_prob,
    double eps = 1e-15) {
    detail::validate_pair(y_true, y_prob, "log_loss");
    if (!(eps > 0.0 && eps < 0.5) || !std::isfinite(eps)) {
        throw std::invalid_argument("log_loss: eps must be in (0, 0.5)");
    }

    double total = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_true[i] != 0 && y_true[i] != 1) {
            throw std::invalid_argument("log_loss: binary y_true labels must be 0 or 1");
        }
        if (!std::isfinite(y_prob[i])) {
            throw std::invalid_argument("log_loss: non-finite probability encountered");
        }
        const double p = std::min(1.0 - eps, std::max(eps, y_prob[i]));
        if (y_true[i] == 1) {
            total -= std::log(p);
        } else {
            total -= std::log(1.0 - p);
        }
    }
    return total / static_cast<double>(y_true.size());
}

inline double log_loss(
    const std::vector<int>& y_true,
    const std::vector<std::vector<double>>& y_prob,
    double eps = 1e-15) {
    detail::validate_pair(y_true, y_prob, "log_loss");
    if (!(eps > 0.0 && eps < 0.5) || !std::isfinite(eps)) {
        throw std::invalid_argument("log_loss: eps must be in (0, 0.5)");
    }
    const std::size_t n_classes = y_prob[0].size();
    if (n_classes < 2) {
        throw std::invalid_argument("log_loss: multiclass probabilities must have >= 2 columns");
    }

    double total = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        if (y_prob[i].size() != n_classes) {
            throw std::invalid_argument("log_loss: inconsistent probability vector length");
        }
        if (y_true[i] < 0 || static_cast<std::size_t>(y_true[i]) >= n_classes) {
            throw std::invalid_argument("log_loss: class index out of range");
        }
        double row_sum = 0.0;
        std::vector<double> clipped(n_classes);
        for (std::size_t c = 0; c < n_classes; ++c) {
            if (!std::isfinite(y_prob[i][c])) {
                throw std::invalid_argument("log_loss: non-finite probability encountered");
            }
            clipped[c] = std::min(1.0 - eps, std::max(eps, y_prob[i][c]));
            row_sum += clipped[c];
        }
        const double p = clipped[static_cast<std::size_t>(y_true[i])] / row_sum;
        total -= std::log(std::max(eps, p));
    }
    return total / static_cast<double>(y_true.size());
}

inline double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    detail::validate_regression_pair(y_true, y_pred, "mse");
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const double diff = y_true[i] - y_pred[i];
        sum_sq += diff * diff;
    }
    return sum_sq / static_cast<double>(y_true.size());
}

inline double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    return std::sqrt(mse(y_true, y_pred));
}

inline double mae(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    detail::validate_regression_pair(y_true, y_pred, "mae");
    double sum_abs = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        sum_abs += std::abs(y_true[i] - y_pred[i]);
    }
    return sum_abs / static_cast<double>(y_true.size());
}

inline double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    detail::validate_regression_pair(y_true, y_pred, "r2_score");
    const double mean = std::accumulate(y_true.begin(), y_true.end(), 0.0) / static_cast<double>(y_true.size());
    double ss_res = 0.0;
    double ss_tot = 0.0;
    for (std::size_t i = 0; i < y_true.size(); ++i) {
        const double err = y_true[i] - y_pred[i];
        const double dev = y_true[i] - mean;
        ss_res += err * err;
        ss_tot += dev * dev;
    }
    if (ss_tot == 0.0) {
        return ss_res == 0.0 ? 1.0 : 0.0;
    }
    return 1.0 - (ss_res / ss_tot);
}

}
}
