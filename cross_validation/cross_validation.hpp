#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ai {
namespace cross_validation {

struct SplitIndices {
    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
};

template <typename XType, typename YType>
struct TrainTestSplitResult {
    std::vector<XType> X_train;
    std::vector<XType> X_test;
    std::vector<YType> y_train;
    std::vector<YType> y_test;
};

namespace detail {

template <typename LabelType>
inline SplitIndices stratified_train_test_split_indices(
    const std::vector<LabelType>& labels,
    double test_size,
    bool shuffle,
    unsigned int random_state) {
    const std::size_t n_samples = labels.size();
    if (n_samples < 2) {
        throw std::invalid_argument("train_test_split: at least 2 samples are required");
    }
    if (!std::isfinite(test_size) || test_size <= 0.0 || test_size >= 1.0) {
        throw std::invalid_argument("train_test_split: test_size must be strictly between 0 and 1");
    }

    std::map<LabelType, std::vector<std::size_t>> class_indices;
    for (std::size_t i = 0; i < n_samples; ++i) {
        class_indices[labels[i]].push_back(i);
    }

    const std::size_t total_test = std::max<std::size_t>(
        1, std::min<std::size_t>(n_samples - 1, static_cast<std::size_t>(std::llround(test_size * static_cast<double>(n_samples)))));
    const std::size_t total_train = n_samples - total_test;
    if (total_test < class_indices.size() || total_train < class_indices.size()) {
        throw std::invalid_argument("train_test_split: test_size or train_size too small for stratified split");
    }

    std::mt19937 rng(random_state);
    SplitIndices out;
    std::vector<std::pair<LabelType, std::size_t>> remainders;
    std::size_t allocated_test = 0;

    std::map<LabelType, std::size_t> per_class_test;
    for (auto& kv : class_indices) {
        if (kv.second.size() < 2) {
            throw std::invalid_argument("train_test_split: every class must have at least 2 samples for stratification");
        }
        if (shuffle) {
            std::shuffle(kv.second.begin(), kv.second.end(), rng);
        }
        const double exact = test_size * static_cast<double>(kv.second.size());
        std::size_t n_cls_test = static_cast<std::size_t>(std::floor(exact));
        if (n_cls_test == 0) {
            n_cls_test = 1;
        }
        if (n_cls_test >= kv.second.size()) {
            n_cls_test = kv.second.size() - 1;
        }
        per_class_test[kv.first] = n_cls_test;
        allocated_test += n_cls_test;
        remainders.emplace_back(kv.first, kv.second.size());
    }

    if (allocated_test < total_test) {
        std::sort(remainders.begin(), remainders.end(), [&](const auto& a, const auto& b) {
            const double rem_a = test_size * static_cast<double>(a.second) - static_cast<double>(per_class_test[a.first]);
            const double rem_b = test_size * static_cast<double>(b.second) - static_cast<double>(per_class_test[b.first]);
            return rem_a > rem_b;
        });
        for (const auto& item : remainders) {
            if (allocated_test >= total_test) {
                break;
            }
            if (per_class_test[item.first] + 1 < item.second) {
                per_class_test[item.first] += 1;
                allocated_test += 1;
            }
        }
    } else if (allocated_test > total_test) {
        std::sort(remainders.begin(), remainders.end(), [&](const auto& a, const auto& b) {
            const double rem_a = test_size * static_cast<double>(a.second) - static_cast<double>(per_class_test[a.first]);
            const double rem_b = test_size * static_cast<double>(b.second) - static_cast<double>(per_class_test[b.first]);
            return rem_a < rem_b;
        });
        for (const auto& item : remainders) {
            if (allocated_test <= total_test) {
                break;
            }
            if (per_class_test[item.first] > 1) {
                per_class_test[item.first] -= 1;
                allocated_test -= 1;
            }
        }
    }

    for (const auto& kv : class_indices) {
        const std::size_t n_cls_test = per_class_test[kv.first];
        for (std::size_t i = 0; i < n_cls_test; ++i) {
            out.test.push_back(kv.second[i]);
        }
        for (std::size_t i = n_cls_test; i < kv.second.size(); ++i) {
            out.train.push_back(kv.second[i]);
        }
    }

    if (shuffle) {
        std::shuffle(out.train.begin(), out.train.end(), rng);
        std::shuffle(out.test.begin(), out.test.end(), rng);
    } else {
        std::sort(out.train.begin(), out.train.end());
        std::sort(out.test.begin(), out.test.end());
    }
    return out;
}

template <typename T>
inline std::vector<T> gather_by_indices(const std::vector<T>& data, const std::vector<std::size_t>& indices) {
    std::vector<T> out;
    out.reserve(indices.size());
    for (std::size_t idx : indices) {
        out.push_back(data[idx]);
    }
    return out;
}

template <typename Splitter, typename YType>
inline auto invoke_split(const Splitter& splitter, std::size_t n_samples, const std::vector<YType>& y, int)
    -> decltype(splitter.split(y)) {
    (void)n_samples;
    return splitter.split(y);
}

template <typename Splitter, typename YType>
inline auto invoke_split(const Splitter& splitter, std::size_t n_samples, const std::vector<YType>&, long)
    -> decltype(splitter.split(n_samples)) {
    return splitter.split(n_samples);
}

}

inline SplitIndices train_test_split_indices(
    std::size_t n_samples,
    double test_size = 0.25,
    bool shuffle = true,
    unsigned int random_state = 42,
    const std::vector<int>* stratify = nullptr) {
    if (stratify != nullptr) {
        if (stratify->size() != n_samples) {
            throw std::invalid_argument("train_test_split_indices: stratify size must match n_samples");
        }
        return detail::stratified_train_test_split_indices(*stratify, test_size, shuffle, random_state);
    }
    if (n_samples < 2) {
        throw std::invalid_argument("train_test_split_indices: n_samples must be >= 2");
    }
    if (!std::isfinite(test_size) || test_size <= 0.0 || test_size >= 1.0) {
        throw std::invalid_argument("train_test_split_indices: test_size must be strictly between 0 and 1");
    }

    const std::size_t n_test = std::max<std::size_t>(
        1, std::min<std::size_t>(n_samples - 1, static_cast<std::size_t>(std::llround(test_size * static_cast<double>(n_samples)))));
    const std::size_t n_train = n_samples - n_test;

    std::vector<std::size_t> indices(n_samples);
    std::iota(indices.begin(), indices.end(), 0);
    if (shuffle) {
        std::mt19937 rng(random_state);
        std::shuffle(indices.begin(), indices.end(), rng);
    }

    SplitIndices out;
    out.train.assign(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(n_train));
    out.test.assign(indices.begin() + static_cast<std::ptrdiff_t>(n_train), indices.end());
    return out;
}

template <typename XType, typename YType>
inline TrainTestSplitResult<XType, YType> train_test_split(
    const std::vector<XType>& X,
    const std::vector<YType>& y,
    double test_size = 0.25,
    bool shuffle = true,
    unsigned int random_state = 42,
    bool stratify = false) {
    if (X.size() != y.size()) {
        throw std::invalid_argument("train_test_split: X and y must have the same size");
    }
    const SplitIndices idx = stratify
        ? detail::stratified_train_test_split_indices(y, test_size, shuffle, random_state)
        : train_test_split_indices(X.size(), test_size, shuffle, random_state, nullptr);

    TrainTestSplitResult<XType, YType> res;
    res.X_train = detail::gather_by_indices(X, idx.train);
    res.X_test = detail::gather_by_indices(X, idx.test);
    res.y_train = detail::gather_by_indices(y, idx.train);
    res.y_test = detail::gather_by_indices(y, idx.test);
    return res;
}

class KFold {
public:
    explicit KFold(std::size_t n_splits = 5, bool shuffle = false, unsigned int random_state = 42)
        : n_splits_(n_splits), shuffle_(shuffle), random_state_(random_state) {
        if (n_splits_ < 2) {
            throw std::invalid_argument("KFold: n_splits must be >= 2");
        }
    }

    std::vector<SplitIndices> split(std::size_t n_samples) const {
        if (n_samples < n_splits_) {
            throw std::invalid_argument("KFold::split: n_samples must be >= n_splits");
        }
        std::vector<std::size_t> indices(n_samples);
        std::iota(indices.begin(), indices.end(), 0);
        if (shuffle_) {
            std::mt19937 rng(random_state_);
            std::shuffle(indices.begin(), indices.end(), rng);
        }

        const std::size_t base_size = n_samples / n_splits_;
        const std::size_t remainder = n_samples % n_splits_;

        std::vector<SplitIndices> folds(n_splits_);
        std::size_t cursor = 0;
        for (std::size_t f = 0; f < n_splits_; ++f) {
            const std::size_t fold_size = base_size + (f < remainder ? 1 : 0);
            folds[f].test.assign(
                indices.begin() + static_cast<std::ptrdiff_t>(cursor),
                indices.begin() + static_cast<std::ptrdiff_t>(cursor + fold_size));
            folds[f].train.reserve(n_samples - fold_size);
            folds[f].train.insert(
                folds[f].train.end(),
                indices.begin(),
                indices.begin() + static_cast<std::ptrdiff_t>(cursor));
            folds[f].train.insert(
                folds[f].train.end(),
                indices.begin() + static_cast<std::ptrdiff_t>(cursor + fold_size),
                indices.end());
            cursor += fold_size;
        }
        return folds;
    }

    std::size_t n_splits() const { return n_splits_; }

private:
    std::size_t n_splits_;
    bool shuffle_;
    unsigned int random_state_;
};

class StratifiedKFold {
public:
    explicit StratifiedKFold(std::size_t n_splits = 5, bool shuffle = false, unsigned int random_state = 42)
        : n_splits_(n_splits), shuffle_(shuffle), random_state_(random_state) {
        if (n_splits_ < 2) {
            throw std::invalid_argument("StratifiedKFold: n_splits must be >= 2");
        }
    }

    template <typename LabelType>
    std::vector<SplitIndices> split(const std::vector<LabelType>& y) const {
        const std::size_t n_samples = y.size();
        if (n_samples < n_splits_) {
            throw std::invalid_argument("StratifiedKFold::split: n_samples must be >= n_splits");
        }

        std::map<LabelType, std::vector<std::size_t>> class_indices;
        for (std::size_t i = 0; i < n_samples; ++i) {
            class_indices[y[i]].push_back(i);
        }

        for (const auto& kv : class_indices) {
            if (kv.second.size() < n_splits_) {
                throw std::invalid_argument("StratifiedKFold::split: smallest class has fewer samples than n_splits");
            }
        }

        std::mt19937 rng(random_state_);
        std::vector<std::vector<std::size_t>> test_folds(n_splits_);
        std::size_t fold_offset = 0;

        for (auto& kv : class_indices) {
            if (shuffle_) {
                std::shuffle(kv.second.begin(), kv.second.end(), rng);
            }
            for (std::size_t idx = 0; idx < kv.second.size(); ++idx) {
                const std::size_t target_fold = (fold_offset + idx) % n_splits_;
                test_folds[target_fold].push_back(kv.second[idx]);
            }
            fold_offset = (fold_offset + kv.second.size()) % n_splits_;
        }

        std::vector<SplitIndices> folds(n_splits_);
        for (std::size_t f = 0; f < n_splits_; ++f) {
            if (!shuffle_) {
                std::sort(test_folds[f].begin(), test_folds[f].end());
            }
            folds[f].test = test_folds[f];
            std::vector<char> in_test(n_samples, 0);
            for (std::size_t idx : test_folds[f]) {
                in_test[idx] = 1;
            }
            folds[f].train.reserve(n_samples - test_folds[f].size());
            for (std::size_t i = 0; i < n_samples; ++i) {
                if (!in_test[i]) {
                    folds[f].train.push_back(i);
                }
            }
        }
        return folds;
    }

    std::size_t n_splits() const { return n_splits_; }

private:
    std::size_t n_splits_;
    bool shuffle_;
    unsigned int random_state_;
};

template <typename XType, typename YType, typename Splitter, typename Evaluator>
inline std::vector<double> cross_val_score(
    const std::vector<XType>& X,
    const std::vector<YType>& y,
    const Splitter& splitter,
    Evaluator&& evaluator) {
    if (X.size() != y.size()) {
        throw std::invalid_argument("cross_val_score: X and y must have the same size");
    }
    if (X.empty()) {
        throw std::invalid_argument("cross_val_score: dataset must not be empty");
    }

    const std::vector<SplitIndices> folds = detail::invoke_split(splitter, X.size(), y, 0);
    std::vector<double> scores;
    scores.reserve(folds.size());

    for (const auto& fold : folds) {
        auto X_train = detail::gather_by_indices(X, fold.train);
        auto y_train = detail::gather_by_indices(y, fold.train);
        auto X_test = detail::gather_by_indices(X, fold.test);
        auto y_test = detail::gather_by_indices(y, fold.test);
        scores.push_back(static_cast<double>(evaluator(X_train, y_train, X_test, y_test)));
    }
    return scores;
}

}
}
