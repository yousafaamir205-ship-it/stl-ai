# Gradient Boosting (`gradient_boosting.hpp`)

## Overview
A self-contained, header-only C++17 implementation of Gradient Boosted Decision Trees (GBDT) using shallow CART regression trees as weak learners:
- `GradientBoostingRegressor`: Minimizes Mean Squared Error (MSE) via negative gradient residual fitting.
- `GradientBoostingClassifier`: Binary classifier minimizing Bernoulli log-loss (binary cross-entropy) with log-odds initialization and Newton-Raphson leaf updates.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
```cpp
#include "gradient_boosting.hpp"
```

All symbols reside in `namespace ai::gradient_boosting`.

## API Reference

### `class GradientBoostingRegressor`
- `GradientBoostingRegressor(std::size_t n_estimators = 100, double learning_rate = 0.1, int max_depth = 3, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, double subsample = 1.0, unsigned int random_state = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y)`: Fits `n_estimators` additive trees to pseudo-residuals.
- `std::vector<double> predict(const std::vector<std::vector<double>>& X) const`: Returns continuous predictions.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const`: Returns $R^2$ score.
- `const std::vector<double>& train_loss() const`: Per-stage MSE on the training set.
- `const std::vector<double>& feature_importances() const`: Normalized feature importances summing to `1.0`.
- `std::size_t n_features() const`: Number of input features.

### `class GradientBoostingClassifier`
- `GradientBoostingClassifier(std::size_t n_estimators = 100, double learning_rate = 0.1, int max_depth = 3, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, double subsample = 1.0, unsigned int random_state = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Fits a binary log-loss gradient boosted ensemble (`y` must contain exactly 2 distinct classes).
- `std::vector<double> decision_function(const std::vector<std::vector<double>>& X) const`: Returns raw log-odds predictions.
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`: Returns `[P(class_0), P(class_1)]` per sample.
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted class labels.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`: Returns classification accuracy.
- `const std::vector<int>& classes() const`: Sorted unique binary class labels.
- `const std::vector<double>& train_loss() const`: Per-stage binary log-loss on the training set.
- `const std::vector<double>& feature_importances() const`: Normalized feature importances.
- `std::size_t n_features() const`: Number of input features.

## Example

```cpp
#include "gradient_boosting.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::gradient_boosting;

    std::vector<std::vector<double>> X_reg = {{1.0}, {2.0}, {3.0}, {4.0}, {5.0}};
    std::vector<double> y_reg = {1.0, 4.0, 9.0, 16.0, 25.0};

    GradientBoostingRegressor gbr(50, 0.15, 2);
    gbr.fit(X_reg, y_reg);
    std::cout << "GBR R2: " << gbr.score(X_reg, y_reg) << "\n";

    std::vector<std::vector<double>> X_cls = {
        {0.0, 0.0}, {0.2, 0.1}, {0.1, 0.3},
        {1.0, 1.0}, {0.9, 0.8}, {0.8, 0.9}
    };
    std::vector<int> y_cls = {0, 0, 0, 1, 1, 1};

    GradientBoostingClassifier gbc(40, 0.2, 2);
    gbc.fit(X_cls, y_cls);
    auto probs = gbc.predict_proba({{0.1, 0.1}, {0.9, 0.9}});
    std::cout << "GBC accuracy: " << gbc.score(X_cls, y_cls) << "\n";
    std::cout << "P(class=1): " << probs[0][1] << ", " << probs[1][1] << "\n";

    return 0;
}
```
