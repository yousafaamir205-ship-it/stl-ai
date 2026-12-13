# Decision Tree (`decision_tree.hpp`)

## Overview
A self-contained, header-only C++17 implementation of CART (Classification and Regression Trees) supporting both classification (`DecisionTreeClassifier` using Gini impurity or Shannon entropy) and regression (`DecisionTreeRegressor` using Mean Squared Error). Both models support depth limits, minimum split/leaf constraints, random feature subsampling (`max_features`), probability estimates, and normalized impurity-based feature importances.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
Copy `decision_tree.hpp` into your include path and include it directly:

```cpp
#include "decision_tree.hpp"
```

All symbols reside in `namespace ai::decision_tree`.

## API Reference

### `enum class Criterion`
Impurity metric for `DecisionTreeClassifier`:
- `Criterion::Gini`
- `Criterion::Entropy`

### `class DecisionTreeClassifier`
- `DecisionTreeClassifier(int max_depth = -1, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, Criterion criterion = Criterion::Gini, int max_features = -1, unsigned int random_state = 42)`
  - `max_depth`: Maximum tree depth (`-1` for unlimited).
  - `min_samples_split`: Minimum samples required to split an internal node (`>= 2`).
  - `min_samples_leaf`: Minimum samples required at each leaf node (`>= 1`).
  - `criterion`: `Criterion::Gini` or `Criterion::Entropy`.
  - `max_features`: Number of candidate features sampled at each split (`<= 0` uses all features).
  - `random_state`: Seed for feature subsampling.
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Fits the decision tree classifier on feature matrix `X` and integer class labels `y`.
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`: Returns class probability distributions per sample, aligned with `classes()`.
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted class labels.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`: Returns classification accuracy on `(X, y)`.
- `const std::vector<double>& feature_importances() const`: Normalized impurity reduction importances summing to `1.0`.
- `const std::vector<int>& classes() const`: Sorted unique class labels seen during `fit`.
- `std::size_t n_features() const`: Number of input features.

### `class DecisionTreeRegressor`
- `DecisionTreeRegressor(int max_depth = -1, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, int max_features = -1, unsigned int random_state = 42)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y)`: Fits the regression tree minimizing MSE.
- `std::vector<double> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted continuous values.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const`: Returns the coefficient of determination $R^2$.
- `const std::vector<double>& feature_importances() const`: Normalized MSE reduction importances summing to `1.0`.
- `std::size_t n_features() const`: Number of input features.

## Example

```cpp
#include "decision_tree.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::decision_tree;

    std::vector<std::vector<double>> X_cls = {
        {0.1, 0.2}, {0.2, 0.1}, {0.9, 0.8}, {0.8, 0.9}
    };
    std::vector<int> y_cls = {0, 0, 1, 1};

    DecisionTreeClassifier clf(3, 2, 1, Criterion::Gini);
    clf.fit(X_cls, y_cls);

    auto probs = clf.predict_proba({{0.15, 0.15}, {0.85, 0.85}});
    auto preds = clf.predict({{0.15, 0.15}, {0.85, 0.85}});
    std::cout << "Classifier accuracy: " << clf.score(X_cls, y_cls) << "\n";
    std::cout << "Predictions: " << preds[0] << ", " << preds[1] << "\n";
    std::cout << "P(class=1) for sample 1: " << probs[1][1] << "\n";

    std::vector<std::vector<double>> X_reg = {{1.0}, {2.0}, {3.0}, {4.0}};
    std::vector<double> y_reg = {2.0, 4.0, 6.0, 8.0};

    DecisionTreeRegressor reg(3, 2, 1);
    reg.fit(X_reg, y_reg);
    auto reg_preds = reg.predict({{1.5}, {3.5}});
    std::cout << "Regressor R2: " << reg.score(X_reg, y_reg) << "\n";
    std::cout << "Reg predictions: " << reg_preds[0] << ", " << reg_preds[1] << "\n";

    return 0;
}
```
