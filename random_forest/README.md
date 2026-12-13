# Random Forest (`random_forest.hpp`)

## Overview
A self-contained, header-only C++17 implementation of Random Forest ensembles for classification (`RandomForestClassifier`) and regression (`RandomForestRegressor`). Uses bootstrap aggregating (bagging) and random feature subsets at each split, aggregating tree predictions via averaged class probabilities (majority vote) for classification and arithmetic mean for regression.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
```cpp
#include "random_forest.hpp"
```

All symbols reside in `namespace ai::random_forest`.

## API Reference

### `enum class Criterion`
- `Criterion::Gini`
- `Criterion::Entropy`

### `class RandomForestClassifier`
- `RandomForestClassifier(std::size_t n_estimators = 100, int max_depth = -1, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, Criterion criterion = Criterion::Gini, int max_features = -1, bool bootstrap = true, unsigned int random_state = 42)`
  - `max_features <= 0` defaults to $\lfloor \sqrt{\text{n\_features}} \rfloor$ (at least 1).
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Trains the forest using bootstrap sampling (when `bootstrap == true`) and random feature subsets.
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`: Returns mean predicted class probabilities across all trees.
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted class labels (argmax of `predict_proba`).
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`: Returns classification accuracy.
- `const std::vector<double>& feature_importances() const`: Mean normalized feature importances across trees.
- `const std::vector<int>& classes() const`: Sorted unique class labels.
- `std::size_t n_estimators() const`: Number of trees in the forest.
- `std::size_t n_features() const`: Number of input features.

### `class RandomForestRegressor`
- `RandomForestRegressor(std::size_t n_estimators = 100, int max_depth = -1, std::size_t min_samples_split = 2, std::size_t min_samples_leaf = 1, int max_features = -1, bool bootstrap = true, unsigned int random_state = 42)`
  - `max_features <= 0` defaults to $\max(1, \lfloor \text{n\_features} / 3 \rfloor)$.
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y)`: Trains the regression forest.
- `std::vector<double> predict(const std::vector<std::vector<double>>& X) const`: Returns mean predicted values across all trees.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const`: Returns the $R^2$ score.
- `const std::vector<double>& feature_importances() const`: Mean normalized feature importances across trees.
- `std::size_t n_estimators() const`: Number of trees in the forest.
- `std::size_t n_features() const`: Number of input features.

## Example

```cpp
#include "random_forest.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::random_forest;

    std::vector<std::vector<double>> X_cls = {
        {0.0, 0.0}, {0.1, 0.2}, {0.2, 0.1},
        {1.0, 1.0}, {0.9, 0.8}, {0.8, 0.9}
    };
    std::vector<int> y_cls = {0, 0, 0, 1, 1, 1};

    RandomForestClassifier clf(25, 4);
    clf.fit(X_cls, y_cls);
    auto preds = clf.predict({{0.05, 0.05}, {0.95, 0.95}});
    std::cout << "RF Classifier Accuracy: " << clf.score(X_cls, y_cls) << "\n";
    std::cout << "Predictions: " << preds[0] << ", " << preds[1] << "\n";

    std::vector<std::vector<double>> X_reg = {
        {1.0, 0.0}, {2.0, 1.0}, {3.0, 0.0}, {4.0, 1.0}, {5.0, 0.0}
    };
    std::vector<double> y_reg = {2.0, 4.0, 6.0, 8.0, 10.0};

    RandomForestRegressor reg(25, 4, 2, 1, 2);
    reg.fit(X_reg, y_reg);
    std::cout << "RF Regressor R2: " << reg.score(X_reg, y_reg) << "\n";

    return 0;
}
```
