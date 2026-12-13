# Logistic Regression Library (`logistic_regression`)

A header-only C++17 library providing binary `LogisticRegression` and multinomial `SoftmaxRegression` with optional L2 regularization.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "logistic_regression/logistic_regression.hpp"
```

## API Reference

Namespace: `ai::logistic_regression`

- `LogisticRegression(lr = 0.1, max_iter = 1000, l2_reg = 0.0, tol = 1e-6)`: `fit(X, y)`, `predict_proba(X)`, `predict(X, threshold = 0.5)`, `accuracy(X, y)`
- `SoftmaxRegression(num_classes, lr = 0.1, max_iter = 1000, l2_reg = 0.0)`: `fit(X, y)`, `predict_proba(X)`, `predict(X)`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "logistic_regression/logistic_regression.hpp"

int main() {
    ai::logistic_regression::LogisticRegression clf(0.5, 500);
    std::vector<std::vector<double>> X = {{0.0, 0.0}, {0.1, 0.2}, {2.0, 2.1}, {2.5, 1.9}};
    std::vector<int> y = {0, 0, 1, 1};
    clf.fit(X, y);
    std::cout << "Accuracy: " << clf.accuracy(X, y) << "\n";
    return 0;
}
```
