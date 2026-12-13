# Linear Regression Library (`linear_regression`)

A header-only C++17 library implementing Ordinary Least Squares (`LinearRegression` via Normal Equation or Gradient Descent), L2-regularized `RidgeRegression`, and L1-regularized `LassoRegression` (via coordinate descent).

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "linear_regression/linear_regression.hpp"
```

## API Reference

Namespace: `ai::linear_regression`

- `LinearRegression(fit_intercept = true, use_gradient_descent = false, lr = 0.01, max_iter = 1000)`: `fit(X, y)`, `predict(X)`, `score(X, y)`, `weights()`, `intercept()`
- `RidgeRegression(alpha = 1.0, fit_intercept = true)`: `fit(X, y)`, `predict(X)`, `weights()`, `intercept()`
- `LassoRegression(alpha = 0.1, max_iter = 1000, tol = 1e-6, fit_intercept = true)`: `fit(X, y)`, `predict(X)`, `weights()`, `intercept()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "linear_regression/linear_regression.hpp"

int main() {
    using namespace ai::linear_regression;
    std::vector<std::vector<double>> X = {{1.0}, {2.0}, {3.0}, {4.0}};
    std::vector<double> y = {3.0, 5.0, 7.0, 9.0};

    LinearRegression ols;
    ols.fit(X, y);
    auto preds = ols.predict({{5.0}});
    std::cout << "Pred(5): " << preds[0] << ", R2: " << ols.score(X, y) << "\n";
    return 0;
}
```
