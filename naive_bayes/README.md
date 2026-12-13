# Naive Bayes (`naive_bayes.hpp`)

## Overview
A self-contained, header-only C++17 library providing three classic Naive Bayes classifiers with log-space probability normalization (log-sum-exp) for numerical stability:
- `GaussianNB`: Continuous features modeled with per-class Gaussian likelihoods and variance smoothing.
- `MultinomialNB`: Non-negative count/frequency features with Laplace/Lidstone $\alpha$ smoothing.
- `BernoulliNB`: Binary/binarized features modeling both feature presence and absence with $\alpha$ smoothing.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
```cpp
#include "naive_bayes.hpp"
```

All symbols reside in `namespace ai::naive_bayes`.

## API Reference

### `class GaussianNB`
- `explicit GaussianNB(double var_smoothing = 1e-9)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`
- `std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`
- `const std::vector<int>& classes() const`
- `const std::vector<double>& class_priors() const`
- `const std::vector<std::vector<double>>& theta() const`: Per-class feature means.
- `const std::vector<std::vector<double>>& var() const`: Per-class feature variances (including smoothing).

### `class MultinomialNB`
- `MultinomialNB(double alpha = 1.0, bool fit_prior = true)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Requires non-negative feature values.
- `std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`
- `const std::vector<int>& classes() const`
- `const std::vector<double>& class_log_prior() const`
- `const std::vector<std::vector<double>>& feature_log_prob() const`

### `class BernoulliNB`
- `BernoulliNB(double alpha = 1.0, double binarize = 0.0, bool fit_prior = true)`: Values `> binarize` map to `1.0`, others to `0.0` (pass `NaN` to treat non-zero as `1.0`).
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`
- `std::vector<std::vector<double>> predict_log_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`
- `const std::vector<int>& classes() const`
- `const std::vector<double>& class_log_prior() const`
- `const std::vector<std::vector<double>>& feature_log_prob() const`

## Example

```cpp
#include "naive_bayes.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::naive_bayes;

    std::vector<std::vector<double>> X_g = {
        {-1.0, -1.2}, {-0.8, -1.0}, {1.0, 1.1}, {1.2, 0.9}
    };
    std::vector<int> y = {0, 0, 1, 1};

    GaussianNB gnb;
    gnb.fit(X_g, y);
    std::cout << "GaussianNB accuracy: " << gnb.score(X_g, y) << "\n";

    std::vector<std::vector<double>> X_m = {
        {3.0, 0.0, 1.0}, {2.0, 1.0, 0.0},
        {0.0, 3.0, 2.0}, {1.0, 2.0, 3.0}
    };
    MultinomialNB mnb(1.0);
    mnb.fit(X_m, y);
    auto probs = mnb.predict_proba({{3.0, 0.0, 0.0}, {0.0, 3.0, 2.0}});
    std::cout << "MultinomialNB P(c=0|sample0): " << probs[0][0] << "\n";

    BernoulliNB bnb(1.0, 0.5);
    bnb.fit(X_m, y);
    std::cout << "BernoulliNB accuracy: " << bnb.score(X_m, y) << "\n";

    return 0;
}
```
