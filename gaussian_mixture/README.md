# Gaussian Mixture Model Library (`gaussian_mixture`)

A header-only C++17 implementation of a Diagonal-Covariance Gaussian Mixture Model (GMM) trained via Expectation-Maximization (EM), with log-likelihood, AIC, and BIC scoring.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "gaussian_mixture/gaussian_mixture.hpp"
```

## API Reference

Namespace: `ai::gaussian_mixture`

Class `GaussianMixture`:
- `GaussianMixture(n_components, max_iter = 100, tol = 1e-4, reg_covar = 1e-6, seed = 42)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::size_t> predict(const std::vector<std::vector<double>>& X) const`
- `std::vector<double> score_samples(const std::vector<std::vector<double>>& X) const`
- `double aic(std::size_t n_samples) const`
- `double bic(std::size_t n_samples) const`
- `weights()`, `means()`, `variances()`, `log_likelihood()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "gaussian_mixture/gaussian_mixture.hpp"

int main() {
    ai::gaussian_mixture::GaussianMixture gmm(2);
    std::vector<std::vector<double>> X = {
        {0.0, 0.1}, {0.2, -0.1}, {-0.1, 0.0},
        {5.0, 5.1}, {4.9, 5.2}, {5.1, 4.8}
    };
    gmm.fit(X);
    auto labels = gmm.predict(X);
    std::cout << "Cluster[0]=" << labels[0] << ", Cluster[3]=" << labels[3]
              << ", BIC=" << gmm.bic(X.size()) << "\n";
    return 0;
}
```
