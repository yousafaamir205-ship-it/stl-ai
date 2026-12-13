# PCA Decomposition Library (`pca_decomposition`)

A header-only C++17 implementation of Principal Component Analysis (PCA) using covariance matrix computation and Jacobi symmetric eigendecomposition.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "pca_decomposition/pca_decomposition.hpp"
```

## API Reference

Namespace: `ai::pca_decomposition`

Class `PCA`:
- `explicit PCA(std::size_t n_components)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& Z) const`
- `components()`, `explained_variance()`, `explained_variance_ratio()`, `mean()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "pca_decomposition/pca_decomposition.hpp"

int main() {
    ai::pca_decomposition::PCA pca(1);
    std::vector<std::vector<double>> X = {{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}, {4.0, 8.0}};
    auto z = pca.fit_transform(X);
    auto rec = pca.inverse_transform(z);
    std::cout << "Explained ratio: " << pca.explained_variance_ratio()[0]
              << ", reconstructed[0][0]: " << rec[0][0] << "\n";
    return 0;
}
```
