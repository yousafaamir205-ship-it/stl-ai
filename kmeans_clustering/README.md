# K-Means Clustering Library (`kmeans_clustering`)

A header-only C++17 implementation of K-Means clustering featuring K-Means++ and random initialization, centroid transform distances, and inertia scoring.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "kmeans_clustering/kmeans_clustering.hpp"
```

## API Reference

Namespace: `ai::kmeans_clustering`

- `enum class InitStrategy { KMeansPlusPlus, Random };`
- `KMeans(std::size_t n_clusters, std::size_t max_iter = 300, double tol = 1e-4, InitStrategy init = InitStrategy::KMeansPlusPlus, std::uint64_t seed = 42)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::size_t> predict(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const`
- `centroids()`, `inertia()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "kmeans_clustering/kmeans_clustering.hpp"

int main() {
    ai::kmeans_clustering::KMeans km(2);
    std::vector<std::vector<double>> X = {{0.0, 0.0}, {0.5, 0.2}, {10.0, 10.0}, {10.2, 9.8}};
    km.fit(X);
    auto labels = km.predict(X);
    std::cout << "Labels: " << labels[0] << ", " << labels[2] << ", inertia=" << km.inertia() << "\n";
    return 0;
}
```
