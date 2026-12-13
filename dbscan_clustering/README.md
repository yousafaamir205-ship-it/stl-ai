# DBSCAN Clustering Library (`dbscan_clustering`)

A header-only C++17 implementation of Density-Based Spatial Clustering of Applications with Noise (DBSCAN) supporting Euclidean, Manhattan, and Cosine distances. Noise points are labeled `-1`.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "dbscan_clustering/dbscan_clustering.hpp"
```

## API Reference

Namespace: `ai::dbscan_clustering`

- `enum class DistanceMetric { Euclidean, Manhattan, Cosine };`
- `DBSCAN(double eps = 0.5, std::size_t min_samples = 5, DistanceMetric metric = DistanceMetric::Euclidean)`
- `std::vector<int> fit_predict(const std::vector<std::vector<double>>& X) const`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "dbscan_clustering/dbscan_clustering.hpp"

int main() {
    ai::dbscan_clustering::DBSCAN db(1.0, 2);
    std::vector<std::vector<double>> X = {
        {0.0, 0.0}, {0.2, 0.1}, {0.1, -0.1},
        {5.0, 5.0}, {5.2, 5.1},
        {20.0, 20.0}
    };
    auto labels = db.fit_predict(X);
    for (int l : labels) std::cout << l << " ";
    std::cout << "\n";
    return 0;
}
```
