# KNN Search (`knn_search.hpp`)

## Overview
A self-contained, header-only C++17 library providing a `KDTree` spatial index for fast $k$-nearest neighbor and radius queries alongside `KNNClassifier` and `KNNRegressor`. Supports Euclidean, Manhattan, and Cosine distance metrics as well as uniform and inverse-distance weighting.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
```cpp
#include "knn_search.hpp"
```

All symbols reside in `namespace ai::knn_search`.

## API Reference

### `enum class Metric`
- `Metric::Euclidean`
- `Metric::Manhattan`
- `Metric::Cosine`

### `enum class Weights`
- `Weights::Uniform`
- `Weights::Distance`

### `struct Neighbor`
- `std::size_t index`: Index of the point in the original dataset.
- `double distance`: Distance to the query point under the configured metric.

### `class KDTree`
- `void build(const std::vector<std::vector<double>>& points, Metric metric = Metric::Euclidean)`: Builds the KD-Tree index. For `Metric::Cosine`, non-zero vectors are L2-normalized internally for exact cosine ranking.
- `std::vector<Neighbor> k_nearest(const std::vector<double>& query, std::size_t k) const`: Returns up to `k` nearest neighbors sorted by ascending distance.
- `std::vector<Neighbor> radius_search(const std::vector<double>& query, double radius) const`: Returns all neighbors within `radius`, sorted by ascending distance.
- `std::size_t size() const`: Number of indexed points.
- `std::size_t n_features() const`: Dimensionality of indexed points.
- `Metric metric() const`: Configured distance metric.

### `class KNNClassifier`
- `KNNClassifier(std::size_t n_neighbors = 5, Metric metric = Metric::Euclidean, Weights weights = Weights::Uniform)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Indexes training samples and labels.
- `std::vector<std::vector<double>> predict_proba(const std::vector<std::vector<double>>& X) const`: Returns class probability distributions.
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted class labels.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`: Returns classification accuracy.
- `std::vector<Neighbor> kneighbors(const std::vector<double>& query) const`: Queries the `n_neighbors` nearest training points.
- `const std::vector<int>& classes() const`: Sorted unique class labels.

### `class KNNRegressor`
- `KNNRegressor(std::size_t n_neighbors = 5, Metric metric = Metric::Euclidean, Weights weights = Weights::Uniform)`
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<double>& y)`: Indexes training samples and continuous targets.
- `std::vector<double> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted values.
- `double score(const std::vector<std::vector<double>>& X, const std::vector<double>& y) const`: Returns the $R^2$ score.
- `std::vector<Neighbor> kneighbors(const std::vector<double>& query) const`: Queries the `n_neighbors` nearest training points.

## Example

```cpp
#include "knn_search.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::knn_search;

    std::vector<std::vector<double>> points = {
        {0.0, 0.0}, {0.2, 0.1}, {1.0, 1.0}, {1.2, 0.9}
    };
    KDTree tree;
    tree.build(points, Metric::Euclidean);
    auto nearest = tree.k_nearest({0.1, 0.1}, 2);
    std::cout << "Nearest index: " << nearest[0].index
              << ", dist: " << nearest[0].distance << "\n";

    std::vector<int> y_cls = {0, 0, 1, 1};
    KNNClassifier clf(3, Metric::Euclidean, Weights::Distance);
    clf.fit(points, y_cls);
    auto preds = clf.predict({{0.05, 0.05}, {1.1, 1.1}});
    std::cout << "KNN Classifier preds: " << preds[0] << ", " << preds[1] << "\n";

    std::vector<double> y_reg = {0.0, 0.3, 2.0, 2.1};
    KNNRegressor reg(2, Metric::Manhattan, Weights::Uniform);
    reg.fit(points, y_reg);
    std::cout << "KNN Regressor R2: " << reg.score(points, y_reg) << "\n";

    return 0;
}
```
