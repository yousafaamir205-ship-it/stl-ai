# data_scaler

Self-contained C++17 header-only library providing numeric feature scaling and categorical encoding utilities (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `LabelEncoder`, and `OneHotEncoder`).

## Requirements

- C++17 compatible compiler (e.g., `g++ -std=c++17`, `clang++ -std=c++17`, or MSVC `/std:c++17`)
- Standard C++17 STL only (no external dependencies)

## How to Include

Copy `data_scaler.hpp` into your include path and include it directly:

```cpp
#include "data_scaler.hpp"
```

All symbols reside in `namespace ai::data_scaler`.

## API Reference

### `StandardScaler`

Standardizes features by removing the mean and scaling to unit variance using Welford's numerically stable online algorithm. Columns with variance below `eps` keep scale `1.0`.

- `explicit StandardScaler(bool with_mean = true, bool with_std = true, double eps = 1e-12)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const`
- `const std::vector<double>& mean() const`
- `const std::vector<double>& scale() const`
- `bool is_fitted() const`
- `std::size_t n_features() const`

### `MinMaxScaler`

Scales each feature independently to `[feature_min, feature_max]`.

- `explicit MinMaxScaler(double feature_min = 0.0, double feature_max = 1.0, double eps = 1e-12)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const`
- `const std::vector<double>& data_min() const`
- `const std::vector<double>& data_max() const`
- `const std::vector<double>& scale() const`
- `const std::vector<double>& offset() const`
- `bool is_fitted() const`
- `std::size_t n_features() const`

### `RobustScaler`

Removes the median and scales features according to the quantile range `(q_high - q_low)` (default IQR: 25th to 75th percentile) using linear interpolation.

- `explicit RobustScaler(double q_low = 25.0, double q_high = 75.0, bool with_centering = true, bool with_scaling = true, double eps = 1e-12)`
- `void fit(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<double>>& X)`
- `std::vector<std::vector<double>> inverse_transform(const std::vector<std::vector<double>>& X) const`
- `const std::vector<double>& center() const`
- `const std::vector<double>& scale() const`
- `bool is_fitted() const`
- `std::size_t n_features() const`

### `LabelEncoder`

Encodes string class labels into consecutive integers `[0, n_classes - 1]` sorted lexicographically.

- `LabelEncoder()`
- `void fit(const std::vector<std::string>& y)`
- `std::vector<int> transform(const std::vector<std::string>& y) const`
- `std::vector<int> fit_transform(const std::vector<std::string>& y)`
- `std::vector<std::string> inverse_transform(const std::vector<int>& y) const`
- `const std::vector<std::string>& classes() const`
- `bool is_fitted() const`

### `OneHotEncoder`

Encodes 2D categorical string matrices into one-hot binary vectors.

- `explicit OneHotEncoder(bool handle_unknown_ignore = false)`
- `void fit(const std::vector<std::vector<std::string>>& X)`
- `std::vector<std::vector<double>> transform(const std::vector<std::vector<std::string>>& X) const`
- `std::vector<std::vector<double>> fit_transform(const std::vector<std::vector<std::string>>& X)`
- `std::vector<std::vector<std::string>> inverse_transform(const std::vector<std::vector<double>>& X) const`
- `const std::vector<std::vector<std::string>>& categories() const`
- `std::size_t total_encoded_features() const`
- `bool is_fitted() const`

## Complete Example

```cpp
#include "data_scaler.hpp"
#include <iostream>
#include <string>
#include <vector>

int main() {
    using namespace ai::data_scaler;

    std::vector<std::vector<double>> features = {
        {10.0, 200.0},
        {20.0, 300.0},
        {30.0, 400.0},
        {40.0, 1000.0}
    };

    StandardScaler std_scaler;
    auto z = std_scaler.fit_transform(features);
    auto z_inv = std_scaler.inverse_transform(z);

    MinMaxScaler mm_scaler(-1.0, 1.0);
    auto mm = mm_scaler.fit_transform(features);

    RobustScaler rob_scaler;
    auto rob = rob_scaler.fit_transform(features);

    std::cout << "Standardized[0][0]: " << z[0][0]
              << " Recovered: " << z_inv[0][0] << "\n";
    std::cout << "MinMax[3][1]: " << mm[3][1] << "\n";
    std::cout << "Robust[3][1]: " << rob[3][1] << "\n";

    LabelEncoder label_enc;
    std::vector<std::string> labels = {"cat", "dog", "cat", "bird"};
    auto ids = label_enc.fit_transform(labels);
    auto recovered_labels = label_enc.inverse_transform(ids);

    std::cout << "Encoded labels: ";
    for (int id : ids) {
        std::cout << id << " ";
    }
    std::cout << "\nDecoded first: " << recovered_labels[0] << "\n";

    OneHotEncoder ohe(true);
    std::vector<std::vector<std::string>> cats = {
        {"red", "small"},
        {"blue", "large"},
        {"red", "large"}
    };
    auto encoded = ohe.fit_transform(cats);
    auto decoded = ohe.inverse_transform(encoded);
    std::cout << "OneHot width: " << ohe.total_encoded_features()
              << " Decoded[1][0]: " << decoded[1][0] << "\n";

    return 0;
}
```
