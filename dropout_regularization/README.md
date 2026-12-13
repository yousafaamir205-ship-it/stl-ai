# dropout_regularization

Header-only C++17 implementations of inverted `Dropout`, `SpatialDropout2D`, and L1/L2 weight regularizers (`WeightRegularizer`, `L1Regularizer`, `L2Regularizer`).

## Overview

- **`Dropout`**: Inverted dropout for 1D vectors (`Vec`) and 2D matrices (`Mat`). Scales active units by `1 / (1 - p)` during training, caches the mask for exact `backward()`, and acts as identity in evaluation mode.
- **`SpatialDropout2D`**: Channel-wise dropout for `[C][H][W]` (`Tensor3D`) and `[N][C][H][W]` (`Tensor4D`) feature maps, dropping entire channels together while preserving spatial correlation.
- **`WeightRegularizer` / `L1Regularizer` / `L2Regularizer`**: Computes penalty loss `l1_lambda * sum(|w|) + 0.5 * l2_lambda * sum(w^2)` and accumulates subgradients/gradients into weight gradient buffers.

## Requirements

- C++17 compatible compiler
- C++17 STL only (`<cmath>`, `<cstddef>`, `<cstdint>`, `<random>`, `<stdexcept>`, `<vector>`)

## How to Include

```cpp
#include "dropout_regularization.hpp"
```

All symbols live in `namespace ai::dropout_regularization`.

## API Reference

### Type Aliases
- `using Vec = std::vector<double>;`
- `using Mat = std::vector<Vec>;`
- `using Tensor3D = std::vector<Mat>;`
- `using Tensor4D = std::vector<Tensor3D>;`

### `Dropout`
- `explicit Dropout(double p = 0.5, std::uint64_t seed = 42)`
- `void set_training(bool training) noexcept`, `bool is_training() const noexcept`
- `void set_seed(std::uint64_t seed)`, `double p() const noexcept`
- `Vec forward(const Vec& x)`, `Vec backward(const Vec& grad_output) const`
- `Mat forward(const Mat& x)`, `Mat backward(const Mat& grad_output) const`
- `const Vec& last_mask_1d() const noexcept`, `const Mat& last_mask_2d() const noexcept`

### `SpatialDropout2D`
- `explicit SpatialDropout2D(double p = 0.5, std::uint64_t seed = 42)`
- `void set_training(bool training) noexcept`, `bool is_training() const noexcept`
- `void set_seed(std::uint64_t seed)`, `double p() const noexcept`
- `Tensor3D forward(const Tensor3D& x)`, `Tensor3D backward(const Tensor3D& grad_output) const`
- `Tensor4D forward(const Tensor4D& x)`, `Tensor4D backward(const Tensor4D& grad_output) const`
- `const Vec& last_channel_mask_3d() const noexcept`, `const Mat& last_channel_mask_4d() const noexcept`

### `WeightRegularizer`, `L1Regularizer`, `L2Regularizer`
- `explicit WeightRegularizer(double l1_lambda = 0.0, double l2_lambda = 0.0)`
- `explicit L1Regularizer(double lambda = 1e-4)`
- `explicit L2Regularizer(double lambda = 1e-4)`
- `double loss(const Vec& weights) const noexcept`, `double loss(const Mat& weights) const noexcept`
- `void add_grad(const Vec& weights, Vec& grads) const`, `void add_grad(const Mat& weights, Mat& grads) const`
- `double l1_lambda() const noexcept`, `double l2_lambda() const noexcept`

## Complete Example

```cpp
#include <iostream>
#include "dropout_regularization.hpp"

int main() {
    using namespace ai::dropout_regularization;

    Dropout drop(0.5, 123);
    Vec x = {1.0, 2.0, 3.0, 4.0};
    Vec y = drop.forward(x);
    Vec dx = drop.backward({1.0, 1.0, 1.0, 1.0});

    SpatialDropout2D sdrop(0.25, 123);
    Tensor3D feat(2, Mat(2, Vec(2, 1.0)));
    Tensor3D sy = sdrop.forward(feat);
    Tensor3D sdx = sdrop.backward(sy);

    WeightRegularizer reg(0.01, 0.1);
    Vec w = {1.0, -2.0, 0.0};
    Vec g = {0.1, 0.1, 0.1};
    double penalty = reg.loss(w);
    reg.add_grad(w, g);

    std::cout << "Dropout y[0]: " << y[0] << " dx[0]: " << dx[0] << "\n";
    std::cout << "Spatial sdx[0][0][0]: " << sdx[0][0][0] << "\n";
    std::cout << "Reg loss: " << penalty << " grad[1]: " << g[1] << "\n";
    return 0;
}
```
