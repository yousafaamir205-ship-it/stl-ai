# normalization_layers

Header-only C++17 implementations of `BatchNorm1D`, `LayerNorm`, and `RMSNorm` with full forward and backward passes.

## Overview

- **`BatchNorm1D`**: Normalizes across the batch dimension per feature during training while updating `running_mean` and `running_var` via exponential moving average. Uses running statistics in evaluation mode. Supports learnable affine parameters `gamma` and `beta` and exact analytical `backward()`.
- **`LayerNorm`**: Normalizes each sample independently across its feature dimension, with optional elementwise affine parameters `gamma` and `beta` and exact `backward()`.
- **`RMSNorm`**: Root Mean Square Layer Normalization (without mean centering), with optional learnable `gamma` and exact `backward()`.

## Requirements

- C++17 compatible compiler
- C++17 STL only (`<cmath>`, `<cstddef>`, `<stdexcept>`, `<vector>`)

## How to Include

```cpp
#include "normalization_layers.hpp"
```

All symbols live in `namespace ai::normalization_layers`.

## API Reference

### Type Aliases
- `using Vec = std::vector<double>;`
- `using Mat = std::vector<Vec>;`

### `BatchNorm1D`
- `explicit BatchNorm1D(std::size_t num_features, double eps = 1e-5, double momentum = 0.1)`
- `void set_training(bool training) noexcept`
- `bool is_training() const noexcept`
- `void zero_grad() noexcept`
- `Mat forward(const Mat& x)` — Input shape `[batch, num_features]`. Caches normalized activations for `backward` when in training mode.
- `Mat backward(const Mat& grad_output)` — Returns input gradient `[batch, num_features]` and accumulates into `grad_gamma()` and `grad_beta()`.
- `std::size_t num_features() const noexcept`, `double eps() const noexcept`, `double momentum() const noexcept`
- `Vec& gamma() noexcept`, `const Vec& gamma() const noexcept`
- `Vec& beta() noexcept`, `const Vec& beta() const noexcept`
- `const Vec& running_mean() const noexcept`, `const Vec& running_var() const noexcept`
- `Vec& grad_gamma() noexcept`, `const Vec& grad_gamma() const noexcept`
- `Vec& grad_beta() noexcept`, `const Vec& grad_beta() const noexcept`

### `LayerNorm`
- `explicit LayerNorm(std::size_t normalized_shape, double eps = 1e-5, bool elementwise_affine = true)`
- `void zero_grad() noexcept`
- `Mat forward(const Mat& x)` / `Vec forward_single(const Vec& x)`
- `Mat backward(const Mat& grad_output)` / `Vec backward_single(const Vec& grad_output)`
- `std::size_t normalized_shape() const noexcept`, `double eps() const noexcept`, `bool elementwise_affine() const noexcept`
- `Vec& gamma() noexcept`, `const Vec& gamma() const noexcept`
- `Vec& beta() noexcept`, `const Vec& beta() const noexcept`
- `Vec& grad_gamma() noexcept`, `const Vec& grad_gamma() const noexcept`
- `Vec& grad_beta() noexcept`, `const Vec& grad_beta() const noexcept`

### `RMSNorm`
- `explicit RMSNorm(std::size_t normalized_shape, double eps = 1e-6, bool elementwise_affine = true)`
- `void zero_grad() noexcept`
- `Mat forward(const Mat& x)` / `Vec forward_single(const Vec& x)`
- `Mat backward(const Mat& grad_output)` / `Vec backward_single(const Vec& grad_output)`
- `std::size_t normalized_shape() const noexcept`, `double eps() const noexcept`, `bool elementwise_affine() const noexcept`
- `Vec& gamma() noexcept`, `const Vec& gamma() const noexcept`
- `Vec& grad_gamma() noexcept`, `const Vec& grad_gamma() const noexcept`

## Complete Example

```cpp
#include <iostream>
#include "normalization_layers.hpp"

int main() {
    using namespace ai::normalization_layers;

    Mat x = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0}
    };
    Mat dout = {
        {0.1, -0.2, 0.3},
        {0.4, 0.5, -0.1},
        {-0.3, 0.2, 0.1}
    };

    BatchNorm1D bn(3);
    Mat bn_out = bn.forward(x);
    Mat bn_dx = bn.backward(dout);
    bn.set_training(false);
    Mat bn_eval = bn.forward(x);

    LayerNorm ln(3);
    Mat ln_out = ln.forward(x);
    Mat ln_dx = ln.backward(dout);

    RMSNorm rms(3);
    Mat rms_out = rms.forward(x);
    Mat rms_dx = rms.backward(dout);

    std::cout << "BN out[0][0]: " << bn_out[0][0]
              << " BN eval[0][0]: " << bn_eval[0][0]
              << " BN dx[0][0]: " << bn_dx[0][0] << "\n";
    std::cout << "LN out[0][0]: " << ln_out[0][0]
              << " LN dx[0][0]: " << ln_dx[0][0] << "\n";
    std::cout << "RMS out[0][0]: " << rms_out[0][0]
              << " RMS dx[0][0]: " << rms_dx[0][0] << "\n";
    return 0;
}
```
