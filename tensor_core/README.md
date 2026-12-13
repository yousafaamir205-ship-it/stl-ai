# tensor_core

A self-contained C++17 header-only N-dimensional tensor library supporting arbitrary-rank shapes, row-major strides, broadcasting, axis permutations, batched matrix multiplication, and axis/global reductions.

## Requirements

- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL headers only

## How to Include

Copy `tensor_core.hpp` into your include path and include it directly:

```cpp
#include "tensor_core.hpp"
```

All symbols reside in `namespace ai::tensor_core`.

## API Reference

### `template <typename T = double> class Tensor`

#### Constructors
- `Tensor()`: Constructs a scalar tensor with shape `{}` and value `T{}`.
- `explicit Tensor(const std::vector<std::size_t>& shape, T fill_value = T{})`: Constructs a tensor with the given shape filled with `fill_value`. Throws `std::invalid_argument` if any dimension is `0`.
- `Tensor(const std::vector<std::size_t>& shape, const std::vector<T>& data)`: Constructs a tensor from shape and flat row-major data copy. Throws `std::invalid_argument` on size mismatch or zero dimension.
- `Tensor(const std::vector<std::size_t>& shape, std::vector<T>&& data)`: Constructs a tensor by moving flat row-major data.

#### Metadata & Element Access
- `const std::vector<std::size_t>& shape() const noexcept`: Returns dimension sizes.
- `const std::vector<std::size_t>& strides() const noexcept`: Returns row-major strides.
- `std::size_t ndim() const noexcept`: Returns number of dimensions.
- `std::size_t size() const noexcept`: Returns total number of elements.
- `std::vector<T>& data() noexcept` / `const std::vector<T>& data() const noexcept`: Direct flat storage access.
- `T& operator[](std::size_t flat_idx)` / `const T& operator[](std::size_t flat_idx) const`: Unchecked flat element access.
- `T& flat_at(std::size_t flat_idx)` / `const T& flat_at(std::size_t flat_idx) const`: Bounds-checked flat element access (`std::out_of_range`).
- `std::size_t flat_index(const std::vector<std::size_t>& indices) const`: Converts multi-dimensional coordinates to flat index with bounds checking.
- `T& at(const std::vector<std::size_t>& indices)` / `const T& at(const std::vector<std::size_t>& indices) const`: Bounds-checked multi-dimensional element access.

#### Shape Manipulation
- `Tensor<T> reshape(const std::vector<std::size_t>& new_shape) const`: Returns a reshaped tensor with the same total element count.
- `Tensor<T> transpose() const`: Returns 2D matrix transpose (requires `ndim() == 2`).
- `Tensor<T> transpose(const std::vector<std::size_t>& axes) const`: Permutes tensor dimensions according to `axes`.

#### Elementwise Arithmetic (with NumPy-style Broadcasting)
- `Tensor<T> add(const Tensor<T>& other) const`, `operator+`
- `Tensor<T> sub(const Tensor<T>& other) const`, `operator-`
- `Tensor<T> mul(const Tensor<T>& other) const`, `operator*`
- `Tensor<T> div(const Tensor<T>& other) const`, `operator/` (throws `std::runtime_error` on division by zero)
- Scalar overloads: `add(T)`, `sub(T)`, `mul(T)`, `div(T)` and operators `+`, `-`, `*`, `/`.
- `static std::vector<std::size_t> broadcast_shape(const std::vector<std::size_t>& a, const std::vector<std::size_t>& b)`: Computes broadcasted shape or throws `std::invalid_argument`.

#### Matrix Multiplication
- `Tensor<T> matmul(const Tensor<T>& other) const`: Supports 2D `(M, K) x (K, N)` and batched N-D `(*batch, M, K) x (*batch, K, N)` matrix multiplication with batch-dimension broadcasting.

#### Reductions
- `T sum() const`: Sum of all elements.
- `T mean() const`: Mean of all elements.
- `T max() const`: Maximum element.
- `T min() const`: Minimum element.
- `Tensor<T> sum(std::size_t axis, bool keep_dims = false) const`: Sum along `axis`.
- `Tensor<T> mean(std::size_t axis, bool keep_dims = false) const`: Mean along `axis`.
- `Tensor<T> max(std::size_t axis, bool keep_dims = false) const`: Max along `axis`.
- `Tensor<T> min(std::size_t axis, bool keep_dims = false) const`: Min along `axis`.

## Compilable Example

```cpp
#include <iostream>
#include "tensor_core.hpp"

int main() {
    using ai::tensor_core::Tensor;

    Tensor<double> a({2, 3}, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    Tensor<double> bias({1, 3}, {0.5, 1.0, 1.5});
    Tensor<double> shifted = a + bias;

    Tensor<double> b({3, 2}, {1.0, 0.0, 0.0, 1.0, 1.0, 1.0});
    Tensor<double> prod = shifted.matmul(b);
    Tensor<double> col_mean = prod.mean(0);

    std::cout << "prod(1, 1) = " << prod.at({1, 1}) << "\n";
    std::cout << "col_mean(0) = " << col_mean.at({0}) << "\n";

    Tensor<double> batch_a({2, 2, 2}, {1, 2, 3, 4, 5, 6, 7, 8});
    Tensor<double> batch_b({1, 2, 2}, {1, 0, 0, 2});
    Tensor<double> batch_c = batch_a.matmul(batch_b);
    std::cout << "batch_c(1, 1, 1) = " << batch_c.at({1, 1, 1}) << "\n";

    return 0;
}
```
