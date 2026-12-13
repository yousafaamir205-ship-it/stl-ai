# Dense Layer Library (`dense_layer`)

A header-only C++17 fully connected (`Linear` / `Dense`) neural network layer with batched forward pass, analytical backpropagation (`grad_input`, `grad_weights`, `grad_bias`), and configurable initialization.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "dense_layer/dense_layer.hpp"
```

## API Reference

Namespace: `ai::dense_layer`

- `enum class InitMethod { XavierUniform, HeNormal, Zeros };`
- `DenseLayer(std::size_t in_features, std::size_t out_features, bool use_bias = true, InitMethod init = InitMethod::XavierUniform, std::uint64_t seed = 42)`
- `std::vector<double> forward(const std::vector<double>& input, std::size_t batch_size)`
- `std::vector<double> backward(const std::vector<double>& grad_output, bool accumulate_grad = false)`
- `void zero_grad()`
- `void step_sgd(double lr)`
- Accessors: `weights()`, `bias()`, `grad_weights()`, `grad_bias()`, `in_features()`, `out_features()`, `has_bias()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "dense_layer/dense_layer.hpp"

int main() {
    ai::dense_layer::DenseLayer fc(3, 2);
    std::vector<double> x = {1.0, 2.0, 3.0, 0.5, -1.0, 2.0};
    auto y = fc.forward(x, 2);
    auto dx = fc.backward({0.1, -0.2, 0.3, 0.4});
    fc.step_sgd(0.01);

    std::cout << "Output[0]: " << y[0] << ", dx[0]: " << dx[0] << "\n";
    return 0;
}
```
