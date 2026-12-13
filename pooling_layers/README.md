# Pooling Layers Library (`pooling_layers`)

A header-only C++17 library implementing `MaxPool2D`, `AvgPool2D`, and `GlobalAvgPool2D` for NCHW tensors with exact forward and backward passes.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "pooling_layers/pooling_layers.hpp"
```

## API Reference

Namespace: `ai::pooling_layers`

- `MaxPool2D(std::size_t kernel_h, std::size_t kernel_w, std::size_t stride = 0)`: `forward(input, n, c, h, w)`, `backward(grad_output)`
- `AvgPool2D(std::size_t kernel_h, std::size_t kernel_w, std::size_t stride = 0)`: `forward(input, n, c, h, w)`, `backward(grad_output)`
- `GlobalAvgPool2D()`: `forward(input, n, c, h, w)`, `backward(grad_output)`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "pooling_layers/pooling_layers.hpp"

int main() {
    ai::pooling_layers::MaxPool2D pool(2, 2);
    std::vector<double> x = {1.0, 3.0, 2.0, 4.0,
                             5.0, 6.0, 7.0, 8.0,
                             9.0, 2.0, 1.0, 0.0,
                             4.0, 3.0, 5.0, 6.0};
    auto y = pool.forward(x, 1, 1, 4, 4);
    auto dx = pool.backward({1.0, 1.0, 1.0, 1.0});
    std::cout << "Pooled[0]=" << y[0] << ", dx[5]=" << dx[5] << "\n";
    return 0;
}
```
