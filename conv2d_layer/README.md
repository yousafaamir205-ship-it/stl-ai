# Conv2D Layer Library (`conv2d_layer`)

A header-only C++17 2D Convolution layer operating on NCHW flattened tensors with configurable kernel size, stride, padding, He initialization, and full backpropagation.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "conv2d_layer/conv2d_layer.hpp"
```

## API Reference

Namespace: `ai::conv2d_layer`

Class `Conv2DLayer`:
- `Conv2DLayer(std::size_t in_channels, std::size_t out_channels, std::size_t kernel_h, std::size_t kernel_w, std::size_t stride = 1, std::size_t padding = 0, bool use_bias = true, std::uint64_t seed = 42)`
- `std::size_t output_height(std::size_t in_h) const`
- `std::size_t output_width(std::size_t in_w) const`
- `std::vector<double> forward(const std::vector<double>& input, std::size_t n, std::size_t in_h, std::size_t in_w)`
- `std::vector<double> backward(const std::vector<double>& grad_output, bool accumulate_grad = false)`
- `void zero_grad()`
- `weights()`, `bias()`, `grad_weights()`, `grad_bias()`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "conv2d_layer/conv2d_layer.hpp"

int main() {
    ai::conv2d_layer::Conv2DLayer conv(1, 2, 3, 3, 1, 1);
    std::vector<double> img(1 * 1 * 4 * 4, 1.0);
    auto out = conv.forward(img, 1, 4, 4);
    std::vector<double> grad_out(out.size(), 1.0);
    auto grad_in = conv.backward(grad_out);

    std::cout << "Output elements: " << out.size() << ", Grad input elements: " << grad_in.size() << "\n";
    return 0;
}
```
