# activation_functions

A self-contained C++17 header-only library of stateless/callable neural network activation functions and their exact analytical derivatives (forward and backward passes).

## Requirements

- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL headers only

## How to Include

```cpp
#include "activation_functions.hpp"
```

All symbols reside in `namespace ai::activation_functions`.

## API Reference

### Elementwise Activations
Each elementwise activation provides `operator()(x)`, `forward(...)`, and `backward(...)` overloads for `double`, `std::vector<double>`, and `std::vector<std::vector<double>>`:

- `struct Sigmoid`
- `struct Tanh`
- `struct ReLU`
- `struct LeakyReLU` (`explicit LeakyReLU(double negative_slope = 0.01)`)
- `struct ELU` (`explicit ELU(double alpha_val = 1.0)`)
- `struct GELU` (tanh approximation with exact derivative)
- `struct SiLU` / `using Swish = SiLU`
- `struct Mish` (numerically stable softplus-tanh with exact analytical derivative)
- `struct Softplus` (`explicit Softplus(double beta_val = 1.0, double threshold_val = 20.0)`)

### `struct Softmax`
- `std::vector<double> forward(const std::vector<double>& x) const`: Numerically stable 1D softmax via max-shift.
- `std::vector<double> backward(const std::vector<double>& softmax_output, const std::vector<double>& grad_output) const`: Exact Jacobian-vector product $s_i(g_i - \sum_j s_j g_j)$.
- `std::vector<double> backward_from_logits(const std::vector<double>& logits, const std::vector<double>& grad_output) const`
- `std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const`: Row-wise 2D softmax.
- `std::vector<std::vector<double>> backward(const std::vector<std::vector<double>>& softmax_output, const std::vector<std::vector<double>>& grad_output) const`: Row-wise 2D Jacobian-vector product.
- `operator()(x)` forwards to `forward(x)`.

## Compilable Example

```cpp
#include <iostream>
#include <vector>
#include "activation_functions.hpp"

int main() {
    using namespace ai::activation_functions;

    std::vector<double> x = {-2.0, 0.0, 2.0};
    std::vector<double> g = {1.0, 1.0, 1.0};

    GELU gelu;
    std::vector<double> y = gelu(x);
    std::vector<double> dx = gelu.backward(x, g);
    std::cout << "GELU(2.0) = " << y[2] << ", d/dx = " << dx[2] << "\n";

    Mish mish;
    std::vector<double> my = mish(x);
    std::cout << "Mish(2.0) = " << my[2] << "\n";

    Softmax sm;
    std::vector<double> probs = sm(std::vector<double>{1.0, 2.0, 3.0});
    std::vector<double> d_logits = sm.backward(probs, {0.0, 1.0, 0.0});
    std::cout << "Softmax[2] = " << probs[2] << ", d_logit[2] = " << d_logits[2] << "\n";

    return 0;
}
```
