# autograd_engine

A self-contained C++17 header-only reverse-mode automatic differentiation engine using a `std::shared_ptr`-backed computation graph, complete with `Neuron`, `Layer`, and `MLP` building blocks.

## Requirements

- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL headers only

## How to Include

```cpp
#include "autograd_engine.hpp"
```

All symbols reside in `namespace ai::autograd_engine`.

## API Reference

### `struct Node`
- `double data`: Forward value.
- `double grad`: Accumulated gradient.
- `bool requires_grad`: Whether gradients accumulate into this node.
- `std::vector<std::shared_ptr<Node>> parents`: Input operand nodes.
- `std::function<void()> backward_fn`: Local VJP closure.

### `class Value`
- `Value()`, `explicit Value(double data, bool requires_grad = true)`, `explicit Value(std::shared_ptr<Node> node)`
- `double data() const noexcept`, `double grad() const noexcept`, `bool requires_grad() const noexcept`
- `void set_data(double v) noexcept`, `void set_grad(double g) noexcept`, `void add_grad(double g) noexcept`, `void set_requires_grad(bool req) noexcept`
- `const std::shared_ptr<Node>& node() const noexcept`
- Arithmetic operators: unary `+`, `-`; binary `+`, `-`, `*`, `/` (with `Value` and `double` overloads).
- Differentiable math methods:
  - `Value pow(double exponent) const`
  - `Value exp() const`
  - `Value log() const`
  - `Value tanh() const`
  - `Value relu() const`
  - `Value sigmoid() const`
- Graph utilities:
  - `std::vector<std::shared_ptr<Node>> topological_order() const`
  - `void backward()`
  - `void zero_grad()`

### Free Functions
- `pow(const Value&, double)`, `exp(const Value&)`, `log(const Value&)`, `tanh(const Value&)`, `relu(const Value&)`, `sigmoid(const Value&)`
- `void zero_grad(const std::vector<Value>& params)`

### Neural Network Helpers
- `class Neuron`:
  - `Neuron(std::size_t nin, bool nonlin = true, std::uint64_t seed = 42)`
  - `Value operator()(const std::vector<Value>& x) const`
  - `std::vector<Value> parameters() const`
- `class Layer`:
  - `Layer(std::size_t nin, std::size_t nout, bool nonlin = true, std::uint64_t seed = 42)`
  - `std::vector<Value> operator()(const std::vector<Value>& x) const`
  - `std::vector<Value> parameters() const`
- `class MLP`:
  - `MLP(std::size_t nin, const std::vector<std::size_t>& nouts, std::uint64_t seed = 42)`
  - `std::vector<Value> operator()(const std::vector<Value>& x) const`
  - `std::vector<Value> parameters() const`
  - `void zero_grad() const`

## Compilable Example

```cpp
#include <iostream>
#include <vector>
#include "autograd_engine.hpp"

int main() {
    using namespace ai::autograd_engine;

    MLP mlp(2, {4, 1}, 123);
    std::vector<Value> x = {Value(1.0, false), Value(-2.0, false)};
    double target = 0.5;
    double lr = 0.05;

    for (int step = 0; step < 50; ++step) {
        std::vector<Value> pred = mlp(x);
        Value diff = pred[0] - target;
        Value loss = diff * diff;

        mlp.zero_grad();
        loss.backward();

        for (Value& p : mlp.parameters()) {
            p.set_data(p.data() - lr * p.grad());
        }
        if (step == 0 || step == 49) {
            std::cout << "step " << step << " loss = " << loss.data() << "\n";
        }
    }

    Value a(2.0);
    Value b(-3.0);
    Value c = (a * b).sigmoid() + a.pow(2.0).log();
    c.backward();
    std::cout << "dc/da = " << a.grad() << ", dc/db = " << b.grad() << "\n";

    return 0;
}
```
