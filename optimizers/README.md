# optimizers

Header-only C++17 implementations of `SGD` (with momentum and Nesterov), `AdaGrad`, `RMSprop`, `Adam`, `AdamW` (decoupled weight decay), and `Lion` optimizers.

## Overview

All optimizers inherit from `Optimizer` and support both:
1. **Bound parameter/gradient workflow**: `bind(params, grads)`, `step()`, and `zero_grad()`.
2. **Direct unbound workflow**: `step(params, grads)` and `Optimizer::zero_grad(grads)`.

Each optimizer maintains per-parameter internal state buffers and supports `reset()` to clear optimizer moments and step counts.

## Requirements

- C++17 compatible compiler
- C++17 STL only (`<algorithm>`, `<cmath>`, `<cstddef>`, `<stdexcept>`, `<unordered_map>`, `<vector>`)

## How to Include

```cpp
#include "optimizers.hpp"
```

All symbols live in `namespace ai::optimizers`.

## API Reference

### Type Aliases
- `using Vec = std::vector<double>;`
- `using Mat = std::vector<Vec>;`

### `Optimizer` (Base Class)
- `explicit Optimizer(double lr)`
- `void bind(Vec& params, Vec& grads)` / `void bind(Mat& params, Mat& grads)`
- `void clear_bindings() noexcept`
- `void zero_grad() noexcept`
- `static void zero_grad(Vec& grads) noexcept` / `static void zero_grad(Mat& grads) noexcept`
- `void step()` — Steps all bound parameters.
- `void step(Vec& params, const Vec& grads)` / `void step(Mat& params, const Mat& grads)`
- `virtual void reset()` — Resets step counts and all internal state buffers.
- `void set_lr(double lr)`, `double lr() const noexcept`, `std::size_t step_count() const noexcept`

### Optimizers
- `SGD(double lr = 0.01, double momentum = 0.0, double dampening = 0.0, double weight_decay = 0.0, bool nesterov = false)`
- `AdaGrad(double lr = 0.01, double lr_decay = 0.0, double weight_decay = 0.0, double eps = 1e-10)`
- `RMSprop(double lr = 0.01, double alpha = 0.99, double eps = 1e-8, double weight_decay = 0.0, double momentum = 0.0, bool centered = false)`
- `Adam(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double weight_decay = 0.0, bool amsgrad = false)`
- `AdamW(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999, double eps = 1e-8, double weight_decay = 1e-2, bool amsgrad = false)`
- `Lion(double lr = 1e-4, double beta1 = 0.9, double beta2 = 0.99, double weight_decay = 0.0)`

## Complete Example

```cpp
#include <iostream>
#include "optimizers.hpp"

int main() {
    using namespace ai::optimizers;

    Vec w = {3.0, -4.0};
    Vec gw = {0.0, 0.0};

    AdamW opt(0.1, 0.9, 0.999, 1e-8, 0.01);
    opt.bind(w, gw);

    for (int i = 0; i < 50; ++i) {
        opt.zero_grad();
        gw[0] = 2.0 * w[0];
        gw[1] = 2.0 * w[1];
        opt.step();
    }

    Vec w2 = {2.0, -2.0};
    Lion lion(0.05);
    for (int i = 0; i < 20; ++i) {
        Vec g2 = {2.0 * w2[0], 2.0 * w2[1]};
        lion.step(w2, g2);
    }

    std::cout << "AdamW w: (" << w[0] << ", " << w[1] << ")\n";
    std::cout << "Lion w2: (" << w2[0] << ", " << w2[1] << ")\n";
    return 0;
}
```
