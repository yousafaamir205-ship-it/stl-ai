# lr_schedulers

Header-only C++17 implementations of learning rate schedulers: `StepLR`, `MultiStepLR`, `ExponentialLR`, `CosineAnnealingLR`, `LinearWarmupCosineLR`, and `ReduceLROnPlateau`.

## Overview

Provides deterministic epoch/step-based schedulers inheriting from `LRScheduler`, plus metric-driven `ReduceLROnPlateau` supporting `Min` and `Max` modes, relative/absolute improvement thresholds, patience, cooldown, and minimum learning rate floor.

## Requirements

- C++17 compatible compiler
- C++17 STL only (`<algorithm>`, `<cmath>`, `<cstddef>`, `<limits>`, `<stdexcept>`, `<vector>`)

## How to Include

```cpp
#include "lr_schedulers.hpp"
```

All symbols live in `namespace ai::lr_schedulers`.

## API Reference

### `LRScheduler` (Base Class)
- `explicit LRScheduler(double base_lr)`
- `double step()` — Advances epoch/step counter by 1 and returns updated learning rate.
- `virtual void reset()` — Resets counter to 0 and learning rate to initial value.
- `double get_lr() const noexcept`, `double base_lr() const noexcept`, `std::size_t last_epoch() const noexcept`

### Epoch / Step Schedulers
- `StepLR(double base_lr, std::size_t step_size, double gamma = 0.1)`
- `MultiStepLR(double base_lr, std::vector<std::size_t> milestones, double gamma = 0.1)`
- `ExponentialLR(double base_lr, double gamma)`
- `CosineAnnealingLR(double base_lr, std::size_t t_max, double eta_min = 0.0)`
- `LinearWarmupCosineLR(double base_lr, std::size_t warmup_steps, std::size_t total_steps, double start_lr = 0.0, double min_lr = 0.0)`

### `ReduceLROnPlateau`
- `enum class Mode { Min, Max };`
- `explicit ReduceLROnPlateau(double base_lr, Mode mode = Mode::Min, double factor = 0.1, std::size_t patience = 10, double threshold = 1e-4, bool relative_threshold = true, std::size_t cooldown = 0, double min_lr = 0.0)`
- `double step(double metric)`
- `void reset() noexcept`
- `double get_lr() const noexcept`, `double best() const noexcept`, `std::size_t num_bad_epochs() const noexcept`, `std::size_t cooldown_counter() const noexcept`

## Complete Example

```cpp
#include <iostream>
#include "lr_schedulers.hpp"

int main() {
    using namespace ai::lr_schedulers;

    LinearWarmupCosineLR warmup_cos(0.01, 2, 10, 0.001, 1e-5);
    std::cout << "Step 0: " << warmup_cos.get_lr() << "\n";
    for (int i = 0; i < 10; ++i) {
        std::cout << "Step " << (i + 1) << ": " << warmup_cos.step() << "\n";
    }

    ReduceLROnPlateau plateau(0.1, ReduceLROnPlateau::Mode::Min, 0.5, 2, 1e-4);
    double losses[] = {1.0, 0.8, 0.8, 0.8, 0.8};
    for (double loss : losses) {
        std::cout << "Loss " << loss << " -> LR " << plateau.step(loss) << "\n";
    }
    return 0;
}
```
