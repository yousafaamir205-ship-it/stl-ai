# Loss Functions Library (`loss_functions`)

A header-only C++17 library providing standard regression, classification, and distribution loss functions along with exact analytical input gradients for backpropagation.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

Include the header directly in your project:

```cpp
#include "loss_functions/loss_functions.hpp"
```

## API Reference

Namespace: `ai::loss_functions`

- `struct LossResult { double loss; std::vector<double> grad; };`
- `enum class Reduction { Mean, Sum };`
- `MSELoss(Reduction = Reduction::Mean)` -> `compute(pred, target)`
- `MAELoss(Reduction = Reduction::Mean)` -> `compute(pred, target)`
- `HuberLoss(double delta = 1.0, Reduction = Reduction::Mean)` -> `compute(pred, target)`
- `BinaryCrossEntropy(double eps = 1e-12, Reduction = Reduction::Mean)` -> `compute(probs, target)`, `compute_with_logits(logits, target)`
- `CategoricalCrossEntropy(double eps = 1e-12, Reduction = Reduction::Mean)` -> `compute_with_logits(logits, batch_size, num_classes, targets)`, `compute_with_probs(probs, target_one_hot)`
- `KLDivergence(double eps = 1e-12, Reduction = Reduction::Sum)` -> `compute(pred_probs, target_probs)`
- `HingeLoss(double margin = 1.0, Reduction = Reduction::Mean)` -> `compute(scores, labels_pm1)`
- `FocalLoss(double alpha = 0.25, double gamma = 2.0, double eps = 1e-12, Reduction = Reduction::Mean)` -> `compute_with_logits(logits, target)`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "loss_functions/loss_functions.hpp"

int main() {
    using namespace ai::loss_functions;

    MSELoss mse;
    auto r1 = mse.compute({2.5, 0.0, 2.0}, {3.0, -0.5, 2.0});
    std::cout << "MSE: " << r1.loss << "\n";

    CategoricalCrossEntropy cce;
    std::vector<double> logits = {2.0, 1.0, 0.1, 0.2, 3.0, 0.1};
    std::vector<std::size_t> targets = {0, 1};
    auto r2 = cce.compute_with_logits(logits, 2, 3, targets);
    std::cout << "CCE: " << r2.loss << ", grad[0]=" << r2.grad[0] << "\n";

    return 0;
}
```

Compile:

```bash
g++ -std=c++17 -O2 example.cpp -o example
```
