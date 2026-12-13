# SVM Classifier (`svm_classifier.hpp`)

## Overview
A self-contained, header-only C++17 implementation of a binary Support Vector Machine Classifier (`SVC`) supporting Linear, RBF (Gaussian), and Polynomial kernels. Training is performed via Platt's Simplified Sequential Minimal Optimization (SMO) algorithm.

## Requirements
- C++17 compatible compiler (e.g., GCC 7+, Clang 5+, MSVC 19.14+)
- Standard C++17 STL only (no external dependencies)

## How to Include
```cpp
#include "svm_classifier.hpp"
```

All symbols reside in `namespace ai::svm_classifier`.

## API Reference

### `enum class KernelType`
- `KernelType::Linear`: $K(x, z) = x^\top z$
- `KernelType::RBF`: $K(x, z) = \exp(-\gamma \|x - z\|_2^2)$
- `KernelType::Polynomial`: $K(x, z) = (\gamma x^\top z + \text{coef0})^{\text{degree}}$

### `class SVC`
- `SVC(double C = 1.0, KernelType kernel = KernelType::RBF, double gamma = -1.0, int degree = 3, double coef0 = 0.0, double tol = 1e-3, std::size_t max_passes = 10, std::size_t max_iter = 20000, unsigned int random_state = 42)`
  - `C`: Regularization parameter ($C > 0$).
  - `gamma`: Kernel coefficient for RBF/Polynomial (`<= 0` uses scale heuristic $1 / (d \cdot \text{Var}(X))$).
  - `degree`, `coef0`: Polynomial kernel parameters.
  - `tol`: KKT stopping tolerance.
  - `max_passes`: Consecutive passes without multiplier updates before stopping.
  - `max_iter`: Maximum outer/inner step limit.
- `void fit(const std::vector<std::vector<double>>& X, const std::vector<int>& y)`: Trains the binary SVC (`y` must have exactly 2 distinct classes).
- `std::vector<double> decision_function(const std::vector<std::vector<double>>& X) const`: Returns signed margin values $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$.
- `std::vector<int> predict(const std::vector<std::vector<double>>& X) const`: Returns predicted class labels.
- `double accuracy(const std::vector<std::vector<double>>& X, const std::vector<int>& y) const`: Returns classification accuracy.
- `const std::vector<int>& classes() const`: Sorted binary class labels.
- `const std::vector<std::vector<double>>& support_vectors() const`: Retained support vectors ($\alpha_i > 10^{-10}$).
- `const std::vector<double>& support_dual_coef() const`: Signed dual coefficients $\alpha_i y_i$.
- `double intercept() const`: Bias term $b$.
- `double effective_gamma() const`: Resolved $\gamma$ value used during training and inference.

## Example

```cpp
#include "svm_classifier.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::svm_classifier;

    std::vector<std::vector<double>> X = {
        {0.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}
    };
    std::vector<int> y = {0, 0, 1, 1};

    SVC svm(5.0, KernelType::RBF, 2.0);
    svm.fit(X, y);

    auto preds = svm.predict(X);
    auto margins = svm.decision_function(X);
    std::cout << "XOR Accuracy: " << svm.accuracy(X, y) << "\n";
    std::cout << "Support vectors: " << svm.support_vectors().size() << "\n";
    std::cout << "Sample 0 pred: " << preds[0] << ", margin: " << margins[0] << "\n";

    return 0;
}
```
