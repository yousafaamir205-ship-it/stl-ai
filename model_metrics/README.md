# model_metrics

Self-contained C++17 header-only library implementing standard classification and regression evaluation metrics.

## Requirements

- C++17 compatible compiler
- Standard C++17 STL only

## How to Include

```cpp
#include "model_metrics.hpp"
```

All symbols reside in `namespace ai::model_metrics`.

## API Reference

### Types

- `enum class Average { Binary, Macro };`
- `struct ConfusionMatrixResult { std::vector<int> labels; std::vector<std::vector<std::size_t>> matrix; };`

### Classification Metrics

- `double accuracy(const std::vector<int>& y_true, const std::vector<int>& y_pred)`
- `ConfusionMatrixResult confusion_matrix(const std::vector<int>& y_true, const std::vector<int>& y_pred, const std::vector<int>& labels = {})`
- `double precision(const std::vector<int>& y_true, const std::vector<int>& y_pred, Average avg = Average::Binary, int pos_label = 1, double zero_division = 0.0)`
- `double recall(const std::vector<int>& y_true, const std::vector<int>& y_pred, Average avg = Average::Binary, int pos_label = 1, double zero_division = 0.0)`
- `double f1_score(const std::vector<int>& y_true, const std::vector<int>& y_pred, Average avg = Average::Binary, int pos_label = 1, double zero_division = 0.0)`
- `double roc_auc(const std::vector<int>& y_true, const std::vector<double>& y_score, int pos_label = 1)` — Exact trapezoidal ROC-AUC with tied-score grouping.
- `double log_loss(const std::vector<int>& y_true, const std::vector<double>& y_prob, double eps = 1e-15)` — Binary log loss with `[eps, 1 - eps]` clipping.
- `double log_loss(const std::vector<int>& y_true, const std::vector<std::vector<double>>& y_prob, double eps = 1e-15)` — Multiclass log loss with probability normalization and clipping.

### Regression Metrics

- `double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred)`
- `double rmse(const std::vector<double>& y_true, const std::vector<double>& y_pred)`
- `double mae(const std::vector<double>& y_true, const std::vector<double>& y_pred)`
- `double r2_score(const std::vector<double>& y_true, const std::vector<double>& y_pred)`

## Complete Example

```cpp
#include "model_metrics.hpp"
#include <iostream>
#include <vector>

int main() {
    using namespace ai::model_metrics;

    std::vector<int> y_true = {0, 1, 1, 0, 1, 0};
    std::vector<int> y_pred = {0, 1, 0, 0, 1, 1};
    std::vector<double> y_prob = {0.1, 0.9, 0.4, 0.2, 0.85, 0.6};

    std::cout << "Accuracy: " << accuracy(y_true, y_pred) << "\n";
    std::cout << "Precision (Binary): " << precision(y_true, y_pred, Average::Binary) << "\n";
    std::cout << "Recall (Macro): " << recall(y_true, y_pred, Average::Macro) << "\n";
    std::cout << "F1 (Macro): " << f1_score(y_true, y_pred, Average::Macro) << "\n";
    std::cout << "ROC AUC: " << roc_auc(y_true, y_prob) << "\n";
    std::cout << "Log Loss: " << log_loss(y_true, y_prob) << "\n";

    auto cm = confusion_matrix(y_true, y_pred);
    std::cout << "Confusion matrix[1][1]: " << cm.matrix[1][1] << "\n";

    std::vector<double> reg_true = {3.0, -0.5, 2.0, 7.0};
    std::vector<double> reg_pred = {2.5, 0.0, 2.0, 8.0};
    std::cout << "MSE: " << mse(reg_true, reg_pred)
              << " RMSE: " << rmse(reg_true, reg_pred)
              << " MAE: " << mae(reg_true, reg_pred)
              << " R2: " << r2_score(reg_true, reg_pred) << "\n";

    return 0;
}
```
