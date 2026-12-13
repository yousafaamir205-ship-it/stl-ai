# dataset_loader

Self-contained C++17 header-only library providing a numeric CSV parser (`TabularDataset`) with missing-value handling and a shuffled `MiniBatchDataLoader` with `drop_last` and range-based iteration.

## Requirements

- C++17 compatible compiler
- Standard C++17 STL only

## How to Include

```cpp
#include "dataset_loader.hpp"
```

All symbols reside in `namespace ai::dataset_loader`.

## API Reference

### `MissingValueStrategy` & `CsvOptions`

- `enum class MissingValueStrategy { DropRow, FillZero, FillMean, FillMedian, FillValue };`
- `struct CsvOptions`:
  - `char delimiter = ','`
  - `bool has_header = true`
  - `MissingValueStrategy missing_strategy = MissingValueStrategy::DropRow`
  - `double fill_value = 0.0`
  - `bool trim_whitespace = true`

### `TabularDataset`

- `TabularDataset()`
- `explicit TabularDataset(std::vector<std::vector<double>> features, std::vector<std::string> column_names = {})`
- `static TabularDataset from_csv_string(const std::string& csv_content, const CsvOptions& options = {})`
- `static TabularDataset from_csv_file(const std::string& filepath, const CsvOptions& options = {})`
- `std::pair<TabularDataset, std::vector<double>> split_target(std::size_t target_col_idx) const`
- `std::pair<TabularDataset, std::vector<double>> split_target(const std::string& target_col_name) const`
- `std::size_t num_rows() const`
- `std::size_t num_cols() const`
- `bool empty() const`
- `const std::vector<std::string>& column_names() const`
- `const std::vector<std::vector<double>>& data() const`
- `const std::vector<double>& row(std::size_t idx) const`
- `std::vector<double> column(std::size_t col_idx) const`

### `Batch<XType, YType>` & `MiniBatchDataLoader<XType, YType>`

- `template <typename XType, typename YType> struct Batch { std::vector<XType> features; std::vector<YType> targets; std::size_t size() const; };`
- `MiniBatchDataLoader(std::vector<XType> features, std::vector<YType> targets, std::size_t batch_size, bool shuffle = true, bool drop_last = false, unsigned int seed = 42)`
- `Iterator begin()` (re-shuffles indices when `shuffle == true`)
- `Iterator end()`
- `std::size_t num_samples() const`
- `std::size_t batch_size() const`
- `std::size_t num_batches() const`
- `bool shuffle() const`
- `bool drop_last() const`
- `MiniBatchDataLoader<std::vector<double>, double> make_tabular_loader(const TabularDataset& dataset, std::size_t target_col_idx, std::size_t batch_size, bool shuffle = true, bool drop_last = false, unsigned int seed = 42)`

## Complete Example

```cpp
#include "dataset_loader.hpp"
#include <iostream>
#include <string>

int main() {
    using namespace ai::dataset_loader;

    const std::string csv =
        "x1,x2,label\n"
        "1.0,2.0,0\n"
        "2.0,NA,1\n"
        "3.0,6.0,1\n"
        "4.0,8.0,0\n"
        "5.0,10.0,1\n";

    CsvOptions opts;
    opts.missing_strategy = MissingValueStrategy::FillMean;

    auto dataset = TabularDataset::from_csv_string(csv, opts);
    std::cout << "Rows: " << dataset.num_rows()
              << " Cols: " << dataset.num_cols() << "\n";

    auto split = dataset.split_target("label");
    MiniBatchDataLoader<std::vector<double>, double> loader(
        split.first.data(), split.second, 2, true, false, 42);

    std::size_t batch_idx = 0;
    for (const auto& batch : loader) {
        std::cout << "Batch " << batch_idx++
                  << " size=" << batch.size()
                  << " first_target=" << batch.targets[0] << "\n";
    }

    return 0;
}
```
