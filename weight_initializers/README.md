# weight_initializers

Header-only C++17 implementations of neural network weight initializers: `Constant`, `Uniform`, `Normal`, `XavierUniform`, `XavierNormal`, `HeUniform`, `HeNormal`, `LeCunNormal`, and `OrthogonalInitializer`.

## Overview

Provides deterministic (seeded `std::mt19937_64`) initializers for vectors (`Vec`) and matrices (`Mat`), supporting explicit `(fan_in, fan_out)` or automatic fan deduction via `row_is_fan_out` (defaulting to `[out_features, in_features]`), `FanMode` (`FanIn`, `FanOut`, `FanAvg`), and re-orthogonalized Modified Gram-Schmidt QR in `OrthogonalInitializer`.

## Requirements

- C++17 compatible compiler
- C++17 STL only (`<cmath>`, `<cstddef>`, `<cstdint>`, `<random>`, `<stdexcept>`, `<utility>`, `<vector>`)

## How to Include

```cpp
#include "weight_initializers.hpp"
```

All symbols live in `namespace ai::weight_initializers`.

## API Reference

### Type Aliases & Helpers
- `using Vec = std::vector<double>;`
- `using Mat = std::vector<Vec>;`
- `enum class FanMode { FanIn, FanOut, FanAvg };`
- `std::pair<std::size_t, std::size_t> compute_fans(const Mat& m, bool row_is_fan_out = true)`
- `double select_fan(std::size_t fan_in, std::size_t fan_out, FanMode mode)`

### Initializer Classes
- `Constant(double value = 0.0)` — `init(Vec&)`, `init(Mat&)`, `vector(size)`, `matrix(rows, cols)`
- `Uniform(double low = -0.05, double high = 0.05, std::uint64_t seed = 42)` — `init(Vec&)`, `init(Mat&)`, `vector(size)`, `matrix(rows, cols)`, `set_seed(seed)`
- `Normal(double mean = 0.0, double stddev = 0.01, std::uint64_t seed = 42)` — `init(Vec&)`, `init(Mat&)`, `vector(size)`, `matrix(rows, cols)`, `set_seed(seed)`
- `XavierUniform(double gain = 1.0, std::uint64_t seed = 42)` — `init(Mat&, fan_in, fan_out)`, `init(Mat&, row_is_fan_out = true)`, `matrix(rows, cols, row_is_fan_out = true)`, `set_seed(seed)`
- `XavierNormal(double gain = 1.0, std::uint64_t seed = 42)` — `init(Mat&, fan_in, fan_out)`, `init(Mat&, row_is_fan_out = true)`, `matrix(rows, cols, row_is_fan_out = true)`, `set_seed(seed)`
- `HeUniform(double negative_slope = 0.0, FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)` — `init(Mat&, fan_in, fan_out)`, `init(Mat&, row_is_fan_out = true)`, `matrix(rows, cols, row_is_fan_out = true)`, `set_seed(seed)`
- `HeNormal(double negative_slope = 0.0, FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)` — `init(Mat&, fan_in, fan_out)`, `init(Mat&, row_is_fan_out = true)`, `matrix(rows, cols, row_is_fan_out = true)`, `set_seed(seed)`
- `LeCunNormal(FanMode mode = FanMode::FanIn, std::uint64_t seed = 42)` — `init(Mat&, fan_in, fan_out)`, `init(Mat&, row_is_fan_out = true)`, `matrix(rows, cols, row_is_fan_out = true)`, `set_seed(seed)`
- `OrthogonalInitializer(double gain = 1.0, std::uint64_t seed = 42)` — `init(Mat&)`, `matrix(rows, cols)`, `set_seed(seed)`

## Complete Example

```cpp
#include <iostream>
#include "weight_initializers.hpp"

int main() {
    using namespace ai::weight_initializers;

    HeNormal he(0.0, FanMode::FanIn, 7);
    Mat w1 = he.matrix(4, 8);

    XavierUniform xav(1.0, 7);
    Mat w2 = xav.matrix(4, 8);

    OrthogonalInitializer ortho(1.0, 7);
    Mat q = ortho.matrix(4, 4);

    double dot01 = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        dot01 += q[i][0] * q[i][1];
    }

    std::cout << "He w1[0][0]: " << w1[0][0]
              << " Xavier w2[0][0]: " << w2[0][0]
              << " Ortho col dot: " << dot01 << "\n";
    return 0;
}
```
