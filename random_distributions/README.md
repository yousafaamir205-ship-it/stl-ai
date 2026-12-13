# Random Distributions Library (`random_distributions`)

A header-only C++17 seeded random number generator and probability sampling library tailored for AI/ML weight initialization, stochastic sampling, and dataset shuffling.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "random_distributions/random_distributions.hpp"
```

## API Reference

Namespace: `ai::random_distributions`

Class `RandomEngine`:
- `explicit RandomEngine(std::uint64_t seed = 42)`
- `void seed(std::uint64_t new_seed)`
- `double uniform(double low = 0.0, double high = 1.0)`
- `std::vector<double> uniform_vector(std::size_t count, double low = 0.0, double high = 1.0)`
- `double normal(double mean = 0.0, double stddev = 1.0)`
- `double box_muller_normal(double mean = 0.0, double stddev = 1.0)`
- `std::vector<double> normal_vector(std::size_t count, double mean = 0.0, double stddev = 1.0)`
- `bool bernoulli(double p = 0.5)`
- `std::size_t categorical(const std::vector<double>& weights)`
- `std::vector<std::size_t> multinomial(const std::vector<double>& weights, std::size_t trials)`
- `std::vector<double> dirichlet(const std::vector<double>& alpha)`
- `std::vector<double> xavier_uniform(std::size_t count, std::size_t fan_in, std::size_t fan_out)`
- `std::vector<double> xavier_normal(std::size_t count, std::size_t fan_in, std::size_t fan_out)`
- `std::vector<double> he_uniform(std::size_t count, std::size_t fan_in)`
- `std::vector<double> he_normal(std::size_t count, std::size_t fan_in)`
- `std::vector<std::size_t> permutation(std::size_t n)`
- `template <typename T> void shuffle(std::vector<T>& items)`

## Usage Example

```cpp
#include <iostream>
#include "random_distributions/random_distributions.hpp"

int main() {
    ai::random_distributions::RandomEngine rng(1234);

    auto w = rng.he_normal(8, 4);
    auto d = rng.dirichlet({1.0, 2.0, 1.0});
    auto perm = rng.permutation(5);

    std::cout << "Sample weight: " << w[0] << "\n";
    std::cout << "Dirichlet: " << d[0] << ", " << d[1] << ", " << d[2] << "\n";
    std::cout << "First shuffled index: " << perm[0] << "\n";
    return 0;
}
```
