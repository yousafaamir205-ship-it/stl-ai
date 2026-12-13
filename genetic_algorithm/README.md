# genetic_algorithm

Header-only C++17 evolutionary optimization and neuroevolution library supporting both real-valued (`RealValuedGA`) and binary (`BinaryGA`) chromosomes with composable selection, crossover, mutation, and elitism operators.

## Features

- Selection operators: `TournamentSelection`, `RouletteWheelSelection`
- Crossover operators: `SinglePointCrossover`, `UniformCrossover`, `BLXAlphaCrossover`
- Mutation operators: `GaussianMutation` (with gene clamping), `BitFlipMutation`
- Configurable elitism, population size, rates, and fitness history tracking

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "genetic_algorithm.hpp"
```

All symbols live in `namespace ai::genetic_algorithm`.

## API Reference

### Enums & Structs
- `enum class SelectionMethod { Tournament, RouletteWheel }`
- `enum class CrossoverMethod { SinglePoint, Uniform, BLXAlpha }`
- `enum class MutationMethod { Gaussian, BitFlip }`
- `struct GAConfig`
- `template <typename Genome> struct EvolutionResult { Genome best_genome; double best_fitness; std::vector<double> fitness_history; std::size_t generations_run; }`

### Standalone Operators
- `struct TournamentSelection` (`std::size_t operator()(const std::vector<double>& fitnesses, std::mt19937_64& rng) const`)
- `struct RouletteWheelSelection` (`std::size_t operator()(const std::vector<double>& fitnesses, std::mt19937_64& rng) const`)
- `struct SinglePointCrossover` (`std::pair<std::vector<T>, std::vector<T>> operator()(const std::vector<T>& p1, const std::vector<T>& p2, std::mt19937_64& rng) const`)
- `struct UniformCrossover` (`std::pair<std::vector<T>, std::vector<T>> operator()(const std::vector<T>& p1, const std::vector<T>& p2, std::mt19937_64& rng) const`)
- `struct BLXAlphaCrossover` (`std::pair<std::vector<double>, std::vector<double>> operator()(const std::vector<double>& p1, const std::vector<double>& p2, std::mt19937_64& rng) const`)
- `struct GaussianMutation` (`void operator()(std::vector<double>& genome, std::mt19937_64& rng) const`)
- `struct BitFlipMutation` (`void operator()(std::vector<std::uint8_t>& genome, std::mt19937_64& rng) const`)

### `class RealValuedGA`
- `explicit RealValuedGA(const GAConfig& config)`
- `template <typename FitnessFn> EvolutionResult<std::vector<double>> evolve(FitnessFn fitness_fn)`
- `const std::vector<Genome>& population() const noexcept`
- `const GAConfig& config() const noexcept`

### `class BinaryGA`
- `explicit BinaryGA(const GAConfig& config)`
- `template <typename FitnessFn> EvolutionResult<std::vector<std::uint8_t>> evolve(FitnessFn fitness_fn)`
- `const std::vector<Genome>& population() const noexcept`
- `const GAConfig& config() const noexcept`

## Example

```cpp
#include <cmath>
#include <iostream>
#include <numeric>
#include "genetic_algorithm.hpp"

int main() {
    ai::genetic_algorithm::GAConfig real_cfg;
    real_cfg.population_size = 40;
    real_cfg.chromosome_length = 4;
    real_cfg.generations = 60;
    real_cfg.min_gene = -5.0;
    real_cfg.max_gene = 5.0;
    real_cfg.mutation_std = 0.25;

    ai::genetic_algorithm::RealValuedGA real_ga(real_cfg);
    auto real_res = real_ga.evolve([](const std::vector<double>& g) {
        double sq = 0.0;
        for (double x : g) {
            sq += (x - 1.5) * (x - 1.5);
        }
        return -sq;
    });
    std::cout << "RealGA best fitness: " << real_res.best_fitness
              << ", gene[0]=" << real_res.best_genome[0] << "\n";

    ai::genetic_algorithm::GAConfig bin_cfg;
    bin_cfg.population_size = 30;
    bin_cfg.chromosome_length = 16;
    bin_cfg.generations = 40;
    bin_cfg.crossover = ai::genetic_algorithm::CrossoverMethod::SinglePoint;
    bin_cfg.mutation = ai::genetic_algorithm::MutationMethod::BitFlip;
    bin_cfg.mutation_rate = 0.05;

    ai::genetic_algorithm::BinaryGA bin_ga(bin_cfg);
    auto bin_res = bin_ga.evolve([](const std::vector<std::uint8_t>& bits) {
        return static_cast<double>(std::accumulate(bits.begin(), bits.end(), 0));
    });
    std::cout << "BinaryGA OneMax best fitness: " << bin_res.best_fitness << "/16\n";
    return 0;
}
```
