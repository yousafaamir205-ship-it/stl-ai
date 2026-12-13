# multi_armed_bandit

Header-only C++17 Multi-Armed Bandit solver suite implementing **Epsilon-Greedy**, **UCB1**, **Thompson Sampling** (Beta posterior via Gamma sampling), and **Softmax Boltzmann** exploration.

## Features

- Common `BanditBase` interface tracking per-arm pull counts, estimated values, cumulative reward, and empirical regret
- `EpsilonGreedyBandit` with configurable exponential epsilon decay
- `UCB1Bandit` with deterministic initial exploration and confidence bonus
- `ThompsonSamplingBandit` using Beta-Bernoulli / `[0, 1]` conjugate updates via `std::gamma_distribution`
- `SoftmaxBoltzmannBandit` with numerically stable Boltzmann action probabilities and temperature annealing

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "multi_armed_bandit.hpp"
```

All symbols live in `namespace ai::multi_armed_bandit`.

## API Reference

### `class BanditBase`
- `virtual std::size_t select_arm() = 0`
- `virtual void update(std::size_t arm, double reward)`
- `virtual void reset()`
- `virtual std::size_t best_arm() const`
- `double empirical_regret(double optimal_expected_reward) const`
- `std::size_t num_arms() const noexcept`
- `std::size_t total_pulls() const noexcept`
- `double cumulative_reward() const noexcept`
- `const std::vector<std::size_t>& counts() const noexcept`
- `const std::vector<double>& values() const noexcept`

### `class EpsilonGreedyBandit : public BanditBase`
- `EpsilonGreedyBandit(std::size_t num_arms, double epsilon = 0.1, double epsilon_min = 0.0, double epsilon_decay = 1.0, std::uint64_t seed = 42)`
- `double epsilon() const noexcept`

### `class UCB1Bandit : public BanditBase`
- `explicit UCB1Bandit(std::size_t num_arms, double exploration_c = 1.4142135623730951)`
- `double exploration_c() const noexcept`

### `class ThompsonSamplingBandit : public BanditBase`
- `ThompsonSamplingBandit(std::size_t num_arms, double alpha_prior = 1.0, double beta_prior = 1.0, std::uint64_t seed = 42)`
- `void update(std::size_t arm, double reward)` (requires `reward` in `[0, 1]`)
- `const std::vector<double>& alphas() const noexcept`
- `const std::vector<double>& betas() const noexcept`

### `class SoftmaxBoltzmannBandit : public BanditBase`
- `SoftmaxBoltzmannBandit(std::size_t num_arms, double temperature = 1.0, double min_temperature = 0.01, double temp_decay = 1.0, std::uint64_t seed = 42)`
- `std::vector<double> action_probabilities() const`
- `double temperature() const noexcept`

## Example

```cpp
#include <iostream>
#include <random>
#include <vector>
#include "multi_armed_bandit.hpp"

int main() {
    std::vector<double> true_probs = {0.2, 0.5, 0.85};
    std::mt19937_64 env_rng(123);

    ai::multi_armed_bandit::UCB1Bandit ucb(3);
    ai::multi_armed_bandit::ThompsonSamplingBandit ts(3, 1.0, 1.0, 77);
    ai::multi_armed_bandit::EpsilonGreedyBandit eg(3, 0.2, 0.01, 0.99, 55);
    ai::multi_armed_bandit::SoftmaxBoltzmannBandit sm(3, 1.0, 0.05, 0.99, 88);

    auto run_bandit = [&](ai::multi_armed_bandit::BanditBase& bandit) {
        for (int step = 0; step < 500; ++step) {
            std::size_t arm = bandit.select_arm();
            std::bernoulli_distribution reward_dist(true_probs[arm]);
            double reward = reward_dist(env_rng) ? 1.0 : 0.0;
            bandit.update(arm, reward);
        }
    };

    run_bandit(ucb);
    run_bandit(ts);
    run_bandit(eg);
    run_bandit(sm);

    std::cout << "UCB1 best arm: " << ucb.best_arm() << ", regret: " << ucb.empirical_regret(0.85) << "\n";
    std::cout << "Thompson best arm: " << ts.best_arm() << ", regret: " << ts.empirical_regret(0.85) << "\n";
    std::cout << "EpsGreedy best arm: " << eg.best_arm() << ", regret: " << eg.empirical_regret(0.85) << "\n";
    std::cout << "Softmax best arm: " << sm.best_arm() << ", regret: " << sm.empirical_regret(0.85) << "\n";
    return 0;
}
```
