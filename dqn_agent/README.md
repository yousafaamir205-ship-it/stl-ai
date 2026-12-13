# dqn_agent

Header-only C++17 Deep Q-Network (`DQNAgent`) implementation with a configurable multi-layer perceptron (`MLP`) policy network, synchronized target network, hard and soft target updates, epsilon-greedy exploration, and batched TD-error MSE backpropagation.

## Features

- Configurable MLP architecture (`state_dim`, arbitrary `hidden_dims`, `action_dim`)
- Activation support: `ReLU`, `Tanh`, `Sigmoid`, `Linear` with He/Xavier initialization
- Policy and target networks with `hard_update_target()` and Polyak `soft_update_target(tau)`
- Gradient norm clipping and SGD step over transition batches
- Epsilon-greedy action selection with exponential decay

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "dqn_agent.hpp"
```

All symbols live in `namespace ai::dqn_agent`.

## API Reference

### `enum class Activation`
- `ReLU`, `Tanh`, `Sigmoid`, `Linear`

### `struct Transition`
- `std::vector<double> state`
- `std::size_t action`
- `double reward`
- `std::vector<double> next_state`
- `bool done`

### `struct DQNConfig`
- `std::size_t state_dim` (default `4`)
- `std::size_t action_dim` (default `2`)
- `std::vector<std::size_t> hidden_dims` (default `{64, 64}`)
- `Activation hidden_activation` (default `Activation::ReLU`)
- `double learning_rate` (default `0.001`)
- `double discount_factor` (default `0.99`)
- `double epsilon` (default `1.0`)
- `double epsilon_min` (default `0.01`)
- `double epsilon_decay` (default `0.995`)
- `double tau` (default `0.005`)
- `double grad_clip` (default `10.0`)
- `std::uint64_t seed` (default `42`)

### `class MLP`
- `MLP(const std::vector<std::size_t>& layer_sizes, Activation hidden_activation = Activation::ReLU, Activation output_activation = Activation::Linear, std::uint64_t seed = 42)`
- `std::vector<double> forward(const std::vector<double>& input) const`
- `std::vector<double> forward_train(const std::vector<double>& input)`
- `void zero_grad()`
- `void backward_accumulate(const std::vector<double>& grad_output)`
- `void step_sgd(double learning_rate, double grad_clip)`
- `void copy_weights_from(const MLP& other)`
- `void soft_update_from(const MLP& other, double tau)`
- `const std::vector<Layer>& layers() const noexcept`

### `class DQNAgent`
- `explicit DQNAgent(const DQNConfig& config)`
- `std::vector<double> predict(const std::vector<double>& state) const`
- `std::size_t select_action(const std::vector<double>& state)`
- `std::size_t best_action(const std::vector<double>& state) const`
- `double train_step(const std::vector<Transition>& batch)`: Performs one gradient step on the transition batch and returns the mean half-MSE TD loss.
- `void hard_update_target()`
- `void soft_update_target()`
- `void soft_update_target(double tau)`
- `void decay_epsilon() noexcept`
- `double epsilon() const noexcept`
- `void set_epsilon(double epsilon)`
- `const DQNConfig& config() const noexcept`
- `const MLP& policy_network() const noexcept`
- `const MLP& target_network() const noexcept`

## Example

```cpp
#include <iostream>
#include <vector>
#include "dqn_agent.hpp"

int main() {
    ai::dqn_agent::DQNConfig cfg;
    cfg.state_dim = 2;
    cfg.action_dim = 2;
    cfg.hidden_dims = {16, 16};
    cfg.learning_rate = 0.01;
    cfg.epsilon = 0.2;

    ai::dqn_agent::DQNAgent agent(cfg);

    std::vector<ai::dqn_agent::Transition> batch = {
        {{0.0, 1.0}, 1, 1.0, {1.0, 1.0}, true},
        {{1.0, 0.0}, 0, -0.5, {0.5, 0.0}, false},
        {{0.2, 0.8}, 1, 1.0, {1.0, 0.8}, true},
        {{0.9, 0.1}, 0, -0.2, {0.4, 0.1}, false}
    };

    double initial_loss = agent.train_step(batch);
    double final_loss = initial_loss;
    for (int i = 0; i < 50; ++i) {
        final_loss = agent.train_step(batch);
        agent.soft_update_target();
    }
    agent.decay_epsilon();

    std::cout << "Initial loss: " << initial_loss << "\n";
    std::cout << "Final loss: " << final_loss << "\n";
    std::cout << "Best action for (0.0, 1.0): " << agent.best_action({0.0, 1.0}) << "\n";
    return 0;
}
```
