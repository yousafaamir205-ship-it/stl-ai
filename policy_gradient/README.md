# policy_gradient

Header-only C++17 policy gradient reinforcement learning library implementing **REINFORCE** (Monte Carlo policy gradient with rewards-to-go and return normalization) and **Advantage Actor-Critic (A2C)** with a softmax actor MLP, value baseline critic MLP, and entropy regularization.

## Features

- Numerically stable softmax (`max`-shifted log-sum-exp)
- Discounted rewards-to-go with optional bootstrapping and standardization
- `REINFORCEAgent` with entropy bonus and gradient clipping
- `A2CAgent` with separate actor and critic MLPs and advantage estimation `A(s, a) = G_t - V(s_t)`

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "policy_gradient.hpp"
```

All symbols reside in `namespace ai::policy_gradient`.

## API Reference

### `struct TrajectoryStep`
- `std::vector<double> state`
- `std::size_t action`
- `double reward`

### `struct A2CLoss`
- `double actor_loss`
- `double critic_loss`

### Helper Functions
- `std::vector<double> softmax(const std::vector<double>& logits)`
- `std::vector<double> compute_rewards_to_go(const std::vector<TrajectoryStep>& trajectory, double discount_factor, double bootstrap_value = 0.0, bool normalize = true)`

### `class DenseMLP`
- `DenseMLP(const std::vector<std::size_t>& layer_sizes, std::uint64_t seed)`
- `std::vector<double> forward(const std::vector<double>& input) const`
- `std::vector<double> forward_train(const std::vector<double>& input)`
- `void zero_grad()`
- `void backward_accumulate(const std::vector<double>& grad_output)`
- `void step_sgd(double learning_rate, double grad_clip = 5.0)`

### `class REINFORCEAgent`
- `REINFORCEAgent(std::size_t state_dim, std::size_t action_dim, const std::vector<std::size_t>& hidden_dims = {32}, double learning_rate = 0.01, double discount_factor = 0.99, bool normalize_returns = true, double entropy_coef = 0.001, std::uint64_t seed = 42)`
- `std::vector<double> action_probs(const std::vector<double>& state) const`
- `std::size_t select_action(const std::vector<double>& state)`
- `std::size_t best_action(const std::vector<double>& state) const`
- `double update(const std::vector<TrajectoryStep>& trajectory)`

### `class A2CAgent`
- `A2CAgent(std::size_t state_dim, std::size_t action_dim, const std::vector<std::size_t>& hidden_dims = {32}, double actor_lr = 0.005, double critic_lr = 0.01, double discount_factor = 0.99, double entropy_coef = 0.001, std::uint64_t seed = 42)`
- `std::vector<double> action_probs(const std::vector<double>& state) const`
- `double estimate_value(const std::vector<double>& state) const`
- `std::size_t select_action(const std::vector<double>& state)`
- `std::size_t best_action(const std::vector<double>& state) const`
- `A2CLoss update(const std::vector<TrajectoryStep>& trajectory, const std::vector<double>& next_state = {}, bool done = true)`

## Example

```cpp
#include <iostream>
#include <vector>
#include "policy_gradient.hpp"

int main() {
    ai::policy_gradient::REINFORCEAgent reinforce(2, 2, {16}, 0.05, 0.95, true, 0.001, 7);
    for (int ep = 0; ep < 100; ++ep) {
        std::vector<ai::policy_gradient::TrajectoryStep> traj;
        std::vector<double> state = {1.0, -1.0};
        std::size_t action = reinforce.select_action(state);
        double reward = (action == 0) ? 1.0 : -1.0;
        traj.push_back({state, action, reward});
        reinforce.update(traj);
    }
    std::cout << "REINFORCE best action: " << reinforce.best_action({1.0, -1.0}) << "\n";

    ai::policy_gradient::A2CAgent a2c(2, 2, {16}, 0.02, 0.05, 0.95, 0.001, 11);
    ai::policy_gradient::A2CLoss loss{};
    for (int ep = 0; ep < 100; ++ep) {
        std::vector<double> state = {0.5, 0.5};
        std::size_t action = a2c.select_action(state);
        double reward = (action == 1) ? 2.0 : 0.0;
        loss = a2c.update({{state, action, reward}}, {}, true);
    }
    std::cout << "A2C best action: " << a2c.best_action({0.5, 0.5})
              << ", value: " << a2c.estimate_value({0.5, 0.5})
              << ", critic loss: " << loss.critic_loss << "\n";
    return 0;
}
```
