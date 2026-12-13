# q_learning

Header-only C++17 tabular reinforcement learning library implementing off-policy **Q-Learning** (`QLearningAgent`) and on-policy **SARSA** (`SARSAAgent`).

## Features

- Epsilon-greedy exploration with configurable exponential decay and floor
- Off-policy TD(0) update (`QLearningAgent`) and on-policy TD(0) update (`SARSAAgent`)
- Binary Q-table serialization (`save_table` / `load_table`) with magic header and dimension checks
- Full bounds and hyperparameter validation

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "q_learning.hpp"
```

All symbols reside in `namespace ai::q_learning`.

## API Reference

### `class TabularAgentBase`
- `TabularAgentBase(std::size_t num_states, std::size_t num_actions, double learning_rate = 0.1, double discount_factor = 0.99, double epsilon = 1.0, double epsilon_min = 0.01, double epsilon_decay = 0.995, std::uint64_t seed = 42)`
- `std::size_t select_action(std::size_t state)`: Epsilon-greedy action selection.
- `std::size_t best_action(std::size_t state) const`: Greedy action maximizing `Q(state, a)`.
- `double max_q(std::size_t state) const`: Maximum Q-value in `state`.
- `void decay_epsilon() noexcept`: Multiplies `epsilon` by `epsilon_decay`, clamped to `epsilon_min`.
- `double q_value(std::size_t state, std::size_t action) const`
- `void set_q_value(std::size_t state, std::size_t action, double value)`
- `void reset_table(double initial_value = 0.0)`
- `void save_table(const std::string& filepath) const`
- `void load_table(const std::string& filepath)`
- Accessors: `num_states()`, `num_actions()`, `learning_rate()`, `discount_factor()`, `epsilon()`, `epsilon_min()`, `epsilon_decay()`, `set_epsilon(double)`, `q_table()`

### `class QLearningAgent : public TabularAgentBase`
- `double update(std::size_t state, std::size_t action, double reward, std::size_t next_state, bool done)`: Performs off-policy Q-learning update and returns the TD error.

### `class SARSAAgent : public TabularAgentBase`
- `double update(std::size_t state, std::size_t action, double reward, std::size_t next_state, std::size_t next_action, bool done)`: Performs on-policy SARSA update and returns the TD error.

## Example

```cpp
#include <iostream>
#include "q_learning.hpp"

int main() {
    ai::q_learning::QLearningAgent q_agent(5, 2, 0.2, 0.95, 0.5, 0.05, 0.99, 123);

    for (int ep = 0; ep < 200; ++ep) {
        std::size_t state = 0;
        for (int step = 0; step < 20; ++step) {
            std::size_t action = q_agent.select_action(state);
            std::size_t next_state = (action == 1 && state < 4) ? state + 1 : (state > 0 ? state - 1 : 0);
            bool done = (next_state == 4);
            double reward = done ? 10.0 : -0.1;
            q_agent.update(state, action, reward, next_state, done);
            state = next_state;
            if (done) {
                break;
            }
        }
        q_agent.decay_epsilon();
    }

    std::cout << "Best action at state 0: " << q_agent.best_action(0) << "\n";
    std::cout << "Q(3, 1): " << q_agent.q_value(3, 1) << "\n";

    ai::q_learning::SARSAAgent sarsa_agent(5, 2);
    std::size_t s = 0;
    std::size_t a = sarsa_agent.select_action(s);
    std::size_t ns = 1;
    std::size_t na = sarsa_agent.select_action(ns);
    double td = sarsa_agent.update(s, a, -0.1, ns, na, false);
    std::cout << "SARSA TD error: " << td << "\n";
    return 0;
}
```
