# mcts_planner

Header-only C++17 generic Monte Carlo Tree Search (`MCTSPlanner`) library supporting arbitrary discrete state/action game environments with UCT selection, randomized expansion, rollout simulation, and perspective-aware backpropagation.

## Features

- Generic `MCTSPlanner<State, Action, Env>` supporting both polymorphic `Environment<State, Action>` subclasses and zero-overhead duck-typed environments
- Upper Confidence Bound applied to Trees (UCT) selection
- Multi-player and single-player compatible backpropagation using `evaluate(terminal_state, mover_player)`
- Full per-action visit and mean-value statistics via `search_with_stats`

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "mcts_planner.hpp"
```

All symbols reside in `namespace ai::mcts_planner`.

## API Reference

### `template <typename State, typename Action> class Environment`
Abstract interface that game environments may inherit from (or satisfy structurally):
- `std::vector<Action> legal_actions(const State& state) const`
- `State next_state(const State& state, const Action& action) const`
- `bool is_terminal(const State& state) const`
- `int current_player(const State& state) const`
- `double evaluate(const State& state, int perspective_player) const`

### `struct MCTSConfig`
- `double exploration_c` (default `1.4142135623730951`)
- `std::size_t max_iterations` (default `1000`)
- `std::size_t max_rollout_depth` (default `100`)
- `std::uint64_t seed` (default `42`)

### `template <typename Action> struct ActionStats`
- `Action action`
- `std::size_t visits`
- `double total_value`
- `double mean_value`

### `template <typename State, typename Action, typename Env = Environment<State, Action>> class MCTSPlanner`
- `explicit MCTSPlanner(const MCTSConfig& config = MCTSConfig{})`
- `Action search(const Env& env, const State& root_state)`: Runs MCTS simulations and returns the most-visited action.
- `std::vector<ActionStats<Action>> search_with_stats(const Env& env, const State& root_state)`: Runs MCTS simulations and returns per-child statistics.
- `const MCTSConfig& config() const noexcept`

## Example

```cpp
#include <iostream>
#include <vector>
#include "mcts_planner.hpp"

struct NimState {
    int stones = 5;
    int player = 0;
};

class NimEnv : public ai::mcts_planner::Environment<NimState, int> {
public:
    std::vector<int> legal_actions(const NimState& s) const override {
        std::vector<int> actions;
        for (int take = 1; take <= 2 && take <= s.stones; ++take) {
            actions.push_back(take);
        }
        return actions;
    }

    NimState next_state(const NimState& s, const int& action) const override {
        return {s.stones - action, 1 - s.player};
    }

    bool is_terminal(const NimState& s) const override {
        return s.stones == 0;
    }

    int current_player(const NimState& s) const override {
        return s.player;
    }

    double evaluate(const NimState& s, int perspective_player) const override {
        if (s.stones != 0) {
            return 0.0;
        }
        int winner = 1 - s.player;
        return (winner == perspective_player) ? 1.0 : -1.0;
    }
};

int main() {
    NimEnv env;
    ai::mcts_planner::MCTSConfig cfg;
    cfg.max_iterations = 800;
    cfg.seed = 99;

    ai::mcts_planner::MCTSPlanner<NimState, int> planner(cfg);
    NimState root{4, 0};

    auto stats = planner.search_with_stats(env, root);
    for (const auto& st : stats) {
        std::cout << "Take " << st.action << " -> visits=" << st.visits
                  << ", mean_value=" << st.mean_value << "\n";
    }
    int best = planner.search(env, root);
    std::cout << "Chosen action for 4 stones: take " << best << "\n";
    return 0;
}
```
