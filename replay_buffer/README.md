# replay_buffer

Self-contained C++17 header-only library implementing a uniform circular `ReplayBuffer<Transition>` and a `PrioritizedReplayBuffer<Transition>` backed by a binary `SumTree` for $O(\log N)$ prioritized sampling and importance-sampling weight calculation.

## Requirements

- C++17 compatible compiler
- Standard C++17 STL only

## How to Include

```cpp
#include "replay_buffer.hpp"
```

All symbols reside in `namespace ai::replay_buffer`.

## API Reference

### `ReplayBuffer<Transition>`

- `explicit ReplayBuffer(std::size_t capacity, unsigned int seed = 42)`
- `void push(const Transition& transition)`
- `void push(Transition&& transition)`
- `std::vector<Transition> sample(std::size_t batch_size)`
- `std::size_t size() const`
- `std::size_t capacity() const`
- `bool empty() const`
- `void clear()`

### `SumTree`

Binary segment tree supporting $O(\log N)$ priority updates, prefix-sum lookup, and $O(1)$ minimum-priority queries.

- `explicit SumTree(std::size_t capacity)`
- `void update(std::size_t data_idx, double priority)`
- `std::pair<std::size_t, double> get(double s) const`
- `double total() const`
- `double min_priority() const`
- `std::size_t capacity() const`
- `void clear()`

### `PrioritizedSample<Transition>`

- `std::vector<Transition> transitions`
- `std::vector<std::size_t> indices`
- `std::vector<double> weights`

### `PrioritizedReplayBuffer<Transition>`

- `PrioritizedReplayBuffer(std::size_t capacity, double alpha = 0.6, double beta = 0.4, double eps = 1e-6, unsigned int seed = 42)`
- `void push(const Transition& transition)`
- `void push(const Transition& transition, double priority)`
- `PrioritizedSample<Transition> sample(std::size_t batch_size, double beta_override = -1.0)`
- `void update_priorities(const std::vector<std::size_t>& indices, const std::vector<double>& priorities)`
- `void set_beta(double beta)`
- `double alpha() const`
- `double beta() const`
- `double max_priority() const`
- `std::size_t size() const`
- `std::size_t capacity() const`
- `bool empty() const`
- `void clear()`

## Complete Example

```cpp
#include "replay_buffer.hpp"
#include <iostream>
#include <vector>

struct Transition {
    int state;
    int action;
    double reward;
    int next_state;
    bool done;
};

int main() {
    using namespace ai::replay_buffer;

    ReplayBuffer<Transition> uniform_buf(100, 7);
    for (int i = 0; i < 10; ++i) {
        uniform_buf.push(Transition{i, i % 2, 1.0, i + 1, i == 9});
    }
    auto u_batch = uniform_buf.sample(4);
    std::cout << "Uniform batch size: " << u_batch.size() << "\n";

    PrioritizedReplayBuffer<Transition> per_buf(100, 0.6, 0.4, 1e-6, 42);
    for (int i = 0; i < 10; ++i) {
        per_buf.push(Transition{i, i % 2, static_cast<double>(i), i + 1, false}, 0.1 + i * 0.2);
    }

    auto batch = per_buf.sample(4);
    for (std::size_t i = 0; i < batch.transitions.size(); ++i) {
        std::cout << "Sampled state=" << batch.transitions[i].state
                  << " idx=" << batch.indices[i]
                  << " weight=" << batch.weights[i] << "\n";
    }

    std::vector<double> td_errors(batch.indices.size(), 2.5);
    per_buf.update_priorities(batch.indices, td_errors);
    std::cout << "Max priority: " << per_buf.max_priority() << "\n";

    return 0;
}
```
