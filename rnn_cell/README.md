# RNN Cells Library (`rnn_cell`)

A header-only C++17 implementation of `VanillaRNNCell`, `LSTMCell`, and `GRUCell` with sequence unrolling and Backpropagation Through Time (BPTT) for RNN and LSTM.

## Requirements

- C++17 compatible compiler
- Standard library only

## Installation

```cpp
#include "rnn_cell/rnn_cell.hpp"
```

## API Reference

Namespace: `ai::rnn_cell`

- `VanillaRNNCell(input_size, hidden_size, seed = 42)`: `forward_step`, `forward_sequence`, `backward_sequence`, `zero_grad`, `grad_w_ih()`, `grad_w_hh()`, `grad_b_h()`
- `LSTMCell(input_size, hidden_size, seed = 42)`: `forward_step(x, LSTMState)`, `forward_sequence`, `backward_sequence`, `zero_grad`, `grad_w_ih()`, `grad_w_hh()`, `grad_b()`
- `GRUCell(input_size, hidden_size, seed = 42)`: `forward_step(x, h_prev)`, `forward_sequence`

## Usage Example

```cpp
#include <iostream>
#include <vector>
#include "rnn_cell/rnn_cell.hpp"

int main() {
    ai::rnn_cell::LSTMCell lstm(4, 8);
    std::vector<std::vector<double>> seq = {
        {1.0, 0.0, -1.0, 0.5},
        {0.2, 0.4, 0.1, -0.3}
    };
    auto out = lstm.forward_sequence(seq);
    std::vector<std::vector<double>> grads(2, std::vector<double>(8, 0.1));
    auto dx = lstm.backward_sequence(seq, grads);
    std::cout << "Final hidden[0]: " << out.back()[0] << ", dx[0][0]: " << dx[0][0] << "\n";
    return 0;
}
```
