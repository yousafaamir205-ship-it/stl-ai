# astar_pathfinder

Header-only C++17 **A*** and **Dijkstra** pathfinding library supporting both 2D occupancy grids (4-way and 8-way connectivity with corner-cutting control and Manhattan/Euclidean/Octile heuristics) and general non-negative weighted directed/undirected graphs.

## Features

- `GridMap` occupancy grid with bounds checking and obstacle toggling
- `GridPathfinder` supporting A* and Dijkstra for 4-way and 8-way movement
- Heuristics: `Manhattan`, `Euclidean`, `Octile`, and `Zero`
- Optional diagonal corner-cutting prevention
- `WeightedGraph` adjacency list and `GraphPathfinder` with generic heuristic functor A* and Dijkstra

## Requirements

- C++17 compatible compiler
- Standard Template Library only

## How to Include

```cpp
#include "astar_pathfinder.hpp"
```

All symbols reside in `namespace ai::astar_pathfinder`.

## API Reference

### Enums & Result Structs
- `enum class Connectivity { FourWay, EightWay }`
- `enum class Heuristic { Manhattan, Euclidean, Octile, Zero }`
- `struct GridPoint { int row; int col; }`
- `struct GridPathResult { bool found; double total_cost; std::size_t nodes_expanded; std::vector<GridPoint> path; }`
- `struct GraphPathResult { bool found; double total_cost; std::size_t nodes_expanded; std::vector<std::size_t> path; }`

### `class GridMap`
- `GridMap(int rows, int cols, bool default_blocked = false)`
- `bool in_bounds(int row, int col) const noexcept` / `in_bounds(GridPoint p) const noexcept`
- `bool is_blocked(int row, int col) const` / `is_blocked(GridPoint p) const`
- `void set_blocked(int row, int col, bool blocked = true)` / `set_blocked(GridPoint p, bool blocked = true)`
- `int rows() const noexcept`, `int cols() const noexcept`

### `class GridPathfinder`
- `static double compute_heuristic(GridPoint a, GridPoint b, Heuristic h) noexcept`
- `static GridPathResult find_path_astar(const GridMap& grid, GridPoint start, GridPoint goal, Connectivity conn = Connectivity::FourWay, Heuristic heuristic = Heuristic::Manhattan, bool allow_corner_cutting = false)`
- `static GridPathResult find_path_dijkstra(const GridMap& grid, GridPoint start, GridPoint goal, Connectivity conn = Connectivity::FourWay, bool allow_corner_cutting = false)`

### `class WeightedGraph`
- `explicit WeightedGraph(std::size_t num_nodes)`
- `void add_edge(std::size_t u, std::size_t v, double weight, bool bidirectional = false)`
- `std::size_t num_nodes() const noexcept`
- `const std::vector<Edge>& neighbors(std::size_t u) const`

### `class GraphPathfinder`
- `template <typename HeuristicFn> static GraphPathResult find_path_astar(const WeightedGraph& graph, std::size_t start, std::size_t goal, HeuristicFn heuristic_fn)`
- `static GraphPathResult find_path_dijkstra(const WeightedGraph& graph, std::size_t start, std::size_t goal)`

## Example

```cpp
#include <iostream>
#include "astar_pathfinder.hpp"

int main() {
    ai::astar_pathfinder::GridMap grid(5, 5);
    grid.set_blocked(1, 2, true);
    grid.set_blocked(2, 2, true);
    grid.set_blocked(3, 2, true);

    auto grid_res = ai::astar_pathfinder::GridPathfinder::find_path_astar(
        grid,
        {2, 0},
        {2, 4},
        ai::astar_pathfinder::Connectivity::EightWay,
        ai::astar_pathfinder::Heuristic::Octile);

    std::cout << "Grid path found: " << grid_res.found
              << ", cost: " << grid_res.total_cost
              << ", steps: " << grid_res.path.size() << "\n";

    ai::astar_pathfinder::WeightedGraph graph(4);
    graph.add_edge(0, 1, 1.5, true);
    graph.add_edge(1, 3, 2.0, true);
    graph.add_edge(0, 2, 1.0, true);
    graph.add_edge(2, 3, 4.0, true);

    auto graph_res = ai::astar_pathfinder::GraphPathfinder::find_path_dijkstra(graph, 0, 3);
    std::cout << "Graph path found: " << graph_res.found
              << ", cost: " << graph_res.total_cost << "\n";
    return 0;
}
```
