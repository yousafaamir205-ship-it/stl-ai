#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::astar_pathfinder {

enum class Connectivity {
    FourWay,
    EightWay
};

enum class Heuristic {
    Manhattan,
    Euclidean,
    Octile,
    Zero
};

struct GridPoint {
    int row = 0;
    int col = 0;

    bool operator==(const GridPoint& other) const noexcept {
        return row == other.row && col == other.col;
    }

    bool operator!=(const GridPoint& other) const noexcept {
        return !(*this == other);
    }
};

struct GridPathResult {
    bool found = false;
    double total_cost = 0.0;
    std::size_t nodes_expanded = 0;
    std::vector<GridPoint> path;
};

struct GraphPathResult {
    bool found = false;
    double total_cost = 0.0;
    std::size_t nodes_expanded = 0;
    std::vector<std::size_t> path;
};

class GridMap {
public:
    GridMap(int rows, int cols, bool default_blocked = false)
        : rows_(rows),
          cols_(cols),
          blocked_(rows > 0 && cols > 0 ? static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) : 0,
                   default_blocked ? 1 : 0) {
        if (rows <= 0 || cols <= 0) {
            throw std::invalid_argument("Grid dimensions must be positive");
        }
    }

    bool in_bounds(int row, int col) const noexcept {
        return row >= 0 && row < rows_ && col >= 0 && col < cols_;
    }

    bool in_bounds(GridPoint p) const noexcept {
        return in_bounds(p.row, p.col);
    }

    bool is_blocked(int row, int col) const {
        validate(row, col);
        return blocked_[index(row, col)] != 0;
    }

    bool is_blocked(GridPoint p) const {
        return is_blocked(p.row, p.col);
    }

    void set_blocked(int row, int col, bool blocked = true) {
        validate(row, col);
        blocked_[index(row, col)] = blocked ? 1 : 0;
    }

    void set_blocked(GridPoint p, bool blocked = true) {
        set_blocked(p.row, p.col, blocked);
    }

    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }

    std::size_t index(int row, int col) const noexcept {
        return static_cast<std::size_t>(row) * static_cast<std::size_t>(cols_) +
               static_cast<std::size_t>(col);
    }

    GridPoint point_from_index(std::size_t idx) const noexcept {
        return {static_cast<int>(idx / static_cast<std::size_t>(cols_)),
                static_cast<int>(idx % static_cast<std::size_t>(cols_))};
    }

private:
    int rows_;
    int cols_;
    std::vector<std::uint8_t> blocked_;

    void validate(int row, int col) const {
        if (!in_bounds(row, col)) {
            throw std::out_of_range("Grid coordinates out of bounds");
        }
    }
};

class GridPathfinder {
public:
    static double compute_heuristic(GridPoint a, GridPoint b, Heuristic h) noexcept {
        const double dr = std::abs(static_cast<double>(a.row - b.row));
        const double dc = std::abs(static_cast<double>(a.col - b.col));
        switch (h) {
            case Heuristic::Manhattan:
                return dr + dc;
            case Heuristic::Euclidean:
                return std::sqrt(dr * dr + dc * dc);
            case Heuristic::Octile: {
                constexpr double kSqrt2Minus1 = 0.41421356237309505;
                const double dmin = std::min(dr, dc);
                const double dmax = std::max(dr, dc);
                return dmax + kSqrt2Minus1 * dmin;
            }
            case Heuristic::Zero:
            default:
                return 0.0;
        }
    }

    static GridPathResult find_path_astar(const GridMap& grid,
                                          GridPoint start,
                                          GridPoint goal,
                                          Connectivity conn = Connectivity::FourWay,
                                          Heuristic heuristic = Heuristic::Manhattan,
                                          bool allow_corner_cutting = false) {
        if (!grid.in_bounds(start) || !grid.in_bounds(goal)) {
            throw std::out_of_range("Start or goal is out of grid bounds");
        }
        if (grid.is_blocked(start) || grid.is_blocked(goal)) {
            return {};
        }
        if (start == goal) {
            return {true, 0.0, 0, {start}};
        }

        const std::size_t total = static_cast<std::size_t>(grid.rows()) * static_cast<std::size_t>(grid.cols());
        const double inf = std::numeric_limits<double>::infinity();
        const std::size_t invalid_parent = std::numeric_limits<std::size_t>::max();

        std::vector<double> g_score(total, inf);
        std::vector<std::size_t> parent(total, invalid_parent);
        std::vector<std::uint8_t> closed(total, 0);

        struct QueueItem {
            double f;
            double g;
            std::size_t idx;
            bool operator>(const QueueItem& other) const noexcept {
                if (f != other.f) {
                    return f > other.f;
                }
                return g > other.g;
            }
        };

        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> open;
        const std::size_t start_idx = grid.index(start.row, start.col);
        const std::size_t goal_idx = grid.index(goal.row, goal.col);

        g_score[start_idx] = 0.0;
        open.push({compute_heuristic(start, goal, heuristic), 0.0, start_idx});

        constexpr int dr4[4] = {-1, 1, 0, 0};
        constexpr int dc4[4] = {0, 0, -1, 1};
        constexpr int dr8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
        constexpr int dc8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
        constexpr double kSqrt2 = 1.4142135623730951;

        const int num_dirs = (conn == Connectivity::FourWay) ? 4 : 8;
        const int* dr = (conn == Connectivity::FourWay) ? dr4 : dr8;
        const int* dc = (conn == Connectivity::FourWay) ? dc4 : dc8;

        std::size_t expanded = 0;

        while (!open.empty()) {
            const QueueItem cur = open.top();
            open.pop();

            if (closed[cur.idx] != 0) {
                continue;
            }
            closed[cur.idx] = 1;
            ++expanded;

            if (cur.idx == goal_idx) {
                std::vector<GridPoint> path;
                std::size_t trace = goal_idx;
                while (trace != invalid_parent) {
                    path.push_back(grid.point_from_index(trace));
                    trace = parent[trace];
                }
                std::reverse(path.begin(), path.end());
                return {true, g_score[goal_idx], expanded, std::move(path)};
            }

            const GridPoint p = grid.point_from_index(cur.idx);
            for (int d = 0; d < num_dirs; ++d) {
                const int nr = p.row + dr[d];
                const int nc = p.col + dc[d];
                if (!grid.in_bounds(nr, nc) || grid.is_blocked(nr, nc)) {
                    continue;
                }
                const bool is_diag = (dr[d] != 0 && dc[d] != 0);
                if (is_diag && !allow_corner_cutting) {
                    if (grid.is_blocked(p.row + dr[d], p.col) || grid.is_blocked(p.row, p.col + dc[d])) {
                        continue;
                    }
                }
                const std::size_t n_idx = grid.index(nr, nc);
                if (closed[n_idx] != 0) {
                    continue;
                }
                const double step_cost = is_diag ? kSqrt2 : 1.0;
                const double tentative_g = g_score[cur.idx] + step_cost;
                if (tentative_g < g_score[n_idx]) {
                    g_score[n_idx] = tentative_g;
                    parent[n_idx] = cur.idx;
                    const double f = tentative_g + compute_heuristic({nr, nc}, goal, heuristic);
                    open.push({f, tentative_g, n_idx});
                }
            }
        }

        return {false, 0.0, expanded, {}};
    }

    static GridPathResult find_path_dijkstra(const GridMap& grid,
                                             GridPoint start,
                                             GridPoint goal,
                                             Connectivity conn = Connectivity::FourWay,
                                             bool allow_corner_cutting = false) {
        return find_path_astar(grid, start, goal, conn, Heuristic::Zero, allow_corner_cutting);
    }
};

class WeightedGraph {
public:
    struct Edge {
        std::size_t to = 0;
        double weight = 0.0;
    };

    explicit WeightedGraph(std::size_t num_nodes) : adj_(num_nodes) {
        if (num_nodes == 0) {
            throw std::invalid_argument("WeightedGraph must have at least one node");
        }
    }

    void add_edge(std::size_t u, std::size_t v, double weight, bool bidirectional = false) {
        validate_node(u);
        validate_node(v);
        if (!std::isfinite(weight) || weight < 0.0) {
            throw std::invalid_argument("Edge weight must be finite and non-negative");
        }
        adj_[u].push_back({v, weight});
        if (bidirectional && u != v) {
            adj_[v].push_back({u, weight});
        }
    }

    std::size_t num_nodes() const noexcept { return adj_.size(); }

    const std::vector<Edge>& neighbors(std::size_t u) const {
        validate_node(u);
        return adj_[u];
    }

private:
    std::vector<std::vector<Edge>> adj_;

    void validate_node(std::size_t u) const {
        if (u >= adj_.size()) {
            throw std::out_of_range("Graph node index out of range");
        }
    }
};

class GraphPathfinder {
public:
    template <typename HeuristicFn>
    static GraphPathResult find_path_astar(const WeightedGraph& graph,
                                           std::size_t start,
                                           std::size_t goal,
                                           HeuristicFn heuristic_fn) {
        const std::size_t n = graph.num_nodes();
        if (start >= n || goal >= n) {
            throw std::out_of_range("Start or goal node index out of range");
        }
        if (start == goal) {
            return {true, 0.0, 0, {start}};
        }

        const double inf = std::numeric_limits<double>::infinity();
        const std::size_t invalid_parent = std::numeric_limits<std::size_t>::max();
        std::vector<double> g_score(n, inf);
        std::vector<std::size_t> parent(n, invalid_parent);
        std::vector<std::uint8_t> closed(n, 0);

        struct QueueItem {
            double f;
            double g;
            std::size_t node;
            bool operator>(const QueueItem& other) const noexcept {
                if (f != other.f) {
                    return f > other.f;
                }
                return g > other.g;
            }
        };

        std::priority_queue<QueueItem, std::vector<QueueItem>, std::greater<QueueItem>> open;
        g_score[start] = 0.0;
        open.push({static_cast<double>(heuristic_fn(start, goal)), 0.0, start});
        std::size_t expanded = 0;

        while (!open.empty()) {
            const QueueItem cur = open.top();
            open.pop();
            if (closed[cur.node] != 0) {
                continue;
            }
            closed[cur.node] = 1;
            ++expanded;

            if (cur.node == goal) {
                std::vector<std::size_t> path;
                std::size_t trace = goal;
                while (trace != invalid_parent) {
                    path.push_back(trace);
                    trace = parent[trace];
                }
                std::reverse(path.begin(), path.end());
                return {true, g_score[goal], expanded, std::move(path)};
            }

            for (const auto& edge : graph.neighbors(cur.node)) {
                if (closed[edge.to] != 0) {
                    continue;
                }
                const double tentative_g = g_score[cur.node] + edge.weight;
                if (tentative_g < g_score[edge.to]) {
                    g_score[edge.to] = tentative_g;
                    parent[edge.to] = cur.node;
                    const double h = static_cast<double>(heuristic_fn(edge.to, goal));
                    open.push({tentative_g + h, tentative_g, edge.to});
                }
            }
        }

        return {false, 0.0, expanded, {}};
    }

    static GraphPathResult find_path_dijkstra(const WeightedGraph& graph,
                                              std::size_t start,
                                              std::size_t goal) {
        return find_path_astar(graph, start, goal, [](std::size_t, std::size_t) { return 0.0; });
    }
};

}
