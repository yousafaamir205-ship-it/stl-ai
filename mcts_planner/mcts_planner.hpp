#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ai::mcts_planner {

template <typename State, typename Action>
class Environment {
public:
    virtual ~Environment() = default;
    virtual std::vector<Action> legal_actions(const State& state) const = 0;
    virtual State next_state(const State& state, const Action& action) const = 0;
    virtual bool is_terminal(const State& state) const = 0;
    virtual int current_player(const State& state) const = 0;
    virtual double evaluate(const State& state, int perspective_player) const = 0;
};

struct MCTSConfig {
    double exploration_c = 1.4142135623730951;
    std::size_t max_iterations = 1000;
    std::size_t max_rollout_depth = 100;
    std::uint64_t seed = 42;
};

template <typename Action>
struct ActionStats {
    Action action;
    std::size_t visits = 0;
    double total_value = 0.0;
    double mean_value = 0.0;
};

template <typename State, typename Action, typename Env = Environment<State, Action>>
class MCTSPlanner {
public:
    explicit MCTSPlanner(const MCTSConfig& config = MCTSConfig{})
        : config_(config), rng_(config.seed) {
        if (config_.exploration_c < 0.0 || !std::isfinite(config_.exploration_c)) {
            throw std::invalid_argument("exploration_c must be finite and non-negative");
        }
        if (config_.max_iterations == 0) {
            throw std::invalid_argument("max_iterations must be positive");
        }
    }

    Action search(const Env& env, const State& root_state) {
        auto stats = search_with_stats(env, root_state);
        if (stats.empty()) {
            throw std::logic_error("No legal actions available from root state");
        }
        auto best_it = std::max_element(
            stats.begin(), stats.end(),
            [](const ActionStats<Action>& a, const ActionStats<Action>& b) {
                if (a.visits != b.visits) {
                    return a.visits < b.visits;
                }
                return a.mean_value < b.mean_value;
            });
        return best_it->action;
    }

    std::vector<ActionStats<Action>> search_with_stats(const Env& env, const State& root_state) {
        if (env.is_terminal(root_state)) {
            return {};
        }

        auto root = std::make_unique<Node>();
        root->state = root_state;
        root->player_to_move = env.current_player(root_state);
        root->mover_player = root->player_to_move;
        root->untried_actions = env.legal_actions(root_state);
        if (root->untried_actions.empty()) {
            return {};
        }

        for (std::size_t iter = 0; iter < config_.max_iterations; ++iter) {
            Node* node = select_and_expand(env, root.get());
            const State terminal_state = rollout(env, node->state);
            backpropagate(env, node, terminal_state);
        }

        std::vector<ActionStats<Action>> result;
        result.reserve(root->children.size());
        for (const auto& child : root->children) {
            const double mean = child->visits > 0
                                    ? child->total_value / static_cast<double>(child->visits)
                                    : 0.0;
            result.push_back({child->incoming_action, child->visits, child->total_value, mean});
        }
        return result;
    }

    const MCTSConfig& config() const noexcept { return config_; }

private:
    struct Node {
        State state{};
        Action incoming_action{};
        int player_to_move = 0;
        int mover_player = 0;
        Node* parent = nullptr;
        std::vector<Action> untried_actions;
        std::vector<std::unique_ptr<Node>> children;
        std::size_t visits = 0;
        double total_value = 0.0;
    };

    MCTSConfig config_;
    std::mt19937_64 rng_;

    Node* select_and_expand(const Env& env, Node* root) {
        Node* current = root;
        while (!env.is_terminal(current->state)) {
            if (!current->untried_actions.empty()) {
                return expand(env, current);
            }
            if (current->children.empty()) {
                return current;
            }
            current = select_uct_child(current);
        }
        return current;
    }

    Node* expand(const Env& env, Node* node) {
        std::uniform_int_distribution<std::size_t> dist(0, node->untried_actions.size() - 1);
        const std::size_t idx = dist(rng_);
        Action action = node->untried_actions[idx];
        node->untried_actions[idx] = node->untried_actions.back();
        node->untried_actions.pop_back();

        auto child = std::make_unique<Node>();
        child->state = env.next_state(node->state, action);
        child->incoming_action = action;
        child->mover_player = node->player_to_move;
        child->player_to_move = env.is_terminal(child->state)
                                    ? node->player_to_move
                                    : env.current_player(child->state);
        child->parent = node;
        if (!env.is_terminal(child->state)) {
            child->untried_actions = env.legal_actions(child->state);
        }
        Node* raw = child.get();
        node->children.push_back(std::move(child));
        return raw;
    }

    Node* select_uct_child(Node* node) const {
        const double log_parent = std::log(static_cast<double>(std::max<std::size_t>(1, node->visits)));
        Node* best_child = nullptr;
        double best_score = -std::numeric_limits<double>::infinity();

        for (const auto& child : node->children) {
            if (child->visits == 0) {
                return child.get();
            }
            const double exploit = child->total_value / static_cast<double>(child->visits);
            const double explore = config_.exploration_c *
                                   std::sqrt(log_parent / static_cast<double>(child->visits));
            const double uct = exploit + explore;
            if (uct > best_score) {
                best_score = uct;
                best_child = child.get();
            }
        }
        return best_child;
    }

    State rollout(const Env& env, State state) {
        for (std::size_t depth = 0; depth < config_.max_rollout_depth; ++depth) {
            if (env.is_terminal(state)) {
                break;
            }
            const std::vector<Action> actions = env.legal_actions(state);
            if (actions.empty()) {
                break;
            }
            std::uniform_int_distribution<std::size_t> dist(0, actions.size() - 1);
            state = env.next_state(state, actions[dist(rng_)]);
        }
        return state;
    }

    void backpropagate(const Env& env, Node* node, const State& terminal_state) const {
        Node* current = node;
        while (current != nullptr) {
            current->visits += 1;
            if (current->parent != nullptr) {
                current->total_value += env.evaluate(terminal_state, current->mover_player);
            }
            current = current->parent;
        }
    }
};

}
