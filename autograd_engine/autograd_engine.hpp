#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ai::autograd_engine {

struct Node {
    double data = 0.0;
    double grad = 0.0;
    bool requires_grad = true;
    std::vector<std::shared_ptr<Node>> parents;
    std::function<void()> backward_fn;

    explicit Node(double val, bool req_grad = true)
        : data(val), grad(0.0), requires_grad(req_grad) {}
};

class Value {
public:
    Value() : node_(std::make_shared<Node>(0.0, true)) {}

    explicit Value(double data, bool requires_grad = true)
        : node_(std::make_shared<Node>(data, requires_grad)) {}

    explicit Value(std::shared_ptr<Node> node) : node_(std::move(node)) {
        if (!node_) {
            throw std::invalid_argument("Value cannot wrap a null Node");
        }
    }

    double data() const noexcept { return node_->data; }
    double grad() const noexcept { return node_->grad; }
    bool requires_grad() const noexcept { return node_->requires_grad; }

    void set_data(double v) noexcept { node_->data = v; }
    void set_grad(double g) noexcept { node_->grad = g; }
    void add_grad(double g) noexcept { node_->grad += g; }
    void set_requires_grad(bool req) noexcept { node_->requires_grad = req; }

    const std::shared_ptr<Node>& node() const noexcept { return node_; }

    Value operator+() const { return *this; }

    Value operator-() const {
        return (*this) * -1.0;
    }

    Value operator+(const Value& other) const {
        auto out = std::make_shared<Node>(
            node_->data + other.node_->data,
            node_->requires_grad || other.node_->requires_grad);
        out->parents = {node_, other.node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        std::shared_ptr<Node> b = other.node_;
        out->backward_fn = [weak_out, a, b]() {
            auto o = weak_out.lock();
            if (!o) {
                return;
            }
            if (a->requires_grad) {
                a->grad += o->grad;
            }
            if (b->requires_grad) {
                b->grad += o->grad;
            }
        };
        return Value(out);
    }

    Value operator-(const Value& other) const {
        return (*this) + (-other);
    }

    Value operator*(const Value& other) const {
        auto out = std::make_shared<Node>(
            node_->data * other.node_->data,
            node_->requires_grad || other.node_->requires_grad);
        out->parents = {node_, other.node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        std::shared_ptr<Node> b = other.node_;
        out->backward_fn = [weak_out, a, b]() {
            auto o = weak_out.lock();
            if (!o) {
                return;
            }
            if (a->requires_grad) {
                a->grad += b->data * o->grad;
            }
            if (b->requires_grad) {
                b->grad += a->data * o->grad;
            }
        };
        return Value(out);
    }

    Value operator/(const Value& other) const {
        if (std::abs(other.node_->data) < 1e-15) {
            throw std::runtime_error("Division by zero in autograd division");
        }
        return (*this) * other.pow(-1.0);
    }

    Value pow(double exponent) const {
        if (node_->data == 0.0 && exponent < 0.0) {
            throw std::runtime_error("Zero raised to negative power in autograd pow");
        }
        if (node_->data < 0.0 && std::floor(exponent) != exponent) {
            throw std::invalid_argument("Negative base with non-integer exponent in autograd pow");
        }
        double val = std::pow(node_->data, exponent);
        auto out = std::make_shared<Node>(val, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a, exponent]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            if (exponent == 0.0) {
                return;
            }
            double deriv = (a->data == 0.0 && exponent > 1.0)
                ? 0.0
                : exponent * std::pow(a->data, exponent - 1.0);
            a->grad += deriv * o->grad;
        };
        return Value(out);
    }

    Value exp() const {
        double val = std::exp(node_->data);
        auto out = std::make_shared<Node>(val, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            a->grad += o->data * o->grad;
        };
        return Value(out);
    }

    Value log() const {
        if (node_->data <= 0.0) {
            throw std::invalid_argument("Logarithm input must be strictly positive");
        }
        double val = std::log(node_->data);
        auto out = std::make_shared<Node>(val, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            double safe_x = std::max(a->data, 1e-15);
            a->grad += (1.0 / safe_x) * o->grad;
        };
        return Value(out);
    }

    Value tanh() const {
        double t = std::tanh(node_->data);
        auto out = std::make_shared<Node>(t, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            a->grad += (1.0 - o->data * o->data) * o->grad;
        };
        return Value(out);
    }

    Value relu() const {
        double val = node_->data > 0.0 ? node_->data : 0.0;
        auto out = std::make_shared<Node>(val, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            if (a->data > 0.0) {
                a->grad += o->grad;
            }
        };
        return Value(out);
    }

    Value sigmoid() const {
        double x = node_->data;
        double s = (x >= 0.0)
            ? 1.0 / (1.0 + std::exp(-x))
            : std::exp(x) / (1.0 + std::exp(x));
        auto out = std::make_shared<Node>(s, node_->requires_grad);
        out->parents = {node_};
        std::weak_ptr<Node> weak_out = out;
        std::shared_ptr<Node> a = node_;
        out->backward_fn = [weak_out, a]() {
            auto o = weak_out.lock();
            if (!o || !a->requires_grad) {
                return;
            }
            a->grad += o->data * (1.0 - o->data) * o->grad;
        };
        return Value(out);
    }

    std::vector<std::shared_ptr<Node>> topological_order() const {
        std::vector<std::shared_ptr<Node>> topo;
        std::unordered_set<const Node*> visited;
        struct Frame {
            std::shared_ptr<Node> node;
            std::size_t next_parent = 0;
        };
        std::vector<Frame> stack;
        stack.push_back({node_, 0});

        while (!stack.empty()) {
            Frame& top = stack.back();
            if (visited.count(top.node.get()) != 0) {
                stack.pop_back();
                continue;
            }
            if (top.next_parent < top.node->parents.size()) {
                std::shared_ptr<Node> p = top.node->parents[top.next_parent++];
                if (p && visited.count(p.get()) == 0) {
                    stack.push_back({p, 0});
                }
            } else {
                visited.insert(top.node.get());
                topo.push_back(top.node);
                stack.pop_back();
            }
        }
        return topo;
    }

    void backward() {
        std::vector<std::shared_ptr<Node>> topo = topological_order();
        node_->grad = 1.0;
        for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
            if ((*it)->backward_fn) {
                (*it)->backward_fn();
            }
        }
    }

    void zero_grad() {
        std::vector<std::shared_ptr<Node>> topo = topological_order();
        for (const auto& n : topo) {
            n->grad = 0.0;
        }
    }
};

inline Value operator+(const Value& a, double b) { return a + Value(b, false); }
inline Value operator+(double a, const Value& b) { return Value(a, false) + b; }
inline Value operator-(const Value& a, double b) { return a - Value(b, false); }
inline Value operator-(double a, const Value& b) { return Value(a, false) - b; }
inline Value operator*(const Value& a, double b) { return a * Value(b, false); }
inline Value operator*(double a, const Value& b) { return Value(a, false) * b; }
inline Value operator/(const Value& a, double b) { return a / Value(b, false); }
inline Value operator/(double a, const Value& b) { return Value(a, false) / b; }

inline Value pow(const Value& a, double exponent) { return a.pow(exponent); }
inline Value exp(const Value& a) { return a.exp(); }
inline Value log(const Value& a) { return a.log(); }
inline Value tanh(const Value& a) { return a.tanh(); }
inline Value relu(const Value& a) { return a.relu(); }
inline Value sigmoid(const Value& a) { return a.sigmoid(); }

inline void zero_grad(const std::vector<Value>& params) {
    for (const auto& p : params) {
        p.node()->grad = 0.0;
    }
}

class Neuron {
public:
    Neuron(std::size_t nin, bool nonlin = true, std::uint64_t seed = 42)
        : bias_(0.0, true), nonlin_(nonlin) {
        if (nin == 0) {
            throw std::invalid_argument("Neuron input dimension must be positive");
        }
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        weights_.reserve(nin);
        for (std::size_t i = 0; i < nin; ++i) {
            weights_.emplace_back(dist(rng), true);
        }
    }

    Value operator()(const std::vector<Value>& x) const {
        if (x.size() != weights_.size()) {
            throw std::invalid_argument("Input size does not match neuron input dimension");
        }
        Value act = bias_;
        for (std::size_t i = 0; i < weights_.size(); ++i) {
            act = act + weights_[i] * x[i];
        }
        return nonlin_ ? act.tanh() : act;
    }

    std::vector<Value> parameters() const {
        std::vector<Value> params = weights_;
        params.push_back(bias_);
        return params;
    }

private:
    std::vector<Value> weights_;
    Value bias_;
    bool nonlin_;
};

class Layer {
public:
    Layer(std::size_t nin, std::size_t nout, bool nonlin = true, std::uint64_t seed = 42) {
        if (nout == 0) {
            throw std::invalid_argument("Layer output dimension must be positive");
        }
        neurons_.reserve(nout);
        for (std::size_t i = 0; i < nout; ++i) {
            neurons_.emplace_back(nin, nonlin, seed + i * 1009ULL);
        }
    }

    std::vector<Value> operator()(const std::vector<Value>& x) const {
        std::vector<Value> out;
        out.reserve(neurons_.size());
        for (const auto& n : neurons_) {
            out.push_back(n(x));
        }
        return out;
    }

    std::vector<Value> parameters() const {
        std::vector<Value> params;
        for (const auto& n : neurons_) {
            std::vector<Value> np = n.parameters();
            params.insert(params.end(), np.begin(), np.end());
        }
        return params;
    }

private:
    std::vector<Neuron> neurons_;
};

class MLP {
public:
    MLP(std::size_t nin, const std::vector<std::size_t>& nouts, std::uint64_t seed = 42) {
        if (nouts.empty()) {
            throw std::invalid_argument("MLP must have at least one layer");
        }
        std::size_t current_in = nin;
        layers_.reserve(nouts.size());
        for (std::size_t i = 0; i < nouts.size(); ++i) {
            bool nonlin = (i + 1 < nouts.size());
            layers_.emplace_back(current_in, nouts[i], nonlin, seed + i * 10007ULL);
            current_in = nouts[i];
        }
    }

    std::vector<Value> operator()(const std::vector<Value>& x) const {
        std::vector<Value> current = x;
        for (const auto& layer : layers_) {
            current = layer(current);
        }
        return current;
    }

    std::vector<Value> parameters() const {
        std::vector<Value> params;
        for (const auto& layer : layers_) {
            std::vector<Value> lp = layer.parameters();
            params.insert(params.end(), lp.begin(), lp.end());
        }
        return params;
    }

    void zero_grad() const {
        ai::autograd_engine::zero_grad(parameters());
    }

private:
    std::vector<Layer> layers_;
};

}
