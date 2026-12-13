#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ai::activation_functions {

namespace detail {

inline double stable_sigmoid(double x) {
    if (x >= 0.0) {
        double z = std::exp(-x);
        return 1.0 / (1.0 + z);
    }
    double z = std::exp(x);
    return z / (1.0 + z);
}

inline double stable_softplus(double x, double beta = 1.0, double threshold = 20.0) {
    if (beta <= 0.0) {
        throw std::invalid_argument("Softplus beta must be positive");
    }
    double bx = beta * x;
    if (bx > threshold) {
        return x;
    }
    if (bx < -threshold) {
        return std::exp(bx) / beta;
    }
    return std::log1p(std::exp(bx)) / beta;
}

template <typename Fn>
std::vector<double> apply_unary(const std::vector<double>& x, Fn fn) {
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = fn(x[i]);
    }
    return out;
}

template <typename Fn>
std::vector<std::vector<double>> apply_unary_2d(const std::vector<std::vector<double>>& x, Fn fn) {
    std::vector<std::vector<double>> out(x.size());
    for (std::size_t r = 0; r < x.size(); ++r) {
        out[r] = apply_unary(x[r], fn);
    }
    return out;
}

template <typename Fn>
std::vector<double> apply_binary(
    const std::vector<double>& a,
    const std::vector<double>& b,
    Fn fn) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Input and gradient vector sizes must match");
    }
    std::vector<double> out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = fn(a[i], b[i]);
    }
    return out;
}

template <typename Fn>
std::vector<std::vector<double>> apply_binary_2d(
    const std::vector<std::vector<double>>& a,
    const std::vector<std::vector<double>>& b,
    Fn fn) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Input and gradient matrix row counts must match");
    }
    std::vector<std::vector<double>> out(a.size());
    for (std::size_t r = 0; r < a.size(); ++r) {
        out[r] = apply_binary(a[r], b[r], fn);
    }
    return out;
}

}

struct Sigmoid {
    double forward(double x) const {
        return detail::stable_sigmoid(x);
    }
    double backward(double x, double grad_output = 1.0) const {
        double s = forward(x);
        return grad_output * s * (1.0 - s);
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct Tanh {
    double forward(double x) const {
        return std::tanh(x);
    }
    double backward(double x, double grad_output = 1.0) const {
        double t = std::tanh(x);
        return grad_output * (1.0 - t * t);
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct ReLU {
    double forward(double x) const {
        return x > 0.0 ? x : 0.0;
    }
    double backward(double x, double grad_output = 1.0) const {
        return x > 0.0 ? grad_output : 0.0;
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct LeakyReLU {
    double alpha = 0.01;

    explicit LeakyReLU(double negative_slope = 0.01) : alpha(negative_slope) {}

    double forward(double x) const {
        return x > 0.0 ? x : alpha * x;
    }
    double backward(double x, double grad_output = 1.0) const {
        return grad_output * (x > 0.0 ? 1.0 : alpha);
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct ELU {
    double alpha = 1.0;

    explicit ELU(double alpha_val = 1.0) : alpha(alpha_val) {}

    double forward(double x) const {
        return x > 0.0 ? x : alpha * std::expm1(x);
    }
    double backward(double x, double grad_output = 1.0) const {
        return grad_output * (x > 0.0 ? 1.0 : alpha * std::exp(x));
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct GELU {
    static constexpr double kSqrt2OverPi = 0.79788456080286535588;
    static constexpr double kCoeff = 0.044715;

    double forward(double x) const {
        double x3 = x * x * x;
        double u = kSqrt2OverPi * (x + kCoeff * x3);
        return 0.5 * x * (1.0 + std::tanh(u));
    }
    double backward(double x, double grad_output = 1.0) const {
        double x2 = x * x;
        double u = kSqrt2OverPi * (x + kCoeff * x * x2);
        double t = std::tanh(u);
        double sech2 = 1.0 - t * t;
        double du_dx = kSqrt2OverPi * (1.0 + 3.0 * kCoeff * x2);
        double deriv = 0.5 * (1.0 + t) + 0.5 * x * sech2 * du_dx;
        return grad_output * deriv;
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct SiLU {
    double forward(double x) const {
        return x * detail::stable_sigmoid(x);
    }
    double backward(double x, double grad_output = 1.0) const {
        double s = detail::stable_sigmoid(x);
        double deriv = s + x * s * (1.0 - s);
        return grad_output * deriv;
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

using Swish = SiLU;

struct Mish {
    double forward(double x) const {
        double sp = detail::stable_softplus(x);
        return x * std::tanh(sp);
    }
    double backward(double x, double grad_output = 1.0) const {
        double sp = detail::stable_softplus(x);
        double t = std::tanh(sp);
        double sech2 = 1.0 - t * t;
        double sig = detail::stable_sigmoid(x);
        double deriv = t + x * sech2 * sig;
        return grad_output * deriv;
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct Softplus {
    double beta = 1.0;
    double threshold = 20.0;

    explicit Softplus(double beta_val = 1.0, double threshold_val = 20.0)
        : beta(beta_val), threshold(threshold_val) {
        if (beta <= 0.0) {
            throw std::invalid_argument("Softplus beta must be positive");
        }
    }

    double forward(double x) const {
        return detail::stable_softplus(x, beta, threshold);
    }
    double backward(double x, double grad_output = 1.0) const {
        return grad_output * detail::stable_sigmoid(beta * x);
    }
    std::vector<double> forward(const std::vector<double>& x) const {
        return detail::apply_unary(x, [this](double v) { return forward(v); });
    }
    std::vector<double> backward(const std::vector<double>& x, const std::vector<double>& grad_output) const {
        return detail::apply_binary(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        return detail::apply_unary_2d(x, [this](double v) { return forward(v); });
    }
    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& x,
        const std::vector<std::vector<double>>& grad_output) const {
        return detail::apply_binary_2d(x, grad_output, [this](double v, double g) { return backward(v, g); });
    }
    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

struct Softmax {
    std::vector<double> forward(const std::vector<double>& x) const {
        if (x.empty()) {
            throw std::invalid_argument("Softmax input vector must be non-empty");
        }
        double max_val = *std::max_element(x.begin(), x.end());
        std::vector<double> probs(x.size());
        double sum_exp = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            probs[i] = std::exp(x[i] - max_val);
            sum_exp += probs[i];
        }
        double inv_sum = 1.0 / std::max(sum_exp, 1e-15);
        for (double& p : probs) {
            p *= inv_sum;
        }
        return probs;
    }

    std::vector<double> backward(
        const std::vector<double>& softmax_output,
        const std::vector<double>& grad_output) const {
        if (softmax_output.size() != grad_output.size() || softmax_output.empty()) {
            throw std::invalid_argument("Softmax output and gradient sizes must match and be non-empty");
        }
        double dot = 0.0;
        for (std::size_t i = 0; i < softmax_output.size(); ++i) {
            dot += softmax_output[i] * grad_output[i];
        }
        std::vector<double> grad_in(softmax_output.size());
        for (std::size_t i = 0; i < softmax_output.size(); ++i) {
            grad_in[i] = softmax_output[i] * (grad_output[i] - dot);
        }
        return grad_in;
    }

    std::vector<double> backward_from_logits(
        const std::vector<double>& logits,
        const std::vector<double>& grad_output) const {
        return backward(forward(logits), grad_output);
    }

    std::vector<std::vector<double>> forward(const std::vector<std::vector<double>>& x) const {
        if (x.empty()) {
            throw std::invalid_argument("Softmax 2D input must be non-empty");
        }
        std::vector<std::vector<double>> out(x.size());
        for (std::size_t r = 0; r < x.size(); ++r) {
            out[r] = forward(x[r]);
        }
        return out;
    }

    std::vector<std::vector<double>> backward(
        const std::vector<std::vector<double>>& softmax_output,
        const std::vector<std::vector<double>>& grad_output) const {
        if (softmax_output.size() != grad_output.size() || softmax_output.empty()) {
            throw std::invalid_argument("Softmax 2D output and gradient row counts must match");
        }
        std::vector<std::vector<double>> grad_in(softmax_output.size());
        for (std::size_t r = 0; r < softmax_output.size(); ++r) {
            grad_in[r] = backward(softmax_output[r], grad_output[r]);
        }
        return grad_in;
    }

    template <typename T>
    auto operator()(const T& x) const { return forward(x); }
};

}
