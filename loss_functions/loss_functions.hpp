#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace ai::loss_functions {

struct LossResult {
    double loss;
    std::vector<double> grad;
};

enum class Reduction {
    Mean,
    Sum
};

inline void validate_shapes(const std::vector<double>& pred, const std::vector<double>& target) {
    if (pred.empty()) {
        throw std::invalid_argument("Predictions must not be empty");
    }
    if (pred.size() != target.size()) {
        throw std::invalid_argument("Prediction and target sizes must match");
    }
}

class MSELoss {
public:
    explicit MSELoss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    LossResult compute(const std::vector<double>& pred, const std::vector<double>& target) const {
        validate_shapes(pred, target);
        const std::size_t n = pred.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double diff = pred[i] - target[i];
            sum += diff * diff;
            grad[i] = 2.0 * diff * scale;
        }
        return {sum * scale, std::move(grad)};
    }

private:
    Reduction reduction_;
};

class MAELoss {
public:
    explicit MAELoss(Reduction reduction = Reduction::Mean) : reduction_(reduction) {}

    LossResult compute(const std::vector<double>& pred, const std::vector<double>& target) const {
        validate_shapes(pred, target);
        const std::size_t n = pred.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double diff = pred[i] - target[i];
            sum += std::abs(diff);
            if (diff > 0.0) {
                grad[i] = scale;
            } else if (diff < 0.0) {
                grad[i] = -scale;
            } else {
                grad[i] = 0.0;
            }
        }
        return {sum * scale, std::move(grad)};
    }

private:
    Reduction reduction_;
};

class HuberLoss {
public:
    explicit HuberLoss(double delta = 1.0, Reduction reduction = Reduction::Mean)
        : delta_(delta), reduction_(reduction) {
        if (delta_ <= 0.0) {
            throw std::invalid_argument("Huber delta must be positive");
        }
    }

    LossResult compute(const std::vector<double>& pred, const std::vector<double>& target) const {
        validate_shapes(pred, target);
        const std::size_t n = pred.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double diff = pred[i] - target[i];
            const double abs_diff = std::abs(diff);
            if (abs_diff <= delta_) {
                sum += 0.5 * diff * diff;
                grad[i] = diff * scale;
            } else {
                sum += delta_ * (abs_diff - 0.5 * delta_);
                grad[i] = (diff > 0.0 ? delta_ : -delta_) * scale;
            }
        }
        return {sum * scale, std::move(grad)};
    }

private:
    double delta_;
    Reduction reduction_;
};

class BinaryCrossEntropy {
public:
    explicit BinaryCrossEntropy(double eps = 1e-12, Reduction reduction = Reduction::Mean)
        : eps_(eps), reduction_(reduction) {
        if (eps_ <= 0.0 || eps_ >= 0.5) {
            throw std::invalid_argument("eps must be in (0, 0.5)");
        }
    }

    LossResult compute(const std::vector<double>& probs, const std::vector<double>& target) const {
        validate_shapes(probs, target);
        const std::size_t n = probs.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double p = std::clamp(probs[i], eps_, 1.0 - eps_);
            const double y = target[i];
            sum -= y * std::log(p) + (1.0 - y) * std::log(1.0 - p);
            grad[i] = (-(y / p) + ((1.0 - y) / (1.0 - p))) * scale;
        }
        return {sum * scale, std::move(grad)};
    }

    LossResult compute_with_logits(const std::vector<double>& logits, const std::vector<double>& target) const {
        validate_shapes(logits, target);
        const std::size_t n = logits.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double z = logits[i];
            const double y = target[i];
            const double max_val = std::max(0.0, z);
            sum += max_val - z * y + std::log(std::exp(-max_val) + std::exp(z - max_val));
            const double sig = (z >= 0.0)
                ? (1.0 / (1.0 + std::exp(-z)))
                : (std::exp(z) / (1.0 + std::exp(z)));
            grad[i] = (sig - y) * scale;
        }
        return {sum * scale, std::move(grad)};
    }

private:
    double eps_;
    Reduction reduction_;
};

class CategoricalCrossEntropy {
public:
    explicit CategoricalCrossEntropy(double eps = 1e-12, Reduction reduction = Reduction::Mean)
        : eps_(eps), reduction_(reduction) {}

    LossResult compute_with_logits(const std::vector<double>& logits,
                                   std::size_t batch_size,
                                   std::size_t num_classes,
                                   const std::vector<std::size_t>& targets) const {
        if (batch_size == 0 || num_classes == 0) {
            throw std::invalid_argument("batch_size and num_classes must be positive");
        }
        if (logits.size() != batch_size * num_classes || targets.size() != batch_size) {
            throw std::invalid_argument("Invalid logits or targets size");
        }
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(batch_size)) : 1.0;
        double total_loss = 0.0;
        std::vector<double> grad(logits.size(), 0.0);
        for (std::size_t b = 0; b < batch_size; ++b) {
            const std::size_t offset = b * num_classes;
            const std::size_t cls = targets[b];
            if (cls >= num_classes) {
                throw std::invalid_argument("Target class index out of range");
            }
            double max_logit = logits[offset];
            for (std::size_t c = 1; c < num_classes; ++c) {
                max_logit = std::max(max_logit, logits[offset + c]);
            }
            double sum_exp = 0.0;
            for (std::size_t c = 0; c < num_classes; ++c) {
                const double e = std::exp(logits[offset + c] - max_logit);
                grad[offset + c] = e;
                sum_exp += e;
            }
            for (std::size_t c = 0; c < num_classes; ++c) {
                const double prob = grad[offset + c] / sum_exp;
                grad[offset + c] = (prob - (c == cls ? 1.0 : 0.0)) * scale;
                if (c == cls) {
                    total_loss -= std::log(std::max(prob, eps_));
                }
            }
        }
        return {total_loss * scale, std::move(grad)};
    }

    LossResult compute_with_probs(const std::vector<double>& probs, const std::vector<double>& target_one_hot) const {
        validate_shapes(probs, target_one_hot);
        const std::size_t n = probs.size();
        double sum = 0.0;
        std::vector<double> grad(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double p = std::max(probs[i], eps_);
            sum -= target_one_hot[i] * std::log(p);
            grad[i] = -target_one_hot[i] / p;
        }
        return {sum, std::move(grad)};
    }

private:
    double eps_;
    Reduction reduction_;
};

class KLDivergence {
public:
    explicit KLDivergence(double eps = 1e-12, Reduction reduction = Reduction::Sum)
        : eps_(eps), reduction_(reduction) {}

    LossResult compute(const std::vector<double>& pred_probs, const std::vector<double>& target_probs) const {
        validate_shapes(pred_probs, target_probs);
        const std::size_t n = pred_probs.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double q = std::max(pred_probs[i], eps_);
            const double p = target_probs[i];
            if (p > 0.0) {
                sum += p * std::log(std::max(p, eps_) / q);
                grad[i] = -(p / q) * scale;
            }
        }
        return {sum * scale, std::move(grad)};
    }

private:
    double eps_;
    Reduction reduction_;
};

class HingeLoss {
public:
    explicit HingeLoss(double margin = 1.0, Reduction reduction = Reduction::Mean)
        : margin_(margin), reduction_(reduction) {}

    LossResult compute(const std::vector<double>& scores, const std::vector<double>& labels_pm1) const {
        validate_shapes(scores, labels_pm1);
        const std::size_t n = scores.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double y = labels_pm1[i];
            const double v = margin_ - y * scores[i];
            if (v > 0.0) {
                sum += v;
                grad[i] = -y * scale;
            }
        }
        return {sum * scale, std::move(grad)};
    }

private:
    double margin_;
    Reduction reduction_;
};

class FocalLoss {
public:
    FocalLoss(double alpha = 0.25, double gamma = 2.0, double eps = 1e-12, Reduction reduction = Reduction::Mean)
        : alpha_(alpha), gamma_(gamma), eps_(eps), reduction_(reduction) {
        if (gamma_ < 0.0) {
            throw std::invalid_argument("gamma must be non-negative");
        }
    }

    LossResult compute_with_logits(const std::vector<double>& logits, const std::vector<double>& target) const {
        validate_shapes(logits, target);
        const std::size_t n = logits.size();
        const double scale = (reduction_ == Reduction::Mean) ? (1.0 / static_cast<double>(n)) : 1.0;
        double sum = 0.0;
        std::vector<double> grad(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double z = logits[i];
            const double y = target[i];
            const double p = (z >= 0.0)
                ? (1.0 / (1.0 + std::exp(-z)))
                : (std::exp(z) / (1.0 + std::exp(z)));
            const double p_c = std::clamp(p, eps_, 1.0 - eps_);
            const double pt = y * p_c + (1.0 - y) * (1.0 - p_c);
            const double alpha_t = y * alpha_ + (1.0 - y) * (1.0 - alpha_);
            const double mod = std::pow(1.0 - pt, gamma_);
            const double log_pt = std::log(pt);
            sum += -alpha_t * mod * log_pt;
            const double dloss_dpt = -alpha_t * (mod / pt - gamma_ * std::pow(1.0 - pt, std::max(0.0, gamma_ - 1.0)) * log_pt);
            const double dpt_dz = (2.0 * y - 1.0) * p_c * (1.0 - p_c);
            grad[i] = dloss_dpt * dpt_dz * scale;
        }
        return {sum * scale, std::move(grad)};
    }

private:
    double alpha_;
    double gamma_;
    double eps_;
    Reduction reduction_;
};

}
