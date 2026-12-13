#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ai::lr_schedulers {

class LRScheduler {
public:
    explicit LRScheduler(double base_lr)
        : base_lr_(base_lr), current_lr_(base_lr), last_epoch_(0) {
        if (base_lr_ < 0.0) {
            throw std::invalid_argument("LRScheduler: base_lr must be >= 0");
        }
    }

    virtual ~LRScheduler() = default;

    double step() {
        ++last_epoch_;
        current_lr_ = compute_lr(last_epoch_);
        return current_lr_;
    }

    virtual void reset() {
        last_epoch_ = 0;
        current_lr_ = compute_lr(0);
    }

    double get_lr() const noexcept { return current_lr_; }
    double base_lr() const noexcept { return base_lr_; }
    std::size_t last_epoch() const noexcept { return last_epoch_; }

protected:
    virtual double compute_lr(std::size_t epoch) const = 0;

    double base_lr_;
    double current_lr_;
    std::size_t last_epoch_;
};

class StepLR : public LRScheduler {
public:
    StepLR(double base_lr, std::size_t step_size, double gamma = 0.1)
        : LRScheduler(base_lr), step_size_(step_size), gamma_(gamma) {
        if (step_size_ == 0) {
            throw std::invalid_argument("StepLR: step_size must be > 0");
        }
        if (gamma_ < 0.0) {
            throw std::invalid_argument("StepLR: gamma must be >= 0");
        }
        current_lr_ = compute_lr(0);
    }

    std::size_t step_size() const noexcept { return step_size_; }
    double gamma() const noexcept { return gamma_; }

protected:
    double compute_lr(std::size_t epoch) const override {
        const std::size_t decays = epoch / step_size_;
        return base_lr_ * std::pow(gamma_, static_cast<double>(decays));
    }

private:
    std::size_t step_size_;
    double gamma_;
};

class MultiStepLR : public LRScheduler {
public:
    MultiStepLR(double base_lr, std::vector<std::size_t> milestones, double gamma = 0.1)
        : LRScheduler(base_lr), milestones_(std::move(milestones)), gamma_(gamma) {
        if (gamma_ < 0.0) {
            throw std::invalid_argument("MultiStepLR: gamma must be >= 0");
        }
        std::sort(milestones_.begin(), milestones_.end());
        current_lr_ = compute_lr(0);
    }

    const std::vector<std::size_t>& milestones() const noexcept { return milestones_; }
    double gamma() const noexcept { return gamma_; }

protected:
    double compute_lr(std::size_t epoch) const override {
        auto it = std::upper_bound(milestones_.begin(), milestones_.end(), epoch);
        const auto count = static_cast<double>(std::distance(milestones_.begin(), it));
        return base_lr_ * std::pow(gamma_, count);
    }

private:
    std::vector<std::size_t> milestones_;
    double gamma_;
};

class ExponentialLR : public LRScheduler {
public:
    ExponentialLR(double base_lr, double gamma)
        : LRScheduler(base_lr), gamma_(gamma) {
        if (gamma_ < 0.0) {
            throw std::invalid_argument("ExponentialLR: gamma must be >= 0");
        }
        current_lr_ = compute_lr(0);
    }

    double gamma() const noexcept { return gamma_; }

protected:
    double compute_lr(std::size_t epoch) const override {
        return base_lr_ * std::pow(gamma_, static_cast<double>(epoch));
    }

private:
    double gamma_;
};

class CosineAnnealingLR : public LRScheduler {
public:
    CosineAnnealingLR(double base_lr, std::size_t t_max, double eta_min = 0.0)
        : LRScheduler(base_lr), t_max_(t_max), eta_min_(eta_min) {
        if (t_max_ == 0) {
            throw std::invalid_argument("CosineAnnealingLR: t_max must be > 0");
        }
        if (eta_min_ < 0.0) {
            throw std::invalid_argument("CosineAnnealingLR: eta_min must be >= 0");
        }
        current_lr_ = compute_lr(0);
    }

    std::size_t t_max() const noexcept { return t_max_; }
    double eta_min() const noexcept { return eta_min_; }

protected:
    double compute_lr(std::size_t epoch) const override {
        constexpr double pi = 3.14159265358979323846;
        const double ratio = static_cast<double>(epoch) / static_cast<double>(t_max_);
        return eta_min_ + 0.5 * (base_lr_ - eta_min_) * (1.0 + std::cos(pi * ratio));
    }

private:
    std::size_t t_max_;
    double eta_min_;
};

class LinearWarmupCosineLR : public LRScheduler {
public:
    LinearWarmupCosineLR(double base_lr,
                         std::size_t warmup_steps,
                         std::size_t total_steps,
                         double start_lr = 0.0,
                         double min_lr = 0.0)
        : LRScheduler(base_lr),
          warmup_steps_(warmup_steps),
          total_steps_(total_steps),
          start_lr_(start_lr),
          min_lr_(min_lr) {
        if (total_steps_ == 0) {
            throw std::invalid_argument("LinearWarmupCosineLR: total_steps must be > 0");
        }
        if (warmup_steps_ > total_steps_) {
            throw std::invalid_argument("LinearWarmupCosineLR: warmup_steps cannot exceed total_steps");
        }
        if (start_lr_ < 0.0 || min_lr_ < 0.0) {
            throw std::invalid_argument("LinearWarmupCosineLR: learning rates must be >= 0");
        }
        current_lr_ = compute_lr(0);
    }

    std::size_t warmup_steps() const noexcept { return warmup_steps_; }
    std::size_t total_steps() const noexcept { return total_steps_; }
    double start_lr() const noexcept { return start_lr_; }
    double min_lr() const noexcept { return min_lr_; }

protected:
    double compute_lr(std::size_t step_idx) const override {
        constexpr double pi = 3.14159265358979323846;
        if (warmup_steps_ > 0 && step_idx < warmup_steps_) {
            const double alpha = static_cast<double>(step_idx) / static_cast<double>(warmup_steps_);
            return start_lr_ + (base_lr_ - start_lr_) * alpha;
        }
        if (step_idx >= total_steps_) {
            return min_lr_;
        }
        const std::size_t decay_steps = total_steps_ - warmup_steps_;
        if (decay_steps == 0) {
            return min_lr_;
        }
        const double progress = static_cast<double>(step_idx - warmup_steps_) / static_cast<double>(decay_steps);
        return min_lr_ + 0.5 * (base_lr_ - min_lr_) * (1.0 + std::cos(pi * progress));
    }

private:
    std::size_t warmup_steps_;
    std::size_t total_steps_;
    double start_lr_;
    double min_lr_;
};

class ReduceLROnPlateau {
public:
    enum class Mode {
        Min,
        Max
    };

    explicit ReduceLROnPlateau(double base_lr,
                               Mode mode = Mode::Min,
                               double factor = 0.1,
                               std::size_t patience = 10,
                               double threshold = 1e-4,
                               bool relative_threshold = true,
                               std::size_t cooldown = 0,
                               double min_lr = 0.0)
        : base_lr_(base_lr),
          current_lr_(base_lr),
          mode_(mode),
          factor_(factor),
          patience_(patience),
          threshold_(threshold),
          relative_threshold_(relative_threshold),
          cooldown_(cooldown),
          min_lr_(min_lr),
          best_(mode == Mode::Min ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity()),
          num_bad_epochs_(0),
          cooldown_counter_(0),
          has_best_(false) {
        if (base_lr_ < 0.0 || min_lr_ < 0.0) {
            throw std::invalid_argument("ReduceLROnPlateau: learning rates must be >= 0");
        }
        if (factor_ <= 0.0 || factor_ >= 1.0) {
            throw std::invalid_argument("ReduceLROnPlateau: factor must be in (0, 1)");
        }
        if (threshold_ < 0.0) {
            throw std::invalid_argument("ReduceLROnPlateau: threshold must be >= 0");
        }
    }

    double step(double metric) {
        if (std::isnan(metric)) {
            throw std::invalid_argument("ReduceLROnPlateau::step: metric cannot be NaN");
        }

        if (!has_best_ || is_better(metric, best_)) {
            best_ = metric;
            has_best_ = true;
            num_bad_epochs_ = 0;
        } else {
            ++num_bad_epochs_;
        }

        if (cooldown_counter_ > 0) {
            --cooldown_counter_;
            num_bad_epochs_ = 0;
        }

        if (num_bad_epochs_ > patience_) {
            current_lr_ = std::max(min_lr_, current_lr_ * factor_);
            cooldown_counter_ = cooldown_;
            num_bad_epochs_ = 0;
        }
        return current_lr_;
    }

    void reset() noexcept {
        current_lr_ = base_lr_;
        best_ = (mode_ == Mode::Min) ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
        num_bad_epochs_ = 0;
        cooldown_counter_ = 0;
        has_best_ = false;
    }

    double get_lr() const noexcept { return current_lr_; }
    double best() const noexcept { return best_; }
    std::size_t num_bad_epochs() const noexcept { return num_bad_epochs_; }
    std::size_t cooldown_counter() const noexcept { return cooldown_counter_; }

private:
    bool is_better(double current, double best) const noexcept {
        if (mode_ == Mode::Min) {
            if (relative_threshold_) {
                return current < best * (1.0 - threshold_);
            }
            return current < best - threshold_;
        }
        if (relative_threshold_) {
            return current > best * (1.0 + threshold_);
        }
        return current > best + threshold_;
    }

    double base_lr_;
    double current_lr_;
    Mode mode_;
    double factor_;
    std::size_t patience_;
    double threshold_;
    bool relative_threshold_;
    std::size_t cooldown_;
    double min_lr_;

    double best_;
    std::size_t num_bad_epochs_;
    std::size_t cooldown_counter_;
    bool has_best_;
};

}
