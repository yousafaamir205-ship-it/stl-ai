#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ai::optimizers {

using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

class Optimizer {
public:
    explicit Optimizer(double lr) : lr_(lr), step_count_(0) {
        if (lr_ < 0.0) {
            throw std::invalid_argument("Optimizer: lr must be >= 0");
        }
    }

    virtual ~Optimizer() = default;

    void bind(Vec& params, Vec& grads) {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Optimizer::bind: params and grads sizes must match");
        }
        bound_pairs_.push_back(BoundPair{&params, &grads});
    }

    void bind(Mat& params, Mat& grads) {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Optimizer::bind: matrix row counts must match");
        }
        for (std::size_t i = 0; i < params.size(); ++i) {
            bind(params[i], grads[i]);
        }
    }

    void clear_bindings() noexcept {
        bound_pairs_.clear();
    }

    void zero_grad() noexcept {
        for (auto& pair : bound_pairs_) {
            std::fill(pair.grads->begin(), pair.grads->end(), 0.0);
        }
    }

    static void zero_grad(Vec& grads) noexcept {
        std::fill(grads.begin(), grads.end(), 0.0);
    }

    static void zero_grad(Mat& grads) noexcept {
        for (auto& row : grads) {
            std::fill(row.begin(), row.end(), 0.0);
        }
    }

    void step() {
        if (bound_pairs_.empty()) {
            throw std::logic_error("Optimizer::step: no parameter/gradient pairs bound");
        }
        ++step_count_;
        for (auto& pair : bound_pairs_) {
            update_vec(*pair.params, *pair.grads, static_cast<const void*>(pair.params), step_count_);
        }
    }

    void step(Vec& params, const Vec& grads) {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Optimizer::step: params and grads sizes must match");
        }
        const void* key = static_cast<const void*>(&params);
        std::size_t& t = unbound_steps_[key];
        ++t;
        update_vec(params, grads, key, t);
    }

    void step(Mat& params, const Mat& grads) {
        if (params.size() != grads.size()) {
            throw std::invalid_argument("Optimizer::step: params and grads row counts must match");
        }
        const void* key = static_cast<const void*>(&params);
        std::size_t& t = unbound_steps_[key];
        ++t;
        for (std::size_t i = 0; i < params.size(); ++i) {
            if (params[i].size() != grads[i].size()) {
                throw std::invalid_argument("Optimizer::step: params and grads column counts must match");
            }
            update_vec(params[i], grads[i], static_cast<const void*>(&params[i]), t);
        }
    }

    virtual void reset() {
        step_count_ = 0;
        unbound_steps_.clear();
        clear_state();
    }

    void set_lr(double lr) {
        if (lr < 0.0) {
            throw std::invalid_argument("Optimizer::set_lr: lr must be >= 0");
        }
        lr_ = lr;
    }

    double lr() const noexcept { return lr_; }
    std::size_t step_count() const noexcept { return step_count_; }

protected:
    struct BoundPair {
        Vec* params;
        Vec* grads;
    };

    virtual void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t t) = 0;
    virtual void clear_state() = 0;

    double lr_;
    std::size_t step_count_;
    std::vector<BoundPair> bound_pairs_;
    std::unordered_map<const void*, std::size_t> unbound_steps_;
};

class SGD : public Optimizer {
public:
    explicit SGD(double lr = 0.01,
                 double momentum = 0.0,
                 double dampening = 0.0,
                 double weight_decay = 0.0,
                 bool nesterov = false)
        : Optimizer(lr),
          momentum_(momentum),
          dampening_(dampening),
          weight_decay_(weight_decay),
          nesterov_(nesterov) {
        if (momentum_ < 0.0) {
            throw std::invalid_argument("SGD: momentum must be >= 0");
        }
        if (weight_decay_ < 0.0) {
            throw std::invalid_argument("SGD: weight_decay must be >= 0");
        }
        if (nesterov_ && (momentum_ <= 0.0 || dampening_ != 0.0)) {
            throw std::invalid_argument("SGD: Nesterov momentum requires momentum > 0 and dampening == 0");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t t) override {
        Vec& buf = velocity_[key];
        const bool first = (buf.size() != params.size());
        if (first && momentum_ != 0.0) {
            buf.assign(params.size(), 0.0);
        }

        for (std::size_t i = 0; i < params.size(); ++i) {
            double g = grads[i];
            if (weight_decay_ != 0.0) {
                g += weight_decay_ * params[i];
            }
            if (momentum_ != 0.0) {
                if (first && t == 1) {
                    buf[i] = g;
                } else {
                    buf[i] = momentum_ * buf[i] + (1.0 - dampening_) * g;
                }
                if (nesterov_) {
                    g = g + momentum_ * buf[i];
                } else {
                    g = buf[i];
                }
            }
            params[i] -= lr_ * g;
        }
    }

    void clear_state() override {
        velocity_.clear();
    }

private:
    double momentum_;
    double dampening_;
    double weight_decay_;
    bool nesterov_;
    std::unordered_map<const void*, Vec> velocity_;
};

class AdaGrad : public Optimizer {
public:
    explicit AdaGrad(double lr = 0.01,
                     double lr_decay = 0.0,
                     double weight_decay = 0.0,
                     double eps = 1e-10)
        : Optimizer(lr), lr_decay_(lr_decay), weight_decay_(weight_decay), eps_(eps) {
        if (lr_decay_ < 0.0 || weight_decay_ < 0.0 || eps_ <= 0.0) {
            throw std::invalid_argument("AdaGrad: invalid hyperparameter");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t t) override {
        Vec& state_sum = sum_sq_[key];
        if (state_sum.size() != params.size()) {
            state_sum.assign(params.size(), 0.0);
        }
        const double clr = lr_ / (1.0 + static_cast<double>(t - 1) * lr_decay_);
        for (std::size_t i = 0; i < params.size(); ++i) {
            double g = grads[i];
            if (weight_decay_ != 0.0) {
                g += weight_decay_ * params[i];
            }
            state_sum[i] += g * g;
            params[i] -= clr * g / (std::sqrt(state_sum[i]) + eps_);
        }
    }

    void clear_state() override {
        sum_sq_.clear();
    }

private:
    double lr_decay_;
    double weight_decay_;
    double eps_;
    std::unordered_map<const void*, Vec> sum_sq_;
};

class RMSprop : public Optimizer {
public:
    explicit RMSprop(double lr = 0.01,
                     double alpha = 0.99,
                     double eps = 1e-8,
                     double weight_decay = 0.0,
                     double momentum = 0.0,
                     bool centered = false)
        : Optimizer(lr),
          alpha_(alpha),
          eps_(eps),
          weight_decay_(weight_decay),
          momentum_(momentum),
          centered_(centered) {
        if (alpha_ < 0.0 || alpha_ >= 1.0 || eps_ <= 0.0 || weight_decay_ < 0.0 || momentum_ < 0.0) {
            throw std::invalid_argument("RMSprop: invalid hyperparameter");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t) override {
        Vec& sq_avg = square_avg_[key];
        if (sq_avg.size() != params.size()) {
            sq_avg.assign(params.size(), 0.0);
        }
        Vec* g_avg_ptr = nullptr;
        if (centered_) {
            Vec& ga = grad_avg_[key];
            if (ga.size() != params.size()) {
                ga.assign(params.size(), 0.0);
            }
            g_avg_ptr = &ga;
        }
        Vec* mom_ptr = nullptr;
        if (momentum_ > 0.0) {
            Vec& mb = momentum_buf_[key];
            if (mb.size() != params.size()) {
                mb.assign(params.size(), 0.0);
            }
            mom_ptr = &mb;
        }

        for (std::size_t i = 0; i < params.size(); ++i) {
            double g = grads[i];
            if (weight_decay_ != 0.0) {
                g += weight_decay_ * params[i];
            }
            sq_avg[i] = alpha_ * sq_avg[i] + (1.0 - alpha_) * g * g;
            double avg = sq_avg[i];
            if (centered_) {
                (*g_avg_ptr)[i] = alpha_ * (*g_avg_ptr)[i] + (1.0 - alpha_) * g;
                avg = std::max(0.0, avg - (*g_avg_ptr)[i] * (*g_avg_ptr)[i]);
            }
            const double denom = std::sqrt(avg) + eps_;
            if (momentum_ > 0.0) {
                (*mom_ptr)[i] = momentum_ * (*mom_ptr)[i] + g / denom;
                params[i] -= lr_ * (*mom_ptr)[i];
            } else {
                params[i] -= lr_ * g / denom;
            }
        }
    }

    void clear_state() override {
        square_avg_.clear();
        grad_avg_.clear();
        momentum_buf_.clear();
    }

private:
    double alpha_;
    double eps_;
    double weight_decay_;
    double momentum_;
    bool centered_;
    std::unordered_map<const void*, Vec> square_avg_;
    std::unordered_map<const void*, Vec> grad_avg_;
    std::unordered_map<const void*, Vec> momentum_buf_;
};

class Adam : public Optimizer {
public:
    explicit Adam(double lr = 1e-3,
                  double beta1 = 0.9,
                  double beta2 = 0.999,
                  double eps = 1e-8,
                  double weight_decay = 0.0,
                  bool amsgrad = false)
        : Optimizer(lr),
          beta1_(beta1),
          beta2_(beta2),
          eps_(eps),
          weight_decay_(weight_decay),
          amsgrad_(amsgrad) {
        if (beta1_ < 0.0 || beta1_ >= 1.0 || beta2_ < 0.0 || beta2_ >= 1.0 || eps_ <= 0.0 || weight_decay_ < 0.0) {
            throw std::invalid_argument("Adam: invalid hyperparameter");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t t) override {
        Vec& m = m_[key];
        Vec& v = v_[key];
        if (m.size() != params.size()) {
            m.assign(params.size(), 0.0);
            v.assign(params.size(), 0.0);
        }
        Vec* v_max_ptr = nullptr;
        if (amsgrad_) {
            Vec& vmax = v_max_[key];
            if (vmax.size() != params.size()) {
                vmax.assign(params.size(), 0.0);
            }
            v_max_ptr = &vmax;
        }

        const double bias_corr1 = 1.0 - std::pow(beta1_, static_cast<double>(t));
        const double bias_corr2 = 1.0 - std::pow(beta2_, static_cast<double>(t));

        for (std::size_t i = 0; i < params.size(); ++i) {
            double g = grads[i];
            if (weight_decay_ != 0.0) {
                g += weight_decay_ * params[i];
            }
            m[i] = beta1_ * m[i] + (1.0 - beta1_) * g;
            v[i] = beta2_ * v[i] + (1.0 - beta2_) * g * g;

            const double m_hat = m[i] / bias_corr1;
            const double v_hat = v[i] / bias_corr2;
            double denom_v = v_hat;
            if (amsgrad_) {
                (*v_max_ptr)[i] = std::max((*v_max_ptr)[i], v_hat);
                denom_v = (*v_max_ptr)[i];
            }
            params[i] -= lr_ * m_hat / (std::sqrt(denom_v) + eps_);
        }
    }

    void clear_state() override {
        m_.clear();
        v_.clear();
        v_max_.clear();
    }

private:
    double beta1_;
    double beta2_;
    double eps_;
    double weight_decay_;
    bool amsgrad_;
    std::unordered_map<const void*, Vec> m_;
    std::unordered_map<const void*, Vec> v_;
    std::unordered_map<const void*, Vec> v_max_;
};

class AdamW : public Optimizer {
public:
    explicit AdamW(double lr = 1e-3,
                   double beta1 = 0.9,
                   double beta2 = 0.999,
                   double eps = 1e-8,
                   double weight_decay = 1e-2,
                   bool amsgrad = false)
        : Optimizer(lr),
          beta1_(beta1),
          beta2_(beta2),
          eps_(eps),
          weight_decay_(weight_decay),
          amsgrad_(amsgrad) {
        if (beta1_ < 0.0 || beta1_ >= 1.0 || beta2_ < 0.0 || beta2_ >= 1.0 || eps_ <= 0.0 || weight_decay_ < 0.0) {
            throw std::invalid_argument("AdamW: invalid hyperparameter");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t t) override {
        Vec& m = m_[key];
        Vec& v = v_[key];
        if (m.size() != params.size()) {
            m.assign(params.size(), 0.0);
            v.assign(params.size(), 0.0);
        }
        Vec* v_max_ptr = nullptr;
        if (amsgrad_) {
            Vec& vmax = v_max_[key];
            if (vmax.size() != params.size()) {
                vmax.assign(params.size(), 0.0);
            }
            v_max_ptr = &vmax;
        }

        const double bias_corr1 = 1.0 - std::pow(beta1_, static_cast<double>(t));
        const double bias_corr2 = 1.0 - std::pow(beta2_, static_cast<double>(t));
        const double decay_factor = 1.0 - lr_ * weight_decay_;

        for (std::size_t i = 0; i < params.size(); ++i) {
            if (weight_decay_ != 0.0) {
                params[i] *= decay_factor;
            }
            const double g = grads[i];
            m[i] = beta1_ * m[i] + (1.0 - beta1_) * g;
            v[i] = beta2_ * v[i] + (1.0 - beta2_) * g * g;

            const double m_hat = m[i] / bias_corr1;
            const double v_hat = v[i] / bias_corr2;
            double denom_v = v_hat;
            if (amsgrad_) {
                (*v_max_ptr)[i] = std::max((*v_max_ptr)[i], v_hat);
                denom_v = (*v_max_ptr)[i];
            }
            params[i] -= lr_ * m_hat / (std::sqrt(denom_v) + eps_);
        }
    }

    void clear_state() override {
        m_.clear();
        v_.clear();
        v_max_.clear();
    }

private:
    double beta1_;
    double beta2_;
    double eps_;
    double weight_decay_;
    bool amsgrad_;
    std::unordered_map<const void*, Vec> m_;
    std::unordered_map<const void*, Vec> v_;
    std::unordered_map<const void*, Vec> v_max_;
};

class Lion : public Optimizer {
public:
    explicit Lion(double lr = 1e-4,
                  double beta1 = 0.9,
                  double beta2 = 0.99,
                  double weight_decay = 0.0)
        : Optimizer(lr),
          beta1_(beta1),
          beta2_(beta2),
          weight_decay_(weight_decay) {
        if (beta1_ < 0.0 || beta1_ >= 1.0 || beta2_ < 0.0 || beta2_ >= 1.0 || weight_decay_ < 0.0) {
            throw std::invalid_argument("Lion: invalid hyperparameter");
        }
    }

protected:
    void update_vec(Vec& params, const Vec& grads, const void* key, std::size_t) override {
        Vec& m = m_[key];
        if (m.size() != params.size()) {
            m.assign(params.size(), 0.0);
        }
        const double decay_factor = 1.0 - lr_ * weight_decay_;

        for (std::size_t i = 0; i < params.size(); ++i) {
            if (weight_decay_ != 0.0) {
                params[i] *= decay_factor;
            }
            const double g = grads[i];
            const double interp = beta1_ * m[i] + (1.0 - beta1_) * g;
            const double sgn = (interp > 0.0) ? 1.0 : ((interp < 0.0) ? -1.0 : 0.0);
            params[i] -= lr_ * sgn;
            m[i] = beta2_ * m[i] + (1.0 - beta2_) * g;
        }
    }

    void clear_state() override {
        m_.clear();
    }

private:
    double beta1_;
    double beta2_;
    double weight_decay_;
    std::unordered_map<const void*, Vec> m_;
};

}
