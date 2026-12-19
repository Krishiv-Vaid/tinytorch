#pragma once
// Optimizers, gradient clipping and learning-rate schedules.
// Updates run in place on the parameter storage under NoGradGuard; optimizer
// state is allocated outside any ArenaScope so it survives across steps.

#include <cstdint>
#include <vector>

#include "tinytorch/tensor.h"

namespace tt::optim {

class Optimizer {
public:
    Optimizer(std::vector<Tensor> params, double lr);
    virtual ~Optimizer() = default;
    virtual void step() = 0;
    // Drops every parameter's gradient (the next backward allocates fresh ones).
    void zero_grad();
    double lr() const { return lr_; }
    void set_lr(double lr) { lr_ = lr; }
    const std::vector<Tensor>& params() const { return params_; }
    int64_t steps() const { return steps_; }

protected:
    std::vector<Tensor> params_;
    double lr_;
    int64_t steps_ = 0;
};

struct SGDOptions {
    double lr = 0.01;
    double momentum = 0.0;
    double dampening = 0.0;
    double weight_decay = 0.0;  // L2 penalty added to the gradient
    bool nesterov = false;
};

class SGD : public Optimizer {
public:
    SGD(std::vector<Tensor> params, SGDOptions opt);
    void step() override;

private:
    SGDOptions opt_;
    std::vector<Tensor> velocity_;
};

struct AdamOptions {
    double lr = 1e-3;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double weight_decay = 0.0;  // Adam: L2 added to the gradient; AdamW: decoupled
    bool amsgrad = false;
};

class Adam : public Optimizer {
public:
    Adam(std::vector<Tensor> params, AdamOptions opt);
    void step() override;

protected:
    Adam(std::vector<Tensor> params, AdamOptions opt, bool decoupled);

private:
    AdamOptions opt_;
    bool decoupled_;
    std::vector<Tensor> m_, v_, vmax_;
};

// Adam with decoupled weight decay (Loshchilov & Hutter), default decay 0.01.
class AdamW : public Adam {
public:
    AdamW(std::vector<Tensor> params, AdamOptions opt = {.weight_decay = 0.01});
};

// Scales all gradients so their global L2 norm is at most max_norm; returns
// the norm before clipping.
double clip_grad_norm(const std::vector<Tensor>& params, double max_norm);

// ---------------------------------------------------------------- schedules

class LRScheduler {
public:
    explicit LRScheduler(Optimizer& opt) : opt_(opt), base_lr_(opt.lr()) {}
    virtual ~LRScheduler() = default;
    // Call once per epoch (or per step, consistently).
    void step() {
        ++epoch_;
        opt_.set_lr(lr_at(epoch_));
    }
    int64_t epoch() const { return epoch_; }

protected:
    virtual double lr_at(int64_t epoch) const = 0;
    Optimizer& opt_;
    double base_lr_;
    int64_t epoch_ = 0;
};

class StepLR : public LRScheduler {
public:
    StepLR(Optimizer& opt, int64_t step_size, double gamma = 0.1) : LRScheduler(opt), step_(step_size), gamma_(gamma) {}

protected:
    double lr_at(int64_t e) const override;

private:
    int64_t step_;
    double gamma_;
};

// Linear warmup for `warmup` epochs, then cosine decay to eta_min at t_max.
class CosineLR : public LRScheduler {
public:
    CosineLR(Optimizer& opt, int64_t t_max, double eta_min = 0.0, int64_t warmup = 0)
        : LRScheduler(opt), t_max_(t_max), eta_min_(eta_min), warmup_(warmup) {
        if (warmup_ > 0) opt.set_lr(lr_at(0));
    }

protected:
    double lr_at(int64_t e) const override;

private:
    int64_t t_max_;
    double eta_min_;
    int64_t warmup_;
};

}  // namespace tt::optim
