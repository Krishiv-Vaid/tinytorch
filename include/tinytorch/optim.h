#pragma once
// Optimizers, gradient clipping and learning-rate schedules.
// Updates run in place on the parameter storage under NoGradGuard; optimizer
// state is allocated outside any ArenaScope so it survives across steps.

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tinytorch/nn.h"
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

    // Per-parameter settings: `group` uses lr() * lr_scale and, if given, its own
    // weight decay. Being a factor, lr_scale composes with every schedule. Parameters
    // not mentioned keep the optimizer's settings. This is configuration, like the
    // options: checkpoints do not contain it.
    void configure(const std::vector<Tensor>& group, double lr_scale, std::optional<double> weight_decay = std::nullopt);

    // Everything besides the parameters that the next step() depends on: state
    // tensors, the step count and the learning rate. Names carry the parameter's index.
    std::vector<std::pair<std::string, Tensor>> state() const;
    void load_state(const std::vector<std::pair<std::string, Tensor>>& state);

protected:
    // Per-parameter state slots of the concrete optimizer (undefined until first used).
    virtual std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() { return {}; }
    float lr_for(size_t k, double lr) const { return float(lr * lr_scale_[k]); }
    float decay_for(size_t k, double otherwise) const { return float(decay_[k].value_or(otherwise)); }
    std::vector<Tensor> params_;
    double lr_;
    int64_t steps_ = 0;

private:
    std::vector<double> lr_scale_;
    std::vector<std::optional<double>> decay_;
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
    std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() override { return {{"velocity", &velocity_}}; }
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
    std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() override { return {{"m", &m_}, {"v", &v_}, {"vmax", &vmax_}}; }
    AdamOptions opt_;
    bool decoupled_;
    std::vector<Tensor> m_, v_, vmax_;
};

// Adam with decoupled weight decay (Loshchilov & Hutter), default decay 0.01.
class AdamW : public Adam {
public:
    AdamW(std::vector<Tensor> params, AdamOptions opt = {.weight_decay = 0.01});
};

struct RMSpropOptions {
    double lr = 0.01;
    double alpha = 0.99;
    double eps = 1e-8;
    double weight_decay = 0.0;
    double momentum = 0.0;
    bool centered = false;  // divide by the standard deviation instead of the root mean square
};
class RMSprop : public Optimizer {
public:
    RMSprop(std::vector<Tensor> params, RMSpropOptions opt = {});
    void step() override;

private:
    std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() override { return {{"sq", &sq_}, {"avg", &avg_}, {"velocity", &velocity_}}; }
    RMSpropOptions opt_;
    std::vector<Tensor> sq_, avg_, velocity_;
};

struct AdagradOptions {
    double lr = 0.01;
    double lr_decay = 0.0;
    double eps = 1e-10;
    double weight_decay = 0.0;
    double initial_accumulator = 0.0;
};
class Adagrad : public Optimizer {
public:
    Adagrad(std::vector<Tensor> params, AdagradOptions opt = {});
    void step() override;

private:
    std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() override { return {{"sum", &sum_}}; }
    AdagradOptions opt_;
    std::vector<Tensor> sum_;
};

// Sign of an interpolated momentum, decoupled weight decay (Chen et al., 2023).
struct LionOptions {
    double lr = 1e-4;
    double beta1 = 0.9;
    double beta2 = 0.99;
    double weight_decay = 0.0;
};
class Lion : public Optimizer {
public:
    Lion(std::vector<Tensor> params, LionOptions opt = {});
    void step() override;

private:
    std::vector<std::pair<std::string, std::vector<Tensor>*>> slots() override { return {{"m", &m_}}; }
    LionOptions opt_;
    std::vector<Tensor> m_;
};

// Exponential moving average of parameters, for evaluation.
class EMA {
public:
    EMA(std::vector<Tensor> params, double decay);
    void update();  // average = decay * average + (1 - decay) * parameter
    void swap();    // exchanges parameters and averages; call again to undo
    const std::vector<Tensor>& averages() const { return avg_; }

private:
    std::vector<Tensor> params_, avg_;
    double decay_;
};

// The usual split for transformers: biases, norm gains and other parameters with fewer
// than two dimensions, which are commonly exempt from weight decay.
std::vector<Tensor> no_decay_parameters(const nn::Module& model);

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

// Multiplies the learning rate by `factor` once `metric` has failed to improve by
// the relative threshold for more than `patience` calls in a row.
class PlateauLR {
public:
    PlateauLR(Optimizer& opt, double factor = 0.1, int64_t patience = 10, double threshold = 1e-4, double min_lr = 0.0)
        : opt_(opt), factor_(factor), threshold_(threshold), min_lr_(min_lr), patience_(patience) {}
    void step(double metric);

private:
    Optimizer& opt_;
    double factor_, threshold_, min_lr_, best_ = std::numeric_limits<double>::infinity();
    int64_t patience_, bad_ = 0;
};

// ---------------------------------------------------------------- resuming

// Model, optimizer and the global random generator in one file. Training resumed
// from it repeats the uninterrupted run bit for bit (given the same data order and
// thread count).
void save_checkpoint(const std::string& path, const nn::Module& model, const Optimizer& opt);
void load_checkpoint(const std::string& path, nn::Module& model, Optimizer& opt);

}  // namespace tt::optim
