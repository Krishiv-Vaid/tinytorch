#include "tinytorch/optim.h"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "parallel.h"

namespace tt::optim {

namespace {

Tensor state_like(const Tensor& p) {
    NoArenaGuard no_arena;
    return Tensor::zeros(p.shape());
}

// Contiguous view of the gradient (gradients produced by backward already are).
Tensor dense_grad(const Tensor& p) {
    Tensor g = p.grad();
    return g.defined() ? g.contiguous() : g;
}

template <class F>
void for_range(int64_t n, const F& f) {
    detail::parallel_for(0, n, 1 << 15, [&](int64_t b, int64_t e) {
        for (int64_t i = b; i < e; ++i) f(i);
    });
}

}  // namespace

Optimizer::Optimizer(std::vector<Tensor> params, double lr) : params_(std::move(params)), lr_(lr) {
    for (auto& p : params_) {
        TT_CHECK(p.defined() && p.requires_grad() && p.is_leaf(), "optimizer parameters must be leaf tensors that require grad");
        TT_CHECK(p.is_contiguous(), "optimizer parameters must be contiguous");
        for (auto* q = params_.data(); q != &p; ++q)
            TT_CHECK(!q->is_same(p), "the same parameter was passed to the optimizer twice");
    }
}

void Optimizer::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

// ---------------------------------------------------------------- SGD

SGD::SGD(std::vector<Tensor> params, SGDOptions opt) : Optimizer(std::move(params), opt.lr), opt_(opt) {
    TT_CHECK(!opt.nesterov || (opt.momentum > 0 && opt.dampening == 0), "nesterov needs momentum > 0 and dampening 0");
    velocity_.resize(params_.size());
}

void SGD::step() {
    NoGradGuard ng;
    ++steps_;
    const float lr = float(lr_), mu = float(opt_.momentum), damp = float(opt_.dampening), wd = float(opt_.weight_decay);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        float* w = p.data();
        const float* gp = g.data();
        if (mu == 0.0f) {
            for_range(p.numel(), [&](int64_t i) { w[i] -= lr * (gp[i] + wd * w[i]); });
        } else {
            const bool first = !velocity_[k].defined();
            if (first) velocity_[k] = state_like(p);
            float* v = velocity_[k].data();
            const bool nesterov = opt_.nesterov;
            for_range(p.numel(), [&](int64_t i) {
                const float d = gp[i] + wd * w[i];
                v[i] = first ? d : mu * v[i] + (1.0f - damp) * d;
                w[i] -= lr * (nesterov ? d + mu * v[i] : v[i]);
            });
        }
        p.storage()->bump_version();
    }
}

// ---------------------------------------------------------------- Adam / AdamW

Adam::Adam(std::vector<Tensor> params, AdamOptions opt) : Adam(std::move(params), opt, false) {}

Adam::Adam(std::vector<Tensor> params, AdamOptions opt, bool decoupled)
    : Optimizer(std::move(params), opt.lr), opt_(opt), decoupled_(decoupled) {
    TT_CHECK(opt.beta1 >= 0 && opt.beta1 < 1 && opt.beta2 >= 0 && opt.beta2 < 1, "Adam: betas must be in [0, 1)");
    m_.resize(params_.size());
    v_.resize(params_.size());
    vmax_.resize(params_.size());
}

void Adam::step() {
    NoGradGuard ng;
    ++steps_;
    const double b1 = opt_.beta1, b2 = opt_.beta2;
    const float bc1 = float(1.0 - std::pow(b1, double(steps_)));
    const float bc2 = float(1.0 - std::pow(b2, double(steps_)));
    const float lr = float(lr_), eps = float(opt_.eps), wd = float(opt_.weight_decay);
    const float fb1 = float(b1), fb2 = float(b2);
    const float step_size = lr / bc1, inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        if (!m_[k].defined()) {
            m_[k] = state_like(p);
            v_[k] = state_like(p);
            if (opt_.amsgrad) vmax_[k] = state_like(p);
        }
        float* w = p.data();
        const float* gp = g.data();
        float* m = m_[k].data();
        float* v = v_[k].data();
        float* vm = opt_.amsgrad ? vmax_[k].data() : nullptr;
        const bool decoupled = decoupled_;
        for_range(p.numel(), [&](int64_t i) {
            float gi = gp[i];
            if (decoupled) w[i] -= lr * wd * w[i];
            else gi += wd * w[i];
            m[i] = fb1 * m[i] + (1.0f - fb1) * gi;
            v[i] = fb2 * v[i] + (1.0f - fb2) * gi * gi;
            float vv = v[i];
            if (vm) vv = vm[i] = std::max(vm[i], v[i]);
            w[i] -= step_size * m[i] / (std::sqrt(vv) * inv_sqrt_bc2 + eps);
        });
        p.storage()->bump_version();
    }
}

AdamW::AdamW(std::vector<Tensor> params, AdamOptions opt) : Adam(std::move(params), opt, true) {}

// ---------------------------------------------------------------- clipping

double clip_grad_norm(const std::vector<Tensor>& params, double max_norm) {
    NoGradGuard ng;
    double total = 0;
    for (auto& p : params) {
        const Tensor g = p.grad();
        if (!g.defined()) continue;
        const Tensor gc = g.contiguous();
        const float* gp = gc.data();
        for (int64_t i = 0; i < gc.numel(); ++i) total += double(gp[i]) * double(gp[i]);
    }
    total = std::sqrt(total);
    if (total > max_norm && total > 0) {
        const float scale = float(max_norm / (total + 1e-6));
        for (auto& p : params) {
            Tensor g = p.grad();
            if (g.defined()) g.mul_(scale);
        }
    }
    return total;
}

// ---------------------------------------------------------------- schedules

double StepLR::lr_at(int64_t e) const { return base_lr_ * std::pow(gamma_, double(e / step_)); }

double CosineLR::lr_at(int64_t e) const {
    if (warmup_ > 0 && e < warmup_) return base_lr_ * double(e + 1) / double(warmup_);
    const double span = std::max<int64_t>(1, t_max_ - warmup_);
    const double t = std::min<double>(1.0, double(e - warmup_) / span);
    return eta_min_ + (base_lr_ - eta_min_) * 0.5 * (1.0 + std::cos(std::numbers::pi * t));
}

}  // namespace tt::optim
