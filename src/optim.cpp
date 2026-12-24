#include "tinytorch/optim.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <sstream>

#include "parallel.h"
#include "tinytorch/random.h"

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
    lr_scale_.assign(params_.size(), 1.0);
    decay_.resize(params_.size());
}

void Optimizer::configure(const std::vector<Tensor>& group, double lr_scale, std::optional<double> weight_decay) {
    TT_CHECK(std::isfinite(lr_scale) && lr_scale >= 0 && (!weight_decay || *weight_decay >= 0), "configure: settings must not be negative");
    std::vector<size_t> index;  // resolved first, so that an error changes nothing
    for (auto& p : group) {
        const auto it = std::find_if(params_.begin(), params_.end(), [&](const Tensor& q) { return q.is_same(p); });
        TT_CHECK(it != params_.end(), "configure: a parameter does not belong to this optimizer");
        index.push_back(size_t(it - params_.begin()));
    }
    for (size_t k : index) lr_scale_[k] = lr_scale, decay_[k] = weight_decay;
}

std::vector<Tensor> no_decay_parameters(const nn::Module& model) {
    std::vector<Tensor> out;
    for (auto& p : model.parameters())
        if (p.dim() < 2) out.push_back(p);
    return out;
}

void Optimizer::zero_grad() {
    for (auto& p : params_) p.zero_grad();
}

// Integers and doubles travel through float tensors as four 16-bit digits each,
// which floats represent exactly.
namespace {
Tensor pack(const std::vector<uint64_t>& v) {
    Tensor t = Tensor::empty({int64_t(v.size()), 4});
    for (size_t i = 0; i < v.size(); ++i)
        for (size_t k = 0; k < 4; ++k) t.data()[4 * i + k] = float(v[i] >> (16 * k) & 0xFFFF);
    return t;
}
std::vector<uint64_t> unpack(const Tensor& t, const char* what) {
    TT_CHECK(t.dim() == 2 && t.size(1) == 4, "load: '", what, "' is malformed");
    std::vector<uint64_t> v(size_t(t.size(0)), 0);
    for (size_t i = 0; i < v.size(); ++i)
        for (size_t k = 0; k < 4; ++k) {
            const float d = t.data()[4 * i + k];
            TT_CHECK(d >= 0 && d <= 65535 && d == std::floor(d), "load: '", what, "' is malformed");
            v[i] |= uint64_t(d) << (16 * k);
        }
    return v;
}
}  // namespace

std::vector<std::pair<std::string, Tensor>> Optimizer::state() const {
    std::vector<std::pair<std::string, Tensor>> out{{"scalars", pack({uint64_t(steps_), std::bit_cast<uint64_t>(lr_)})}};
    // slots() only hands out pointers; nothing is modified here.
    for (auto& [name, tensors] : const_cast<Optimizer*>(this)->slots())
        for (size_t i = 0; i < tensors->size(); ++i)
            if ((*tensors)[i].defined()) out.emplace_back(name + "." + std::to_string(i), (*tensors)[i]);
    return out;
}

void Optimizer::load_state(const std::vector<std::pair<std::string, Tensor>>& state) {
    std::vector<std::pair<Tensor*, Tensor>> todo;
    std::vector<uint64_t> scalars;
    for (auto& [name, t] : state) {
        if (name == "scalars") {
            scalars = unpack(t, "scalars");
            continue;
        }
        const size_t dot = name.find('.');
        Tensor* target = nullptr;
        for (auto& [slot, tensors] : slots())
            for (size_t i = 0; i < tensors->size() && !target; ++i)
                if (dot != std::string::npos && name == slot + "." + std::to_string(i)) {
                    TT_CHECK(t.shape() == params_[i].shape(), "load: optimizer state '", name, "' has shape ", to_string(t.shape()));
                    target = &(*tensors)[i];
                }
        TT_CHECK(target, "load: this optimizer has no state '", name, "'");
        NoArenaGuard heap;
        todo.emplace_back(target, t.clone());
    }
    TT_CHECK(scalars.size() == 2, "load: optimizer state has no scalars");
    for (auto& [name, tensors] : slots())
        for (auto& t : *tensors) t = Tensor();
    for (auto& [target, t] : todo) *target = t;
    steps_ = int64_t(scalars[0]);
    lr_ = std::bit_cast<double>(scalars[1]);
}

void save_checkpoint(const std::string& path, const nn::Module& model, const Optimizer& opt) {
    std::vector<std::pair<std::string, Tensor>> all;
    for (auto& [n, t] : model.named_state()) all.emplace_back("model." + n, t);
    for (auto& [n, t] : opt.state()) all.emplace_back("optimizer." + n, t);
    std::stringstream rng;  // the standard's portable text form
    rng << generator();
    std::vector<uint64_t> words;
    for (uint64_t w; rng >> w;) words.push_back(w);
    all.emplace_back("rng", pack(words));
    nn::save_tensors(path, all);
}

void load_checkpoint(const std::string& path, nn::Module& model, Optimizer& opt) {
    std::vector<std::pair<std::string, Tensor>> m, o;
    std::mt19937_64 rng;
    bool have_rng = false;
    for (auto& [n, t] : nn::load_tensors(path)) {
        if (n.rfind("model.", 0) == 0) {
            m.emplace_back(n.substr(6), t);
        } else if (n.rfind("optimizer.", 0) == 0) {
            o.emplace_back(n.substr(10), t);
        } else if (n == "rng") {
            std::stringstream text;
            for (uint64_t w : unpack(t, "rng")) text << w << ' ';
            text >> rng;
            TT_CHECK(!text.fail(), "load: random state is malformed");
            have_rng = true;
        } else {
            TT_CHECK(false, "load: unexpected entry '", n, "' in a training checkpoint");
        }
    }
    TT_CHECK(have_rng, "load: ", path, " is not a training checkpoint");
    model.load_state(m);
    opt.load_state(o);
    generator() = rng;
}

// ---------------------------------------------------------------- SGD

SGD::SGD(std::vector<Tensor> params, SGDOptions opt) : Optimizer(std::move(params), opt.lr), opt_(opt) {
    TT_CHECK(!opt.nesterov || (opt.momentum > 0 && opt.dampening == 0), "nesterov needs momentum > 0 and dampening 0");
    velocity_.resize(params_.size());
}

void SGD::step() {
    NoGradGuard ng;
    ++steps_;
    const float mu = float(opt_.momentum), damp = float(opt_.dampening);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        const float lr = lr_for(k, lr_), wd = decay_for(k, opt_.weight_decay);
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
    const float eps = float(opt_.eps);
    const float fb1 = float(b1), fb2 = float(b2);
    const float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        const float lr = lr_for(k, lr_), wd = decay_for(k, opt_.weight_decay), step_size = lr / bc1;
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

// ---------------------------------------------------------------- RMSprop, Adagrad, Lion

RMSprop::RMSprop(std::vector<Tensor> params, RMSpropOptions opt) : Optimizer(std::move(params), opt.lr), opt_(opt) {
    for (auto* s : {&sq_, &avg_, &velocity_}) s->resize(params_.size());
}
void RMSprop::step() {
    NoGradGuard ng;
    ++steps_;
    const float a = float(opt_.alpha), eps = float(opt_.eps), mu = float(opt_.momentum);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        const float lr = lr_for(k, lr_), wd = decay_for(k, opt_.weight_decay);
        if (!sq_[k].defined()) sq_[k] = state_like(p);
        if (opt_.centered && !avg_[k].defined()) avg_[k] = state_like(p);
        if (mu > 0 && !velocity_[k].defined()) velocity_[k] = state_like(p);
        float *w = p.data(), *sq = sq_[k].data(), *av = opt_.centered ? avg_[k].data() : nullptr, *v = mu > 0 ? velocity_[k].data() : nullptr;
        const float* gp = g.data();
        for_range(p.numel(), [&](int64_t i) {
            const float d = gp[i] + wd * w[i];
            sq[i] = a * sq[i] + (1.0f - a) * d * d;
            float s = sq[i];
            if (av) {
                av[i] = a * av[i] + (1.0f - a) * d;
                s = std::max(s - av[i] * av[i], 0.0f);  // a variance; rounding could make it negative
            }
            const float u = d / (std::sqrt(s) + eps);
            if (v) w[i] -= lr * (v[i] = mu * v[i] + u);
            else w[i] -= lr * u;
        });
        p.storage()->bump_version();
    }
}

Adagrad::Adagrad(std::vector<Tensor> params, AdagradOptions opt) : Optimizer(std::move(params), opt.lr), opt_(opt) { sum_.resize(params_.size()); }
void Adagrad::step() {
    NoGradGuard ng;
    ++steps_;
    const double decayed_lr = lr_ / (1.0 + double(steps_ - 1) * opt_.lr_decay);
    const float eps = float(opt_.eps);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        const float lr = lr_for(k, decayed_lr), wd = decay_for(k, opt_.weight_decay);
        if (!sum_[k].defined()) sum_[k] = state_like(p).fill_(float(opt_.initial_accumulator));
        float *w = p.data(), *s = sum_[k].data();
        const float* gp = g.data();
        for_range(p.numel(), [&](int64_t i) {
            const float d = gp[i] + wd * w[i];
            s[i] += d * d;
            w[i] -= lr * d / (std::sqrt(s[i]) + eps);
        });
        p.storage()->bump_version();
    }
}

Lion::Lion(std::vector<Tensor> params, LionOptions opt) : Optimizer(std::move(params), opt.lr), opt_(opt) { m_.resize(params_.size()); }
void Lion::step() {
    NoGradGuard ng;
    ++steps_;
    const float b1 = float(opt_.beta1), b2 = float(opt_.beta2);
    for (size_t k = 0; k < params_.size(); ++k) {
        Tensor& p = params_[k];
        const Tensor g = dense_grad(p);
        if (!g.defined()) continue;
        const float lr = lr_for(k, lr_), wd = decay_for(k, opt_.weight_decay);
        if (!m_[k].defined()) m_[k] = state_like(p);
        float *w = p.data(), *m = m_[k].data();
        const float* gp = g.data();
        for_range(p.numel(), [&](int64_t i) {
            const float c = b1 * m[i] + (1.0f - b1) * gp[i];
            w[i] -= lr * (float((c > 0) - (c < 0)) + wd * w[i]);
            m[i] = b2 * m[i] + (1.0f - b2) * gp[i];
        });
        p.storage()->bump_version();
    }
}

// ---------------------------------------------------------------- EMA

EMA::EMA(std::vector<Tensor> params, double decay) : params_(std::move(params)), decay_(decay) {
    TT_CHECK(decay >= 0 && decay < 1, "EMA: decay must be in [0, 1)");
    NoArenaGuard heap;
    NoGradGuard ng;
    for (auto& p : params_) avg_.push_back(p.detach().clone());
}
void EMA::update() {
    NoGradGuard ng;
    const float d = float(decay_);
    for (size_t k = 0; k < params_.size(); ++k) {
        const Tensor p = params_[k].detach().contiguous();
        float* a = avg_[k].data();
        for_range(p.numel(), [&](int64_t i) { a[i] = d * a[i] + (1.0f - d) * p.data()[i]; });
        avg_[k].storage()->bump_version();
    }
}
void EMA::swap() {
    NoGradGuard ng;
    for (size_t k = 0; k < params_.size(); ++k) {
        const Tensor t = params_[k].detach().clone();
        params_[k].copy_(avg_[k]);
        avg_[k].copy_(t);
    }
}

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

void PlateauLR::step(double metric) {
    if (metric < best_ * (1.0 - (best_ > 0 ? threshold_ : -threshold_)) || !std::isfinite(best_)) {
        best_ = metric;
        bad_ = 0;
    } else if (++bad_ > patience_) {
        opt_.set_lr(std::max(opt_.lr() * factor_, min_lr_));
        bad_ = 0;
    }
}

double CosineLR::lr_at(int64_t e) const {
    if (warmup_ > 0 && e < warmup_) return base_lr_ * double(e + 1) / double(warmup_);
    const double span = std::max<int64_t>(1, t_max_ - warmup_);
    const double t = std::min<double>(1.0, double(e - warmup_) / span);
    return eta_min_ + (base_lr_ - eta_min_) * 0.5 * (1.0 + std::cos(std::numbers::pi * t));
}

}  // namespace tt::optim
