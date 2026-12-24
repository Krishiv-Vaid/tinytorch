#include "tinytorch/nn.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <ostream>
#include <sstream>

namespace tt::nn {

// ---------------------------------------------------------------- Module

Tensor Module::register_parameter(std::string name, Tensor t) {
    t.requires_grad_(true);
    params_.emplace_back(std::move(name), std::move(t));
    return params_.back().second;
}

Tensor Module::register_buffer(std::string name, Tensor t) {
    buffers_.emplace_back(std::move(name), std::move(t));
    return buffers_.back().second;
}

void Module::collect(const std::string& prefix, bool buffers, std::vector<std::pair<std::string, Tensor>>& out) const {
    for (auto& [n, t] : buffers ? buffers_ : params_)
        if (t.defined()) out.emplace_back(prefix + n, t);
    for (auto& [n, m] : children_) m->collect(prefix + n + ".", buffers, out);
}
std::vector<std::pair<std::string, Tensor>> Module::named_buffers() const {
    std::vector<std::pair<std::string, Tensor>> out;
    collect("", true, out);
    return out;
}

std::vector<std::pair<std::string, Tensor>> Module::named_parameters() const {
    std::vector<std::pair<std::string, Tensor>> out;
    collect("", false, out);
    return out;
}

std::vector<Tensor> Module::parameters() const {
    std::vector<Tensor> out;
    std::set<const void*> seen;
    for (auto& [n, t] : named_parameters())
        if (seen.insert(t.impl_ptr().get()).second) out.push_back(t);
    return out;
}

int64_t Module::num_parameters() const {
    int64_t n = 0;
    for (auto& t : parameters()) n += t.numel();
    return n;
}

void Module::train(bool on) {
    training_ = on;
    for (auto& [n, m] : children_) m->train(on);
}

void Module::zero_grad() {
    for (auto& t : parameters()) t.zero_grad();
}

ParameterSwap::ParameterSwap(const Module& m, const std::vector<Tensor>& values) : params_(m.parameters()) {
    TT_CHECK(values.size() == params_.size(), "ParameterSwap: ", values.size(), " values for ", params_.size(), " parameters");
    for (size_t i = 0; i < values.size(); ++i)
        TT_CHECK(values[i].defined() && values[i].shape() == params_[i].shape(), "ParameterSwap: value ", i, " must have shape ",
                 to_string(params_[i].shape()));
    for (size_t i = 0; i < values.size(); ++i) {
        TensorImpl<float>& p = *params_[i].impl_ptr();
        saved_.push_back(p);
        p = *values[i].impl_ptr();  // keeps a tangent and a trace entry
        p.grad_fn = nullptr;
        p.grad = nullptr;
        p.hooks.clear();
        p.requires_grad = true;
    }
}
ParameterSwap::~ParameterSwap() {
    for (size_t i = 0; i < saved_.size(); ++i) *params_[i].impl_ptr() = saved_[i];
}

void Module::summarize(std::ostream& os, const std::string& label, int depth) const {
    int64_t own = 0;
    for (auto& [n, t] : params_)
        if (t.defined()) own += t.numel();
    os << std::string(size_t(depth) * 2, ' ') << (label.empty() ? "" : "(" + label + "): ") << name();
    if (own) os << "  [" << own << " params]";
    os << '\n';
    for (auto& [n, m] : children_) m->summarize(os, n, depth + 1);
}

std::string Module::summary() const {
    std::ostringstream os;
    summarize(os, "", 0);
    os << "Total parameters: " << num_parameters() << '\n';
    return os.str();
}

std::ostream& operator<<(std::ostream& os, const Module& m) { return os << m.summary(); }

// ---------------------------------------------------------------- state dict

namespace {
constexpr char kMagic[4] = {'T', 'T', 'S', 'D'};
constexpr uint32_t kVersion = 1;

template <class V>
void put(std::ostream& os, const V& v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(V));
}
template <class V>
V get(std::istream& is) {
    V v{};
    is.read(reinterpret_cast<char*>(&v), sizeof(V));
    TT_CHECK(is.good(), "load: unexpected end of file");
    return v;
}
}  // namespace

void save_tensors(const std::string& path, const std::vector<std::pair<std::string, Tensor>>& tensors) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp, std::ios::binary);
        TT_CHECK(os.good(), "save: cannot open ", tmp);
        os.write(kMagic, 4);
        put(os, kVersion);
        put(os, uint64_t(tensors.size()));
        for (auto& [name, t] : tensors) {
            put(os, uint32_t(name.size()));
            os.write(name.data(), std::streamsize(name.size()));
            put(os, uint32_t(t.dim()));
            for (int64_t s : t.shape()) put(os, s);
            const auto v = t.to_vector();
            os.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
        }
        os.flush();
        TT_CHECK(os.good(), "save: write to ", tmp, " failed");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    TT_CHECK(!ec, "save: cannot rename ", tmp, " to ", path, ": ", ec.message());
}

std::vector<std::pair<std::string, Tensor>> load_tensors(const std::string& path) {
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    TT_CHECK(is.good(), "load: cannot open ", path);
    const uint64_t file_size = uint64_t(is.tellg());
    is.seekg(0);
    char magic[4];
    is.read(magic, 4);
    TT_CHECK(is.good() && std::memcmp(magic, kMagic, 4) == 0, "load: ", path, " is not a TinyTorch state dict");
    TT_CHECK(get<uint32_t>(is) == kVersion, "load: unsupported state dict version");
    const auto count = get<uint64_t>(is);
    std::vector<std::pair<std::string, Tensor>> out;
    std::set<std::string> names;
    for (uint64_t i = 0; i < count; ++i) {
        const auto name_len = get<uint32_t>(is);
        TT_CHECK(name_len <= 4096, "load: corrupt file (tensor name of ", name_len, " bytes)");
        std::string name(name_len, '\0');
        is.read(name.data(), std::streamsize(name.size()));
        TT_CHECK(is.good(), "load: unexpected end of file");
        const auto ndim = get<uint32_t>(is);
        TT_CHECK(ndim <= 16, "load: corrupt file (", ndim, "-d tensor)");
        Shape shape(ndim);
        for (auto& s : shape) TT_CHECK((s = get<int64_t>(is)) >= 0, "load: corrupt file (negative dimension)");
        // Check the claimed size against the file before allocating it.
        const uint64_t left = file_size - uint64_t(is.tellg());
        TT_CHECK(uint64_t(numel(shape)) <= left / sizeof(float), "load: '", name, "' has shape ", to_string(shape), " but only ", left, " bytes follow");
        Tensor t = Tensor::empty(shape);
        is.read(reinterpret_cast<char*>(t.data()), std::streamsize(size_t(t.numel()) * sizeof(float)));
        TT_CHECK(is.good(), "load: unexpected end of file");
        TT_CHECK(names.insert(name).second, "load: duplicate tensor '", name, "'");
        out.emplace_back(std::move(name), std::move(t));
    }
    return out;
}

std::vector<std::pair<std::string, Tensor>> Module::named_state() const {
    auto all = named_parameters();
    for (auto& b : named_buffers()) all.push_back(b);
    return all;
}

void Module::load_state(const std::vector<std::pair<std::string, Tensor>>& state) {
    std::map<std::string, Tensor> by_name;
    for (auto& [n, t] : named_state()) by_name[n] = t;
    TT_CHECK(state.size() == by_name.size(), "load: file has ", state.size(), " tensors, module has ", by_name.size());
    // Everything is validated before any parameter changes, so a bad file leaves
    // the module as it was.
    std::set<std::string> seen;
    for (auto& [name, t] : state) {
        const auto it = by_name.find(name);
        TT_CHECK(it != by_name.end() && seen.insert(name).second, "load: unexpected parameter '", name, "'");
        TT_CHECK(it->second.shape() == t.shape(), "load: '", name, "' has shape ", to_string(t.shape()), " in the file, ",
                 to_string(it->second.shape()), " in the module");
    }
    NoGradGuard ng;
    for (auto& [name, t] : state) by_name[name].copy_(t);
}

void Module::save(const std::string& path) const { save_tensors(path, named_state()); }
void Module::load(const std::string& path) { load_state(load_tensors(path)); }

// ---------------------------------------------------------------- init

namespace init {
namespace {
std::pair<int64_t, int64_t> fans(const Tensor& t) {
    TT_CHECK(t.dim() >= 2, "fan computation needs a tensor with at least 2 dims");
    const int64_t fan_out = t.size(0);
    return {t.numel() / fan_out, fan_out};
}
}  // namespace

namespace {
thread_local bool t_skip = false;
}
SkipInit::SkipInit() : prev_(t_skip) { t_skip = true; }
SkipInit::~SkipInit() { t_skip = prev_; }

void uniform_(Tensor& t, float lo, float hi) {
    if (t_skip) return;
    NoGradGuard ng;
    t.uniform_(lo, hi);
}
void normal_(Tensor& t, float mean, float stddev) {
    if (t_skip) return;
    NoGradGuard ng;
    t.normal_(mean, stddev);
}
void zeros_(Tensor& t) {
    NoGradGuard ng;
    t.zero_();
}
void ones_(Tensor& t) {
    NoGradGuard ng;
    t.fill_(1.0f);
}
void kaiming_uniform_(Tensor& t, float gain) {
    const float bound = gain * std::sqrt(3.0f / float(fans(t).first));
    uniform_(t, -bound, bound);
}
void kaiming_normal_(Tensor& t, float gain) { normal_(t, 0.0f, gain / std::sqrt(float(fans(t).first))); }
void xavier_uniform_(Tensor& t, float gain) {
    const auto [fan_in, fan_out] = fans(t);
    const float bound = gain * std::sqrt(6.0f / float(fan_in + fan_out));
    uniform_(t, -bound, bound);
}
}  // namespace init

// ---------------------------------------------------------------- layers

// Default initialisation matches PyTorch: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
// for weights (kaiming_uniform with a = sqrt(5)) and biases.
Linear::Linear(int64_t in, int64_t out, bool use_bias) : in_(in), out_(out) {
    weight = register_parameter("weight", Tensor::empty({out, in}));
    const float bound = 1.0f / std::sqrt(float(in));
    init::uniform_(weight, -bound, bound);
    if (use_bias) {
        bias = register_parameter("bias", Tensor::empty({out}));
        init::uniform_(bias, -bound, bound);
    }
}
Tensor Linear::forward(const Tensor& x) {
    if (qweight && !GradMode::enabled()) return linear_int8(x, *qweight, bias);
    return linear(x, weight, bias);
}
std::string Linear::name() const {
    return "Linear(" + std::to_string(in_) + " -> " + std::to_string(out_) + (bias.defined() ? "" : ", no bias") + ")";
}

Conv2d::Conv2d(int64_t in, int64_t out, int64_t k, int64_t stride, int64_t padding, bool use_bias)
    : Conv2d(in, out, {k, k}, Conv2dOptions{.stride = {stride, stride}, .padding = {padding, padding}}, use_bias) {}
Conv2d::Conv2d(int64_t in, int64_t out, std::array<int64_t, 2> k, const Conv2dOptions& opt, bool use_bias)
    : in_(in), out_(out), k_(k), opt_(opt) {
    TT_CHECK(opt.groups > 0 && in % opt.groups == 0 && out % opt.groups == 0, "Conv2d: groups must divide both channel counts");
    weight = register_parameter("weight", Tensor::empty({out, in / opt.groups, k[0], k[1]}));
    const float bound = 1.0f / std::sqrt(float(in / opt.groups * k[0] * k[1]));
    init::uniform_(weight, -bound, bound);
    if (use_bias) {
        bias = register_parameter("bias", Tensor::empty({out}));
        init::uniform_(bias, -bound, bound);
    }
}
Tensor Conv2d::forward(const Tensor& x) { return conv2d(x, weight, bias, opt_); }
namespace {
std::string pair_of(const std::array<int64_t, 2>& p) {
    return p[0] == p[1] ? std::to_string(p[0]) : std::to_string(p[0]) + "x" + std::to_string(p[1]);
}
std::string describe(const Conv2dOptions& o) {
    std::string s = ", stride=" + pair_of(o.stride) + ", padding=" + pair_of(o.padding);
    if (o.dilation != std::array<int64_t, 2>{1, 1}) s += ", dilation=" + pair_of(o.dilation);
    if (o.groups != 1) s += ", groups=" + std::to_string(o.groups);
    return s + ")";
}
}  // namespace
std::string Conv2d::name() const {
    return "Conv2d(" + std::to_string(in_) + " -> " + std::to_string(out_) + ", kernel=" + pair_of(k_) + describe(opt_);
}

ConvTranspose2d::ConvTranspose2d(int64_t in, int64_t out, std::array<int64_t, 2> k, const Conv2dOptions& opt, std::array<int64_t, 2> output_padding,
                                 bool use_bias)
    : opt_(opt), output_padding_(output_padding) {
    TT_CHECK(opt.groups > 0 && in % opt.groups == 0 && out % opt.groups == 0, "ConvTranspose2d: groups must divide both channel counts");
    weight = register_parameter("weight", Tensor::empty({in, out / opt.groups, k[0], k[1]}));
    const float bound = 1.0f / std::sqrt(float(out / opt.groups * k[0] * k[1]));  // PyTorch's fan for this layout
    init::uniform_(weight, -bound, bound);
    if (use_bias) {
        bias = register_parameter("bias", Tensor::empty({out}));
        init::uniform_(bias, -bound, bound);
    }
}
std::string ConvTranspose2d::name() const {
    return "ConvTranspose2d(" + std::to_string(weight.size(0)) + " -> " + std::to_string(weight.size(1) * opt_.groups) +
           ", kernel=" + pair_of({weight.size(2), weight.size(3)}) + describe(opt_);
}

Conv1d::Conv1d(int64_t in, int64_t out, int64_t k, int64_t stride, int64_t padding, int64_t dilation, int64_t groups, bool use_bias)
    : stride_(stride), padding_(padding), dilation_(dilation), groups_(groups) {
    TT_CHECK(groups > 0 && in % groups == 0 && out % groups == 0, "Conv1d: groups must divide both channel counts");
    weight = register_parameter("weight", Tensor::empty({out, in / groups, k}));
    const float bound = 1.0f / std::sqrt(float(in / groups * k));
    init::uniform_(weight, -bound, bound);
    if (use_bias) {
        bias = register_parameter("bias", Tensor::empty({out}));
        init::uniform_(bias, -bound, bound);
    }
}
std::string Conv1d::name() const {
    std::ostringstream os;
    os << "Conv1d(" << weight.size(1) * groups_ << " -> " << weight.size(0) << ", kernel=" << weight.size(2) << ", stride=" << stride_
       << ", padding=" << padding_ << ")";
    return os.str();
}

BatchNorm::BatchNorm(int64_t channels, float eps, float momentum) : c_(channels), eps_(eps), momentum_(momentum) {
    weight = register_parameter("weight", Tensor::ones({channels}));
    bias = register_parameter("bias", Tensor::zeros({channels}));
    running_mean = register_buffer("running_mean", Tensor::zeros({channels}));
    running_var = register_buffer("running_var", Tensor::ones({channels}));
}
Tensor BatchNorm::forward(const Tensor& x) {
    TT_CHECK(x.dim() >= 2 && x.size(1) == c_, "BatchNorm: input ", to_string(x.shape()), " must be [N, ", c_, ", ...]");
    Shape s(size_t(x.dim()), 1);
    s[1] = c_;
    Tensor m = running_mean.reshape(s), v = running_var.reshape(s);
    if (is_training()) {
        const int64_t n = x.numel() / c_;
        TT_CHECK(n > 1, "BatchNorm: training needs more than one value per channel");
        std::vector<int64_t> dims{0};
        for (int64_t d = 2; d < x.dim(); ++d) dims.push_back(d);
        m = mean(x, dims, true);
        v = mean(square(x - m), dims, true);
        NoGradGuard ng;
        const float unbiased = float(n) / float(n - 1);
        running_mean.mul_(1.0f - momentum_).add_(m.detach().reshape({c_}) * momentum_);
        running_var.mul_(1.0f - momentum_).add_(v.detach().reshape({c_}) * (momentum_ * unbiased));
    }
    return (x - m) / sqrt(v + eps_) * weight.reshape(s) + bias.reshape(s);
}
std::string BatchNorm::name() const { return "BatchNorm(" + std::to_string(c_) + ")"; }

GroupNorm::GroupNorm(int64_t groups, int64_t channels, float eps) : g_(groups), c_(channels), eps_(eps) {
    TT_CHECK(groups > 0 && channels % groups == 0, "GroupNorm: ", groups, " groups do not divide ", channels, " channels");
    weight = register_parameter("weight", Tensor::ones({channels}));
    bias = register_parameter("bias", Tensor::zeros({channels}));
}
Tensor GroupNorm::forward(const Tensor& x) {
    TT_CHECK(x.dim() >= 2 && x.size(1) == c_, "GroupNorm: input ", to_string(x.shape()), " must be [N, ", c_, ", ...]");
    const Tensor h = layer_norm(x.reshape({x.size(0), g_, -1}), Tensor(), Tensor(), eps_).reshape(x.shape());
    Shape s(size_t(x.dim()), 1);
    s[1] = c_;
    return h * weight.reshape(s) + bias.reshape(s);
}
std::string GroupNorm::name() const { return "GroupNorm(" + std::to_string(g_) + ", " + std::to_string(c_) + ")"; }

Recurrent::Recurrent(RnnKind kind, int64_t input, int64_t hidden, int64_t layers) : kind_(kind), in_(input), h_(hidden) {
    TT_CHECK(input > 0 && hidden > 0 && layers > 0, "Recurrent: sizes must be positive");
    const int64_t gates = kind == RnnKind::Tanh ? 1 : (kind == RnnKind::GRU ? 3 : 4);
    const float bound = 1.0f / std::sqrt(float(hidden));
    for (int64_t l = 0; l < layers; ++l) {
        const std::string suffix = "_l" + std::to_string(l);
        auto make = [&](const char* n, const Shape& s) {
            Tensor t = register_parameter(n + suffix, Tensor::empty(s));
            init::uniform_(t, -bound, bound);
            return t;
        };
        layers_.push_back({make("weight_ih", {gates * hidden, l ? hidden : input}), make("weight_hh", {gates * hidden, hidden}),
                           make("bias_ih", {gates * hidden}), make("bias_hh", {gates * hidden})});
    }
}
Tensor Recurrent::forward(const Tensor& x, std::vector<Tensor>& state) {
    TT_CHECK(x.dim() == 3 && x.size(2) == in_, "Recurrent: input ", to_string(x.shape()), " must be [T, N, ", in_, "]");
    const int64_t T = x.size(0), N = x.size(1);
    const size_t L = layers_.size();
    if (state.empty()) state.assign(kind_ == RnnKind::LSTM ? 2 * L : L, Tensor::zeros({N, h_}));
    TT_CHECK(state.size() == (kind_ == RnnKind::LSTM ? 2 * L : L), "Recurrent: wrong number of state tensors");
    if (T == 0) return Tensor::zeros({0, N, h_});
    Tensor seq = x;
    for (size_t l = 0; l < L; ++l) {
        const Layer& p = layers_[l];
        // The input products do not depend on the state: one gemm for all steps.
        const Tensor wx = linear(seq, p.wx, p.bx);
        Tensor h = state[l], c = kind_ == RnnKind::LSTM ? state[L + l] : Tensor();
        std::vector<Tensor> out;
        for (int64_t t = 0; t < T; ++t) {
            const Tensor a = wx.select(0, t), b = linear(h, p.wh, p.bh);
            auto gate = [&](const Tensor& s, int64_t i) { return s.narrow(1, i * h_, h_); };
            if (kind_ == RnnKind::Tanh) {
                h = tanh(a + b);
            } else if (kind_ == RnnKind::GRU) {
                const Tensor r = sigmoid(gate(a, 0) + gate(b, 0)), z = sigmoid(gate(a, 1) + gate(b, 1));
                const Tensor n = tanh(gate(a, 2) + r * gate(b, 2));
                h = (1.0f - z) * n + z * h;
            } else {
                const Tensor s = a + b;
                c = sigmoid(gate(s, 1)) * c + sigmoid(gate(s, 0)) * tanh(gate(s, 2));
                h = sigmoid(gate(s, 3)) * tanh(c);
            }
            out.push_back(h);
        }
        state[l] = h;
        if (c.defined()) state[L + l] = c;
        seq = stack(out, 0);
    }
    return seq;
}
std::string Recurrent::name() const {
    const char* k = kind_ == RnnKind::Tanh ? "RNN" : (kind_ == RnnKind::GRU ? "GRU" : "LSTM");
    return std::string(k) + "(" + std::to_string(in_) + " -> " + std::to_string(h_) + ", layers=" + std::to_string(layers_.size()) + ")";
}

std::string MaxPool2d::name() const { return "MaxPool2d(kernel=" + std::to_string(k_) + ", stride=" + std::to_string(s_) + ")"; }
std::string AvgPool2d::name() const { return "AvgPool2d(kernel=" + std::to_string(k_) + ", stride=" + std::to_string(s_) + ")"; }

LayerNorm::LayerNorm(int64_t dim, float eps) : dim_(dim), eps_(eps) {
    weight = register_parameter("weight", Tensor::ones({dim}));
    bias = register_parameter("bias", Tensor::zeros({dim}));
}
std::string LayerNorm::name() const { return "LayerNorm(" + std::to_string(dim_) + ")"; }

Embedding::Embedding(int64_t n, int64_t d) : n_(n), d_(d) {
    weight = register_parameter("weight", Tensor::empty({n, d}));
    init::normal_(weight, 0.0f, 1.0f);
}
Tensor Embedding::forward(const Tensor& indices) {
    std::vector<int64_t> idx;
    for (float v : indices.to_vector()) idx.push_back(int64_t(std::lround(v)));
    Shape s = indices.shape();
    s.push_back(d_);
    return embedding(weight, idx).reshape(s);
}
std::string Embedding::name() const { return "Embedding(" + std::to_string(n_) + ", " + std::to_string(d_) + ")"; }

std::string Dropout::name() const {
    std::ostringstream os;
    os << "Dropout(p=" << p_ << ")";
    return os.str();
}
std::string LeakyReLU::name() const {
    std::ostringstream os;
    os << "LeakyReLU(" << slope_ << ")";
    return os.str();
}

Tensor Sequential::forward(const Tensor& x) {
    Tensor h = x;
    for (auto& m : layers_) h = m->forward(h);
    return h;
}

}  // namespace tt::nn
