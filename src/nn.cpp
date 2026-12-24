#include "tinytorch/nn.h"

#include <cmath>
#include <cstring>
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

void Module::collect(const std::string& prefix, std::vector<std::pair<std::string, Tensor>>& out) const {
    for (auto& [n, t] : params_)
        if (t.defined()) out.emplace_back(prefix + n, t);
    for (auto& [n, m] : children_) m->collect(prefix + n + ".", out);
}

std::vector<std::pair<std::string, Tensor>> Module::named_parameters() const {
    std::vector<std::pair<std::string, Tensor>> out;
    collect("", out);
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

void Module::save(const std::string& path) const {
    std::ofstream os(path, std::ios::binary);
    TT_CHECK(os.good(), "save: cannot open ", path);
    const auto params = named_parameters();
    os.write(kMagic, 4);
    put(os, kVersion);
    put(os, uint64_t(params.size()));
    for (auto& [name, t] : params) {
        put(os, uint32_t(name.size()));
        os.write(name.data(), std::streamsize(name.size()));
        put(os, uint32_t(t.dim()));
        for (int64_t s : t.shape()) put(os, s);
        const auto v = t.to_vector();
        os.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    }
    TT_CHECK(os.good(), "save: write to ", path, " failed");
}

void Module::load(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    TT_CHECK(is.good(), "load: cannot open ", path);
    char magic[4];
    is.read(magic, 4);
    TT_CHECK(is.good() && std::memcmp(magic, kMagic, 4) == 0, "load: ", path, " is not a TinyTorch state dict");
    TT_CHECK(get<uint32_t>(is) == kVersion, "load: unsupported state dict version");
    std::map<std::string, Tensor> by_name;
    for (auto& [n, t] : named_parameters()) by_name[n] = t;
    const auto count = get<uint64_t>(is);
    TT_CHECK(count == by_name.size(), "load: file has ", count, " tensors, module has ", by_name.size());
    NoGradGuard ng;
    // Everything is validated and read before any parameter changes, so a bad
    // file leaves the module as it was.
    std::map<std::string, Tensor> loaded;
    for (uint64_t i = 0; i < count; ++i) {
        const auto name_len = get<uint32_t>(is);
        TT_CHECK(name_len <= 4096, "load: corrupt file (parameter name of ", name_len, " bytes)");
        std::string name(name_len, '\0');
        is.read(name.data(), std::streamsize(name.size()));
        TT_CHECK(is.good(), "load: unexpected end of file");
        const auto ndim = get<uint32_t>(is);
        TT_CHECK(ndim <= 16, "load: corrupt file (", ndim, "-d tensor)");
        Shape shape(ndim);
        for (auto& s : shape) s = get<int64_t>(is);
        auto it = by_name.find(name);
        TT_CHECK(it != by_name.end(), "load: unexpected parameter '", name, "'");
        TT_CHECK(it->second.shape() == shape, "load: '", name, "' has shape ", to_string(shape), " in the file, ",
                 to_string(it->second.shape()), " in the module");
        std::vector<float> v(size_t(numel(shape)));
        is.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
        TT_CHECK(is.good(), "load: unexpected end of file");
        TT_CHECK(loaded.emplace(name, Tensor::from(v, shape)).second, "load: duplicate parameter '", name, "'");
    }
    for (auto& [name, t] : loaded) by_name[name].copy_(t);
}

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
    : in_(in), out_(out), k_(k), stride_(stride), padding_(padding) {
    weight = register_parameter("weight", Tensor::empty({out, in, k, k}));
    const float bound = 1.0f / std::sqrt(float(in * k * k));
    init::uniform_(weight, -bound, bound);
    if (use_bias) {
        bias = register_parameter("bias", Tensor::empty({out}));
        init::uniform_(bias, -bound, bound);
    }
}
Tensor Conv2d::forward(const Tensor& x) { return conv2d(x, weight, bias, stride_, padding_); }
std::string Conv2d::name() const {
    std::ostringstream os;
    os << "Conv2d(" << in_ << " -> " << out_ << ", kernel=" << k_ << ", stride=" << stride_ << ", padding=" << padding_
       << ")";
    return os.str();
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
