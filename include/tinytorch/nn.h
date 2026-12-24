#pragma once
// Modules: parameter containers with a forward pass, in the style of torch.nn.
// Modules hold float tensors; every op they use also works on TensorD, which
// is how layer gradients are verified in double precision.

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "tinytorch/ops.h"
#include "tinytorch/quant.h"

namespace tt::nn {

class Module {
public:
    virtual ~Module() = default;
    virtual Tensor forward(const Tensor& x) = 0;
    Tensor operator()(const Tensor& x) { return forward(x); }

    // Parameters of this module and all submodules, depth first, with dotted
    // names. A tied parameter is listed under every name it is registered as;
    // parameters() and num_parameters() count it once, so optimizers do too.
    std::vector<std::pair<std::string, Tensor>> named_parameters() const;
    std::vector<Tensor> parameters() const;
    int64_t num_parameters() const;

    void train(bool on = true);
    void eval() { train(false); }
    bool is_training() const { return training_; }
    void zero_grad();

    // One-line description used by print(); override to show hyperparameters.
    virtual std::string name() const = 0;
    // Indented tree of modules with parameter counts.
    std::string summary() const;

    // Binary state dict: every named parameter with its shape. load() requires
    // the same names and shapes.
    void save(const std::string& path) const;
    void load(const std::string& path);

protected:
    Tensor register_parameter(std::string name, Tensor t);
    template <class M>
    std::shared_ptr<M> register_module(std::string name, std::shared_ptr<M> m) {
        children_.emplace_back(std::move(name), m);
        return m;
    }
    const std::vector<std::pair<std::string, std::shared_ptr<Module>>>& children() const { return children_; }

private:
    void collect(const std::string& prefix, std::vector<std::pair<std::string, Tensor>>& out) const;
    void summarize(std::ostream& os, const std::string& label, int depth) const;

    std::vector<std::pair<std::string, Tensor>> params_;
    std::vector<std::pair<std::string, std::shared_ptr<Module>>> children_;
    bool training_ = true;
};

using ModulePtr = std::shared_ptr<Module>;

// While alive, the module's parameters() hold `values` (same shapes, fresh leaves
// that require grad) instead of their own data. Turns a module into a function of
// its parameters, for compile() and for functional transforms.
class ParameterSwap {
public:
    ParameterSwap(const Module& m, const std::vector<Tensor>& values);
    ~ParameterSwap();
    ParameterSwap(const ParameterSwap&) = delete;
    ParameterSwap& operator=(const ParameterSwap&) = delete;

private:
    std::vector<Tensor> params_;
    std::vector<TensorImpl<float>> saved_;
};

// ---------------------------------------------------------------- initialisers

namespace init {
// While alive on this thread, random initialisation is skipped (parameters start
// uninitialised). For constructing models whose weights are about to be loaded.
class SkipInit {
public:
    SkipInit();
    ~SkipInit();
    SkipInit(const SkipInit&) = delete;
    SkipInit& operator=(const SkipInit&) = delete;

private:
    bool prev_;
};
void uniform_(Tensor& t, float lo, float hi);
void normal_(Tensor& t, float mean, float stddev);
void zeros_(Tensor& t);
void ones_(Tensor& t);
// He initialisation for ReLU networks; fan_in = product of all dims but the first.
void kaiming_uniform_(Tensor& t, float gain = 1.41421356f);
void kaiming_normal_(Tensor& t, float gain = 1.41421356f);
// Glorot initialisation; fan_out = dim 0, fan_in = the rest.
void xavier_uniform_(Tensor& t, float gain = 1.0f);
}  // namespace init

// ---------------------------------------------------------------- layers

class Linear : public Module {
public:
    Linear(int64_t in_features, int64_t out_features, bool bias = true);
    Tensor forward(const Tensor& x) override;
    std::string name() const override;
    Tensor weight, bias;  // weight [out, in], bias [out]
    // Set by quantize_int8(): forward uses it whenever grad mode is off. The
    // float weight is kept, so training still works.
    std::shared_ptr<const Int8Weight> qweight;
    void quantize_int8() { qweight = std::make_shared<Int8Weight>(Int8Weight::quantize(weight)); }
private:
    int64_t in_, out_;
};

class Conv2d : public Module {
public:
    Conv2d(int64_t in_channels, int64_t out_channels, int64_t kernel, int64_t stride = 1, int64_t padding = 0,
           bool bias = true);
    Tensor forward(const Tensor& x) override;
    std::string name() const override;
    Tensor weight, bias;  // weight [O, C, k, k], bias [O]
private:
    int64_t in_, out_, k_, stride_, padding_;
};

class MaxPool2d : public Module {
public:
    explicit MaxPool2d(int64_t kernel, int64_t stride = 0) : k_(kernel), s_(stride ? stride : kernel) {}
    Tensor forward(const Tensor& x) override { return max_pool2d(x, k_, s_); }
    std::string name() const override;
private:
    int64_t k_, s_;
};

class AvgPool2d : public Module {
public:
    explicit AvgPool2d(int64_t kernel, int64_t stride = 0) : k_(kernel), s_(stride ? stride : kernel) {}
    Tensor forward(const Tensor& x) override { return avg_pool2d(x, k_, s_); }
    std::string name() const override;
private:
    int64_t k_, s_;
};

class LayerNorm : public Module {
public:
    explicit LayerNorm(int64_t dim, float eps = 1e-5f);
    Tensor forward(const Tensor& x) override { return layer_norm(x, weight, bias, eps_); }
    std::string name() const override;
    Tensor weight, bias;
private:
    int64_t dim_;
    float eps_;
};

class Embedding : public Module {
public:
    Embedding(int64_t num_embeddings, int64_t dim);
    Tensor forward(const std::vector<int64_t>& indices) { return embedding(weight, indices); }
    Tensor forward(const Tensor& indices) override;  // indices stored as floats; result [..., dim]
    std::string name() const override;
    Tensor weight;
private:
    int64_t n_, d_;
};

class Dropout : public Module {
public:
    explicit Dropout(float p = 0.5f) : p_(p) {}
    Tensor forward(const Tensor& x) override { return dropout(x, p_, is_training()); }
    std::string name() const override;
private:
    float p_;
};

class Flatten : public Module {
public:
    explicit Flatten(int64_t start_dim = 1) : start_(start_dim) {}
    Tensor forward(const Tensor& x) override { return x.flatten(start_); }
    std::string name() const override { return "Flatten(start_dim=" + std::to_string(start_) + ")"; }
private:
    int64_t start_;
};

#define TT_ACTIVATION(Name, expr)                                        \
    class Name : public Module {                                         \
    public:                                                              \
        Tensor forward(const Tensor& x) override { return expr; }        \
        std::string name() const override { return #Name "()"; }         \
    };
TT_ACTIVATION(ReLU, relu(x))
TT_ACTIVATION(GELU, gelu(x))
TT_ACTIVATION(SiLU, silu(x))
TT_ACTIVATION(Tanh, tanh(x))
TT_ACTIVATION(Sigmoid, sigmoid(x))
#undef TT_ACTIVATION

class LeakyReLU : public Module {
public:
    explicit LeakyReLU(float slope = 0.01f) : slope_(slope) {}
    Tensor forward(const Tensor& x) override { return leaky_relu(x, slope_); }
    std::string name() const override;
private:
    float slope_;
};

class Sequential : public Module {
public:
    Sequential() = default;
    template <class... Ms>
    explicit Sequential(std::shared_ptr<Ms>... ms) {
        (add(std::move(ms)), ...);
    }
    template <class M>
    std::shared_ptr<M> add(std::shared_ptr<M> m) {
        layers_.push_back(m);
        return register_module(std::to_string(layers_.size() - 1), std::move(m));
    }
    Tensor forward(const Tensor& x) override;
    std::string name() const override { return "Sequential"; }
    size_t size() const { return layers_.size(); }
    const ModulePtr& operator[](size_t i) const { return layers_.at(i); }

private:
    std::vector<ModulePtr> layers_;
};

std::ostream& operator<<(std::ostream& os, const Module& m);

}  // namespace tt::nn
