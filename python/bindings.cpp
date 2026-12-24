// Python bindings. Tensors are exposed for both dtypes; layers and optimizers for
// float32, the only dtype they exist in.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "tinytorch/tinytorch.h"

namespace py = pybind11;
using namespace tt;
using namespace py::literals;
using Dims = std::vector<int64_t>;
using Pair = std::array<int64_t, 2>;

namespace {

template <class T>
TensorT<T> from_numpy(const py::array_t<T, py::array::c_style | py::array::forcecast>& a, bool requires_grad) {
    Shape s(a.shape(), a.shape() + a.ndim());
    TensorT<T> t = TensorT<T>::empty(s);
    std::copy_n(a.data(), t.numel(), t.data());
    return t.requires_grad_(requires_grad);
}

// A read-only view that keeps the tensor alive. Read-only because writes would
// bypass the version counters that protect saved tensors.
template <class T>
py::array to_numpy(const TensorT<T>& t) {
    std::vector<py::ssize_t> strides;
    for (int64_t s : t.strides()) strides.push_back(py::ssize_t(s) * py::ssize_t(sizeof(T)));
    auto* keep = new TensorT<T>(t.detach());
    py::capsule owner(keep, [](void* p) { delete static_cast<TensorT<T>*>(p); });
    py::array_t<T> a(std::vector<py::ssize_t>(t.shape().begin(), t.shape().end()), strides, t.data(), owner);
    a.attr("setflags")("write"_a = false);
    return a;
}

template <class T>
TensorT<T> get_item(TensorT<T> t, const py::object& key) {
    const py::tuple keys = py::isinstance<py::tuple>(key) ? key.cast<py::tuple>() : py::make_tuple(key);
    int64_t dim = 0;
    for (auto k : keys) {
        if (dim >= t.dim()) throw py::index_error("too many indices");
        if (py::isinstance<py::slice>(k)) {
            py::ssize_t start, stop, step, n;
            if (!k.cast<py::slice>().compute(py::ssize_t(t.size(dim)), &start, &stop, &step, &n)) throw py::error_already_set();
            if (step <= 0) throw py::value_error("slice step must be positive");
            t = t.slice(dim, start, std::max(start, stop), step);
            ++dim;
        } else {
            int64_t i = k.cast<int64_t>();
            if (i < 0) i += t.size(dim);
            if (i < 0 || i >= t.size(dim)) throw py::index_error("index out of range");
            t = t.select(dim, i);
        }
    }
    return t;
}

template <class T>
void bind_dtype(py::module_& m, const char* name, const char* np) {
    using X = TensorT<T>;
    using Fn = TensorFn<T>;
    using P = X (X::*)(const Shape&) const;
    py::class_<X> c(m, name);
    c.def(py::init(&from_numpy<T>), "data"_a, "requires_grad"_a = false, "Copies any array-like.")
        .def("numpy", &to_numpy<T>, "Read-only NumPy view of the same memory.")
        .def("__array__", [](const X& t, const py::object& dtype, const py::object& copy) -> py::object {
            py::object a = to_numpy<T>(t);
            if (!dtype.is_none()) a = a.attr("astype")(dtype);
            return !copy.is_none() && copy.cast<bool>() ? a.attr("copy")() : a;
        }, "dtype"_a = py::none(), "copy"_a = py::none())
        .def_property_readonly("shape", [](const X& t) { return py::tuple(py::cast(Dims(t.shape()))); })
        .def_property_readonly("ndim", &X::dim)
        .def_property_readonly("dtype", [np](const X&) { return std::string(np); })
        .def_property_readonly("grad", [](const X& t) -> std::optional<X> {
            const X g = t.grad();
            return g.defined() ? std::optional<X>(g) : std::nullopt;
        })
        .def_property("requires_grad", &X::requires_grad, [](X& t, bool on) { t.requires_grad_(on); })
        .def("numel", &X::numel)
        .def("item", &X::item)
        .def("backward", [](const X& t, const std::optional<X>& g, bool retain) { t.backward(g.value_or(X()), retain); },
             "grad"_a = py::none(), "retain_graph"_a = false)
        .def("zero_grad", &X::zero_grad)
        .def("detach", &X::detach)
        .def("clone", &X::clone)
        .def("reshape", P(&X::reshape))
        .def("transpose", &X::transpose)
        .def("permute", &X::permute)
        .def("expand", P(&X::expand))
        .def("unsqueeze", &X::unsqueeze)
        .def("squeeze", [](const X& t, int64_t d) { return t.squeeze(d); })
        .def("copy_", &X::copy_, py::return_value_policy::reference_internal)
        .def("__getitem__", &get_item<T>)
        .def("__len__", [](const X& t) {
            if (t.dim() == 0) throw py::type_error("len() of a 0-d tensor");
            return t.size(0);
        })
        .def("__float__", [](const X& t) { return double(t.item()); })
        .def("__repr__", &X::to_string)
        .def("__matmul__", [](const X& a, const X& b) { return matmul(a, b); })
        .def("__neg__", [](const X& a) { return neg(a); })
        .def("__pow__", [](const X& a, T p) { return pow(a, p); })
        .def("__add__", [](const X& a, const X& b) { return add(a, b); }, py::is_operator())
        .def("__sub__", [](const X& a, const X& b) { return sub(a, b); }, py::is_operator())
        .def("__mul__", [](const X& a, const X& b) { return mul(a, b); }, py::is_operator())
        .def("__truediv__", [](const X& a, const X& b) { return div(a, b); }, py::is_operator())
        .def("__add__", [](const X& a, T s) { return add_scalar(a, s); }, py::is_operator())
        .def("__radd__", [](const X& a, T s) { return add_scalar(a, s); }, py::is_operator())
        .def("__sub__", [](const X& a, T s) { return add_scalar(a, T(-s)); }, py::is_operator())
        .def("__rsub__", [](const X& a, T s) { return rsub_scalar(a, s); }, py::is_operator())
        .def("__mul__", [](const X& a, T s) { return mul_scalar(a, s); }, py::is_operator())
        .def("__rmul__", [](const X& a, T s) { return mul_scalar(a, s); }, py::is_operator())
        .def("__truediv__", [](const X& a, T s) { return a / s; }, py::is_operator())
        .def("__rtruediv__", [](const X& a, T s) { return rdiv_scalar(a, s); }, py::is_operator());
    // NumPy must not try to broadcast itself over a Tensor in `array * tensor`.
    c.attr("__array_ufunc__") = py::none();

    const auto opt = [](const std::optional<X>& t) { return t.value_or(X()); };
    using U = X (*)(const X&);
    for (auto& [n, f] : std::vector<std::pair<const char*, U>>{{"exp", exp<T>}, {"log", log<T>}, {"sqrt", sqrt<T>}, {"abs", abs<T>}, {"square", square<T>},
             {"sin", sin<T>}, {"cos", cos<T>}, {"relu", relu<T>}, {"gelu", gelu<T>}, {"silu", silu<T>}, {"sigmoid", sigmoid<T>}, {"tanh", tanh<T>}}) {
        m.def(n, f);
        c.def(n, f);
    }
    using Red = X (*)(const X&, const Dims&, bool);
    for (auto& [n, all, some] : std::vector<std::tuple<const char*, U, Red>>{{"sum", sum<T>, sum<T>}, {"mean", mean<T>, mean<T>}}) {
        for (auto def : {0, 1}) {
            auto f = [all = all, some = some](const X& t, const std::optional<Dims>& d, bool keep) { return d ? some(t, *d, keep) : all(t); };
            if (def) m.def(n, f, "x"_a, "dims"_a = py::none(), "keepdim"_a = false);
            else c.def(n, f, "dims"_a = py::none(), "keepdim"_a = false);
        }
    }
    m.def("maximum", maximum<T>);
    m.def("minimum", minimum<T>);
    m.def("var", var<T>, "x"_a, "dims"_a, "keepdim"_a = false, "unbiased"_a = false);
    m.def("logsumexp", logsumexp<T>, "x"_a, "dim"_a, "keepdim"_a = false);
    m.def("cat", cat<T>, "tensors"_a, "dim"_a = 0);
    m.def("stack", stack<T>, "tensors"_a, "dim"_a = 0);
    m.def("where", where<T>);
    m.def("matmul", matmul<T>);
    m.def("einsum", einsum<T>);
    m.def("softmax", softmax<T>, "x"_a, "dim"_a);
    m.def("log_softmax", log_softmax<T>, "x"_a, "dim"_a);
    m.def("cross_entropy", cross_entropy<T>, "logits"_a, "targets"_a, "label_smoothing"_a = T(0));
    m.def("mse_loss", mse_loss<T>);
    m.def("embedding", embedding<T>);
    m.def("rotary", rotary<T>, "x"_a, "offset"_a = 0, "base"_a = 10000.0);
    m.def("linear", [opt](const X& x, const X& w, const std::optional<X>& b) { return linear(x, w, opt(b)); }, "x"_a, "weight"_a, "bias"_a = py::none());
    m.def("layer_norm", [opt](const X& x, const std::optional<X>& w, const std::optional<X>& b, T e) { return layer_norm(x, opt(w), opt(b), e); },
          "x"_a, "weight"_a = py::none(), "bias"_a = py::none(), "eps"_a = T(1e-5));
    m.def("rms_norm", [opt](const X& x, const std::optional<X>& w, T e) { return rms_norm(x, opt(w), e); }, "x"_a, "weight"_a = py::none(), "eps"_a = T(1e-6));
    m.def("max_pool2d", max_pool2d<T>, "x"_a, "kernel"_a, "stride"_a = 0);
    m.def("avg_pool2d", avg_pool2d<T>, "x"_a, "kernel"_a, "stride"_a = 0);
    m.def("conv2d", [opt](const X& x, const X& w, const std::optional<X>& b, Pair s, Pair p, Pair d, int64_t g) {
        return conv2d(x, w, opt(b), Conv2dOptions{s, p, d, g});
    }, "x"_a, "weight"_a, "bias"_a = py::none(), "stride"_a = Pair{1, 1}, "padding"_a = Pair{0, 0}, "dilation"_a = Pair{1, 1}, "groups"_a = 1);
    m.def("conv_transpose2d", [opt](const X& x, const X& w, const std::optional<X>& b, Pair s, Pair p, Pair op, Pair d, int64_t g) {
        return conv_transpose2d(x, w, opt(b), Conv2dOptions{s, p, d, g}, op);
    }, "x"_a, "weight"_a, "bias"_a = py::none(), "stride"_a = Pair{1, 1}, "padding"_a = Pair{0, 0}, "output_padding"_a = Pair{0, 0},
          "dilation"_a = Pair{1, 1}, "groups"_a = 1);
    m.def("conv1d", [opt](const X& x, const X& w, const std::optional<X>& b, int64_t s, int64_t p, int64_t d, int64_t g) {
        return conv1d(x, w, opt(b), s, p, d, g);
    }, "x"_a, "weight"_a, "bias"_a = py::none(), "stride"_a = 1, "padding"_a = 0, "dilation"_a = 1, "groups"_a = 1);
    m.def("attention", [opt](const X& q, const X& k, const X& v, bool causal, const std::optional<X>& mask) {
        return attention(q, k, v, {.causal = causal}, opt(mask));
    }, "q"_a, "k"_a, "v"_a, "causal"_a = false, "key_mask"_a = py::none(), "Exact attention in O(T) memory.");

    m.def("grad", [](const std::vector<X>& out, const std::vector<X>& in, const std::vector<X>& g, bool create, bool retain, bool unused) {
        std::vector<std::optional<X>> r;
        for (auto& t : grad<T>(out, in, g, {.create_graph = create, .retain_graph = retain, .allow_unused = unused}))
            r.push_back(t.defined() ? std::optional<X>(t) : std::nullopt);
        return r;
    }, "outputs"_a, "inputs"_a, "grad_outputs"_a = std::vector<X>{}, "create_graph"_a = false, "retain_graph"_a = false,
          "allow_unused"_a = false, "Gradients of the outputs; None for an unused input if allowed.");
    m.def("vjp", [](const Fn& f, const X& x, const X& v) { return vjp<T>(f, x, v); });
    m.def("jvp", [](const Fn& f, const X& x, const X& v) { return jvp<T>(f, x, v); });
    m.def("hvp", [](const Fn& f, const X& x, const X& v, bool rr) {
        return hvp<T>(f, x, v, rr ? HvpMode::ReverseOverReverse : HvpMode::ForwardOverReverse);
    }, "f"_a, "x"_a, "v"_a, "reverse_over_reverse"_a = false);
    m.def("jacobian", [](const Fn& f, const X& x) { return jacobian<T>(f, x); });
    m.def("hessian", [](const Fn& f, const X& x) { return hessian<T>(f, x); });

    py::class_<Compiled<T>>(m, (std::string("Compiled") + name).c_str())
        .def("__call__", [](const Compiled<T>& f, const std::vector<X>& in) {
            py::gil_scoped_release nogil;
            return f(in);
        })
        .def("ir", &Compiled<T>::ir)
        .def("profile", [](const Compiled<T>& f, const std::vector<X>& in, int repeats) {
            std::vector<py::dict> out;
            for (auto& e : f.profile(in, repeats))
                out.push_back(py::dict("name"_a = e.name, "shape"_a = Dims(e.shape), "microseconds"_a = e.microseconds, "live_bytes"_a = e.live_bytes));
            return out;
        }, "inputs"_a, "repeats"_a = 5)
        .def("chrome_trace", [](const Compiled<T>& f, const std::vector<X>& in, int repeats) { return chrome_trace(f.profile(in, repeats)); },
             "inputs"_a, "repeats"_a = 5)
        .def("dot", &Compiled<T>::dot)
        .def_property_readonly("stats", [](const Compiled<T>& f) {
            const CompileStats& s = f.stats();
            return py::dict("captured_ops"_a = s.captured_ops, "instructions"_a = s.instructions, "fused_ops"_a = s.fused_ops,
                            "fused_groups"_a = s.fused_groups, "arena_bytes"_a = s.arena_bytes, "live_peak_bytes"_a = s.live_peak_bytes,
                            "total_bytes"_a = s.total_bytes, "in_place"_a = s.in_place, "schedule_optimal"_a = s.schedule_optimal);
        });
    m.def("compile", [](const MultiFn<T>& f, const std::vector<X>& in, bool fuse, const std::string& schedule) {
        CompileOptions o{.fuse = fuse};
        if (schedule == "greedy") o.schedule = ScheduleKind::Greedy;
        else if (schedule == "min_peak") o.schedule = ScheduleKind::MinPeak;
        else if (schedule != "program") throw py::value_error("schedule must be program, greedy or min_peak");
        return compile<T>(f, in, o);
    }, "f"_a, "example"_a, "fuse"_a = true, "schedule"_a = "program");
}

template <class M, class... A>
py::class_<M, nn::Module, std::shared_ptr<M>> layer(py::module_& m, const char* name) {
    return py::class_<M, nn::Module, std::shared_ptr<M>>(m, name);
}

nn::SamplingOptions sampling(int64_t n, double temp, int64_t k, double p, double rep, uint64_t seed, std::vector<int64_t> stop) {
    return {.max_new_tokens = n, .temperature = temp, .top_k = k, .top_p = p, .repetition_penalty = rep, .seed = seed, .stop = std::move(stop)};
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    py::register_exception<Error>(m, "Error", PyExc_RuntimeError);
    bind_dtype<float>(m, "Tensor", "float32");
    bind_dtype<double>(m, "TensorD", "float64");
    m.def("manual_seed", &manual_seed);
    m.def("grad_enabled", &GradMode::enabled);
    m.def("set_grad_enabled", &GradMode::set_enabled);

    py::module_ n = m.def_submodule("nn");
    py::class_<nn::Module, std::shared_ptr<nn::Module>>(n, "Module")
        .def("__call__", [](nn::Module& x, const Tensor& t) { return x.forward(t); })
        .def("parameters", &nn::Module::parameters)
        .def("named_parameters", &nn::Module::named_parameters)
        .def("named_buffers", &nn::Module::named_buffers)
        .def("train", &nn::Module::train, "on"_a = true)
        .def("eval", &nn::Module::eval)
        .def("zero_grad", &nn::Module::zero_grad)
        .def("save", &nn::Module::save)
        .def("load", &nn::Module::load)
        .def("__repr__", &nn::Module::name);
    layer<nn::Linear>(n, "Linear").def(py::init<int64_t, int64_t, bool>(), "in_features"_a, "out_features"_a, "bias"_a = true);
    layer<nn::Conv2d>(n, "Conv2d").def(py::init([](int64_t i, int64_t o, Pair k, Pair s, Pair p, Pair d, int64_t g, bool b) {
        return std::make_shared<nn::Conv2d>(i, o, k, Conv2dOptions{s, p, d, g}, b);
    }), "in_channels"_a, "out_channels"_a, "kernel"_a, "stride"_a = Pair{1, 1}, "padding"_a = Pair{0, 0}, "dilation"_a = Pair{1, 1}, "groups"_a = 1, "bias"_a = true);
    layer<nn::BatchNorm>(n, "BatchNorm").def(py::init<int64_t, float, float>(), "channels"_a, "eps"_a = 1e-5f, "momentum"_a = 0.1f);
    layer<nn::GroupNorm>(n, "GroupNorm").def(py::init<int64_t, int64_t, float>(), "groups"_a, "channels"_a, "eps"_a = 1e-5f);
    layer<nn::LayerNorm>(n, "LayerNorm").def(py::init<int64_t, float>(), "dim"_a, "eps"_a = 1e-5f);
    layer<nn::Dropout>(n, "Dropout").def(py::init<float>(), "p"_a = 0.5f);
    layer<nn::ReLU>(n, "ReLU").def(py::init<>());
    layer<nn::GELU>(n, "GELU").def(py::init<>());
    layer<nn::Tanh>(n, "Tanh").def(py::init<>());
    layer<nn::Recurrent>(n, "Recurrent").def(py::init([](const std::string& kind, int64_t i, int64_t h, int64_t l) {
        if (kind != "rnn" && kind != "gru" && kind != "lstm") throw py::value_error("kind must be rnn, gru or lstm");
        return std::make_shared<nn::Recurrent>(kind == "rnn" ? nn::RnnKind::Tanh : kind == "gru" ? nn::RnnKind::GRU : nn::RnnKind::LSTM, i, h, l);
    }), "kind"_a, "input"_a, "hidden"_a, "layers"_a = 1)
        .def("run", [](nn::Recurrent& r, const Tensor& x, std::vector<Tensor> state) {
            Tensor y = r.forward(x, state);
            return std::pair{y, state};
        }, "x"_a, "state"_a = std::vector<Tensor>{}, "(outputs, final state)");
    layer<nn::Sequential>(n, "Sequential").def(py::init([](const py::args& a) {
        auto s = std::make_shared<nn::Sequential>();
        for (auto l : a) s->add(l.cast<nn::ModulePtr>());
        return s;
    }));

    py::class_<nn::TransformerConfig>(n, "TransformerConfig").def(py::init([](const py::kwargs& kw) {
        nn::TransformerConfig c;
        const py::object o = py::cast(&c, py::return_value_policy::reference);
        for (auto [k, v] : kw) o.attr(k) = v;
        return c;
    }))
#define F(f) .def_readwrite(#f, &nn::TransformerConfig::f)
        F(vocab_size) F(dim) F(layers) F(heads) F(kv_heads) F(hidden) F(max_len) F(norm_eps) F(rope_base) F(dropout) F(rms_norm) F(swiglu)
        F(rotary) F(bias) F(tie_embeddings);
#undef F
    layer<nn::TransformerLM>(n, "TransformerLM").def(py::init<const nn::TransformerConfig&>())
        .def("logits", [](nn::TransformerLM& t, const Dims& tok, int64_t b) { return t.forward(tok, b); }, "tokens"_a, "batch"_a = 1)
        .def("loss", &nn::TransformerLM::loss, "tokens"_a, "targets"_a, "batch"_a = 1)
        .def("quantize_int8", &nn::TransformerLM::quantize_int8);
    n.def("load_pretrained", &nn::load_pretrained);
    n.def("generate", [](nn::TransformerLM& t, const std::vector<Dims>& prompts, int64_t max_new, double temp, int64_t k, double p, double rep, uint64_t seed, Dims stop) {
        const auto o = sampling(max_new, temp, k, p, rep, seed, std::move(stop));
        py::gil_scoped_release nogil;
        return nn::generate(t, prompts, o);
    }, "model"_a, "prompts"_a, "max_new_tokens"_a = 32, "temperature"_a = 0.0, "top_k"_a = 0, "top_p"_a = 1.0, "repetition_penalty"_a = 1.0, "seed"_a = 0, "stop"_a = Dims{});

    py::class_<nn::Engine>(n, "Engine", "Continuous batching with a paged, prefix-sharing KV cache.")
        .def(py::init([](nn::TransformerLM& t, int64_t page, int64_t pages, int64_t rows, int64_t running, bool prefix) {
            return std::make_unique<nn::Engine>(t, nn::EngineOptions{page, pages, rows, running, prefix});
        }), py::keep_alive<1, 2>(), "model"_a, "page_size"_a = 16, "pages"_a = 256, "max_batch_tokens"_a = 256, "max_running"_a = 64, "prefix_cache"_a = true)
        .def("submit", [](nn::Engine& e, Dims prompt, int64_t max_new, double temp, int64_t k, double p, double rep, uint64_t seed, Dims stop) {
            return e.submit(std::move(prompt), sampling(max_new, temp, k, p, rep, seed, std::move(stop)));
        }, "prompt"_a, "max_new_tokens"_a = 32, "temperature"_a = 0.0, "top_k"_a = 0, "top_p"_a = 1.0, "repetition_penalty"_a = 1.0, "seed"_a = 0, "stop"_a = Dims{})
        .def("cancel", &nn::Engine::cancel)
        .def("step", [](nn::Engine& e) {
            std::vector<std::tuple<int64_t, int64_t, bool>> out;
            for (auto& ev : e.step()) out.emplace_back(ev.request, ev.token, ev.finished);
            return out;
        }, "[(request, token, finished)]")
        .def("run", &nn::Engine::run)
        .def("idle", &nn::Engine::idle)
        .def_property_readonly("stats", [](const nn::Engine& e) {
            const auto& s = e.stats();
            return py::dict("steps"_a = s.steps, "computed_tokens"_a = s.computed_tokens, "reused_tokens"_a = s.reused_tokens,
                            "preemptions"_a = s.preemptions, "evictions"_a = s.evictions, "peak_pages"_a = s.peak_pages);
        });

    py::module_ o = m.def_submodule("optim");
    py::class_<optim::Optimizer>(o, "Optimizer")
        .def("step", &optim::Optimizer::step)
        .def("zero_grad", &optim::Optimizer::zero_grad)
        .def("configure", &optim::Optimizer::configure, "params"_a, "lr_scale"_a = 1.0, "weight_decay"_a = py::none())
        .def_property("lr", &optim::Optimizer::lr, &optim::Optimizer::set_lr);
    using Ps = std::vector<Tensor>;
    py::class_<optim::SGD, optim::Optimizer>(o, "SGD").def(py::init([](Ps p, double lr, double mu, double wd, bool nesterov) {
        optim::SGDOptions s;
        s.lr = lr, s.momentum = mu, s.weight_decay = wd, s.nesterov = nesterov;
        return std::make_unique<optim::SGD>(std::move(p), s);
    }), "params"_a, "lr"_a = 0.01, "momentum"_a = 0.0, "weight_decay"_a = 0.0, "nesterov"_a = false);
    const auto adam = [](double lr, double b1, double b2, double eps, double wd, bool ams) {
        optim::AdamOptions s;
        s.lr = lr, s.beta1 = b1, s.beta2 = b2, s.eps = eps, s.weight_decay = wd, s.amsgrad = ams;
        return s;
    };
    py::class_<optim::Adam, optim::Optimizer> a(o, "Adam");
    a.def(py::init([adam](Ps p, double lr, double b1, double b2, double eps, double wd, bool ams) {
        return std::make_unique<optim::Adam>(std::move(p), adam(lr, b1, b2, eps, wd, ams));
    }), "params"_a, "lr"_a = 1e-3, "beta1"_a = 0.9, "beta2"_a = 0.999, "eps"_a = 1e-8, "weight_decay"_a = 0.0, "amsgrad"_a = false);
    py::class_<optim::AdamW, optim::Adam>(o, "AdamW").def(py::init([adam](Ps p, double lr, double b1, double b2, double eps, double wd, bool ams) {
        return std::make_unique<optim::AdamW>(std::move(p), adam(lr, b1, b2, eps, wd, ams));
    }), "params"_a, "lr"_a = 1e-3, "beta1"_a = 0.9, "beta2"_a = 0.999, "eps"_a = 1e-8, "weight_decay"_a = 0.01, "amsgrad"_a = false);
    py::class_<optim::RMSprop, optim::Optimizer>(o, "RMSprop").def(py::init([](Ps p, double lr, double al, double eps, double wd, double mu, bool c) {
        return std::make_unique<optim::RMSprop>(std::move(p), optim::RMSpropOptions{lr, al, eps, wd, mu, c});
    }), "params"_a, "lr"_a = 0.01, "alpha"_a = 0.99, "eps"_a = 1e-8, "weight_decay"_a = 0.0, "momentum"_a = 0.0, "centered"_a = false);
    py::class_<optim::Adagrad, optim::Optimizer>(o, "Adagrad").def(py::init([](Ps p, double lr, double d, double eps, double wd, double init) {
        return std::make_unique<optim::Adagrad>(std::move(p), optim::AdagradOptions{lr, d, eps, wd, init});
    }), "params"_a, "lr"_a = 0.01, "lr_decay"_a = 0.0, "eps"_a = 1e-10, "weight_decay"_a = 0.0, "initial_accumulator"_a = 0.0);
    py::class_<optim::Lion, optim::Optimizer>(o, "Lion").def(py::init([](Ps p, double lr, double b1, double b2, double wd) {
        return std::make_unique<optim::Lion>(std::move(p), optim::LionOptions{lr, b1, b2, wd});
    }), "params"_a, "lr"_a = 1e-4, "beta1"_a = 0.9, "beta2"_a = 0.99, "weight_decay"_a = 0.0);
    o.def("no_decay_parameters", &optim::no_decay_parameters);
    o.def("clip_grad_norm", &optim::clip_grad_norm);
    o.def("save_checkpoint", &optim::save_checkpoint);
    o.def("load_checkpoint", &optim::load_checkpoint);
}
