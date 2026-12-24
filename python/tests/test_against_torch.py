"""TinyTorch against PyTorch: values, gradients and second derivatives.

Skipped without PyTorch. Double precision wherever the op exists in it, so that
the tolerances test the formulas and not the rounding.
"""

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

import tinytorch as tt  # noqa: E402

torch.set_num_threads(1)


def rand(*shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def close(a, b, rtol=1e-9, atol=1e-10):
    b = b.detach().numpy() if isinstance(b, torch.Tensor) else b
    np.testing.assert_allclose(np.asarray(a), b, rtol=rtol, atol=atol)


def check(ours, theirs, *arrays, second=True):
    """Value, vector-Jacobian products and Hessian-vector products of f(*arrays)."""
    a = [tt.tensor(x, True, "float64") for x in arrays]
    b = [torch.tensor(x, requires_grad=True) for x in arrays]
    ya, yb = ours(*a), theirs(*b)
    close(ya, yb)
    u = rand(*yb.shape, seed=99)
    ga = tt.grad([ya], a, [tt.tensor(u, dtype="float64")], create_graph=second)
    gb = torch.autograd.grad(yb, b, torch.tensor(u), create_graph=second)
    for x, y in zip(ga, gb):
        close(x, y)
    if second:
        vs = [rand(*x.shape, seed=50 + i) for i, x in enumerate(arrays)]
        sa = sum(((g * tt.tensor(v, dtype="float64")).sum() for g, v in zip(ga, vs)), start=tt.tensor(0.0, dtype="float64"))
        sb = sum((g * torch.tensor(v)).sum() for g, v in zip(gb, vs))
        ha = tt.grad([sa], a, allow_unused=True)
        hb = torch.autograd.grad(sb, b, allow_unused=True, materialize_grads=True)
        for x, y in zip(ha, hb):
            close(np.zeros(y.shape) if x is None else x, y, rtol=1e-8, atol=1e-9)


CONVS = [
    dict(stride=s, padding=p, dilation=d, groups=g)
    for s, p, d, g in itertools.product([(1, 1), (2, 1), (3, 2)], [(0, 0), (1, 2)], [(1, 1), (2, 1)], [1, 2, 4])
]


@pytest.mark.parametrize("opt", CONVS, ids=str)
def test_conv2d(opt):
    x, w, b = rand(2, 4, 9, 8), rand(8, 4 // opt["groups"], 3, 2, seed=1), rand(8, seed=2)
    check(lambda x, w, b: tt.conv2d(x, w, b, **opt) ** 2, lambda x, w, b: F.conv2d(x, w, b, **opt) ** 2, x, w, b)


@pytest.mark.parametrize("opt", CONVS, ids=str)
def test_conv_transpose2d(opt):
    op = tuple(max(s, d) - 1 for s, d in zip(opt["stride"], opt["dilation"]))
    x, w, b = rand(2, 4, 5, 4), rand(4, 8 // opt["groups"], 3, 2, seed=1), rand(8, seed=2)
    check(
        lambda x, w, b: tt.conv_transpose2d(x, w, b, output_padding=op, **opt) ** 2,
        lambda x, w, b: F.conv_transpose2d(x, w, b, output_padding=op, **opt) ** 2,
        x, w, b,
    )


@pytest.mark.parametrize("groups", [1, 2])
def test_conv1d(groups):
    opt = dict(stride=2, padding=3, dilation=2, groups=groups)
    check(lambda x, w: tt.conv1d(x, w, **opt) ** 2, lambda x, w: F.conv1d(x, w, **opt) ** 2, rand(2, 4, 15), rand(6, 4 // groups, 3, seed=1))


@pytest.mark.parametrize("causal", [False, True])
def test_attention_to_second_order(causal):
    # PyTorch's math backend builds the T x T matrix; ours never does.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        check(
            lambda q, k, v: tt.attention(q, k, v, causal=causal),
            lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=causal),
            rand(2, 3, 70, 8), rand(2, 3, 70, 8, seed=1), rand(2, 3, 70, 8, seed=2),
        )


UNARY = {
    "exp": torch.exp, "sin": torch.sin, "cos": torch.cos, "tanh": torch.tanh, "sigmoid": torch.sigmoid,
    "silu": F.silu, "gelu": lambda x: F.gelu(x, approximate="tanh"), "square": torch.square,
}


@pytest.mark.parametrize("name", UNARY)
def test_unary(name):
    check(getattr(tt, name), UNARY[name], rand(4, 7) * 3)


def test_norms_and_losses():
    x, w, b = rand(5, 6), rand(6, seed=1), rand(6, seed=2)
    check(lambda x, w, b: tt.layer_norm(x, w, b), lambda x, w, b: F.layer_norm(x, (6,), w, b), x, w, b)
    check(lambda x, w: tt.rms_norm(x, w), lambda x, w: F.rms_norm(x, (6,), w, eps=1e-6), x, w)
    t = [0, 5, 2, 2, 1]
    check(lambda x: tt.cross_entropy(x, t, 0.1), lambda x: F.cross_entropy(x, torch.tensor(t), label_smoothing=0.1), x)
    check(lambda x: tt.softmax(x, 0), lambda x: torch.softmax(x, 0), x)


def test_forward_mode():
    w = rand(6, 6, seed=3)
    x, v = rand(4, 6), rand(4, 6, seed=1)
    ours = lambda x: tt.softmax(tt.tanh(x @ tt.tensor(w, dtype="float64")), -1)  # noqa: E731
    theirs = lambda x: torch.softmax(torch.tanh(x @ torch.tensor(w)), -1)  # noqa: E731
    a = tt.jvp(ours, tt.tensor(x, dtype="float64"), tt.tensor(v, dtype="float64"))
    b = torch.func.jvp(theirs, (torch.tensor(x),), (torch.tensor(v),))
    close(a[0], b[0])
    close(a[1], b[1])


# ------------------------------------------------------------------ layers (float32)


def copy_weights(ours, theirs):
    mine = dict(ours.named_parameters())
    ref = dict(theirs.named_parameters())
    assert mine.keys() == ref.keys()
    with tt.no_grad():
        for k, p in ref.items():
            mine[k].copy_(tt.tensor(p.detach().numpy()))
    return mine, ref


def compare_layer(ours, theirs, x, call=lambda m, x: m(x)):
    mine, ref = copy_weights(ours, theirs)
    xa, xb = tt.tensor(x, True), torch.tensor(x, dtype=torch.float32, requires_grad=True)
    ya, yb = call(ours, xa), call(theirs, xb)
    close(ya, yb, 1e-4, 1e-5)
    (ya**2).sum().backward()
    (yb**2).sum().backward()
    close(xa.grad, xb.grad, 1e-3, 1e-4)
    for k in ref:
        close(mine[k].grad, ref[k].grad, 1e-3, 1e-4)


def test_batch_norm():
    ours, theirs = tt.nn.BatchNorm(3), torch.nn.BatchNorm2d(3)
    for s in range(3):
        compare_layer(ours, theirs, rand(4, 3, 5, 2, seed=s))
    stats = dict(ours.named_buffers())
    close(stats["running_mean"], theirs.running_mean, 1e-5, 1e-6)
    close(stats["running_var"], theirs.running_var, 1e-5, 1e-6)
    ours.eval(), theirs.eval()
    for p in ours.parameters():
        p.zero_grad()
    theirs.zero_grad()
    compare_layer(ours, theirs, rand(4, 3, 5, 2, seed=9))


@pytest.mark.parametrize("groups", [1, 2, 6])
def test_group_norm(groups):
    compare_layer(tt.nn.GroupNorm(groups, 6), torch.nn.GroupNorm(groups, 6), rand(3, 6, 4, 5))


@pytest.mark.parametrize("kind,cls", [("rnn", torch.nn.RNN), ("gru", torch.nn.GRU), ("lstm", torch.nn.LSTM)])
@pytest.mark.parametrize("layers", [1, 3])
def test_recurrent(kind, cls, layers):
    ours, theirs = tt.nn.Recurrent(kind, 5, 7, layers), cls(5, 7, layers)
    compare_layer(ours, theirs, rand(6, 2, 5), lambda m, x: m(x) if isinstance(x, tt.Tensor) else m(x)[0])
    x = rand(6, 2, 5, seed=4).astype(np.float32)
    _, state = ours.run(tt.tensor(x))
    s = theirs(torch.tensor(x))[1]
    s = torch.cat(s) if kind == "lstm" else s
    close(np.stack(state), s, 1e-4, 1e-5)
    # Running in two pieces with the state carried over is the same.
    first, mid = ours.run(tt.tensor(x[:2]))
    rest, _ = ours.run(tt.tensor(x[2:]), mid)
    close(np.concatenate([first, rest]), np.asarray(ours(tt.tensor(x))), 1e-5, 1e-6)


# ------------------------------------------------------------------ optimizers

O = torch.optim
OPTIMIZERS = {
    "sgd": (lambda p: tt.optim.SGD(p, 0.1, 0.9, 0.01, True), lambda p: O.SGD(p, 0.1, 0.9, weight_decay=0.01, nesterov=True)),
    "adam": (lambda p: tt.optim.Adam(p, 0.05, weight_decay=0.1, amsgrad=True), lambda p: O.Adam(p, 0.05, weight_decay=0.1, amsgrad=True)),
    "adamw": (lambda p: tt.optim.AdamW(p, 0.05), lambda p: O.AdamW(p, 0.05)),
    "rmsprop": (lambda p: tt.optim.RMSprop(p, 0.02), lambda p: O.RMSprop(p, 0.02)),
    "rmsprop-full": (
        lambda p: tt.optim.RMSprop(p, 0.02, 0.9, weight_decay=0.1, momentum=0.8, centered=True),
        lambda p: O.RMSprop(p, 0.02, 0.9, weight_decay=0.1, momentum=0.8, centered=True),
    ),
    "adagrad": (
        lambda p: tt.optim.Adagrad(p, 0.1, 0.05, weight_decay=0.1, initial_accumulator=0.2),
        lambda p: O.Adagrad(p, 0.1, 0.05, weight_decay=0.1, initial_accumulator_value=0.2),
    ),
}


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_optimizer(name):
    x0, target = rand(4, 5), rand(4, 5, seed=1)
    a, b = tt.tensor(x0, True), torch.tensor(x0, dtype=torch.float32, requires_grad=True)
    oa, ob = OPTIMIZERS[name][0]([a]), OPTIMIZERS[name][1]([b])
    ta, tb = tt.tensor(target), torch.tensor(target, dtype=torch.float32)
    for _ in range(30):
        oa.zero_grad(), ob.zero_grad()
        ((a - ta) ** 4).sum().backward()
        ((b - tb) ** 4).sum().backward()
        oa.step(), ob.step()
    close(a, b, 1e-4, 1e-5)


def test_lion():
    """PyTorch has no Lion; this is the update from the paper, written out."""
    x0 = rand(6).astype(np.float32)
    a, w, m = tt.tensor(x0, True), x0.astype(np.float64), np.zeros(6)
    opt = tt.optim.Lion([a], lr=0.01, weight_decay=0.1)
    for _ in range(20):
        opt.zero_grad()
        (a**4).sum().backward()
        opt.step()
        g = 4 * w**3
        w = w - 0.01 * (np.sign(0.9 * m + 0.1 * g) + 0.1 * w)
        m = 0.99 * m + 0.01 * g
    close(a, w, 1e-4, 1e-5)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])
def test_parameter_groups(name):
    rng = np.random.default_rng(3)
    init = [rng.standard_normal((4, 3)).astype(np.float32), rng.standard_normal(3).astype(np.float32)]
    a = [tt.tensor(v, requires_grad=True) for v in init]
    b = [torch.tensor(v, requires_grad=True) for v in init]
    ours = getattr(tt.optim, name)(a, lr=0.02, weight_decay=0.1)
    ours.configure([a[1]], lr_scale=0.5, weight_decay=0.0)
    theirs = getattr(torch.optim, name)(
        [{"params": [b[0]]}, {"params": [b[1]], "lr": 0.01, "weight_decay": 0.0}], lr=0.02, weight_decay=0.1
    )
    for _ in range(6):
        ours.zero_grad()
        theirs.zero_grad()
        ((a[0] * a[0]).sum() + (a[1] * a[1] * a[1]).sum()).backward()
        ((b[0] * b[0]).sum() + (b[1] * b[1] * b[1]).sum()).backward()
        ours.step()
        theirs.step()
    for x, y in zip(a, b):
        np.testing.assert_allclose(x.numpy(), y.detach().numpy(), rtol=2e-5, atol=1e-6)
