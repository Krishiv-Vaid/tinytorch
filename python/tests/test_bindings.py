"""The Python layer itself: memory, indexing, errors, compile and serving."""

import gc
import json

import numpy as np
import pytest

import tinytorch as tt


def test_numpy_round_trip():
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    t = tt.tensor(a)
    a[0, 0, 0] = 99  # the tensor is a copy
    assert t[0, 0, 0].item() == 0
    view = t.transpose(0, 2).numpy()
    assert view.shape == (4, 3, 2)
    assert view[3, 2, 1] == 23
    with pytest.raises(ValueError):
        view[0, 0, 0] = 1
    del t
    gc.collect()
    assert view[3, 2, 1] == 23  # the view owns a reference
    assert np.asarray(tt.tensor([1, 2]), dtype=np.float64).dtype == np.float64
    assert tt.tensor(3.0).shape == ()


def test_indexing_matches_numpy():
    a = np.random.default_rng(0).standard_normal((5, 6, 7)).astype(np.float32)
    t = tt.tensor(a)
    for key in [0, -1, slice(1, 4), (slice(None), 2), (slice(None, None, 2), slice(-3, None), -1), slice(4, 1)]:
        np.testing.assert_array_equal(np.asarray(t[key]), a[key])
    for bad in [5, -6, (0, 0, 0, 0)]:
        with pytest.raises(IndexError):
            t[bad]
    with pytest.raises(ValueError):
        t[::-1]
    assert sum(1 for _ in t) == 5


def test_operators_and_errors():
    t = tt.tensor([1.0, 2.0], requires_grad=True)
    y = (2 * t + 1 - t / 2) / (1 - 3 * t) @ tt.tensor([1.0, 1.0])
    y.backward()
    h = 1e-3
    f = lambda x: ((2 * x + 1 - x / 2) / (1 - 3 * x)).sum()  # noqa: E731
    x = np.array([1.0, 2.0])
    fd = [(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(2)]
    np.testing.assert_allclose(t.grad, fd, rtol=1e-4)
    with pytest.raises(tt.Error, match="broadcast|shape"):
        t + tt.tensor([1.0, 2.0, 3.0])
    with pytest.raises(TypeError):
        np.ones(2) * t  # no silent conversion that would drop the graph
    with tt.no_grad():
        assert not (t * 2).requires_grad
    assert (t * 2).requires_grad


def test_exceptions_in_callbacks_propagate():
    def bad(x):
        raise KeyError("from python")

    with pytest.raises(KeyError):
        tt.hvp(bad, tt.tensor([1.0]), tt.tensor([1.0]))
    assert tt.grad_enabled()


def test_compile():
    x, w = tt.tensor(np.ones((8, 4))), tt.tensor(np.full((4, 4), 0.1))

    def step(args):
        x, w = args
        p = w.detach()
        p.requires_grad = True
        loss = (tt.tanh(x @ p) ** 2).mean()
        return [loss, w - tt.grad([loss], [p])[0] * 0.1]

    f = tt.compile(step, [x, w], schedule="min_peak")
    for a, b in zip(f([x, w]), step([x, w])):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert f.stats["instructions"] < f.stats["captured_ops"]
    with pytest.raises(tt.Error):
        f([w, w])
    prof = f.profile([x, w])
    assert len(prof) == f.stats["instructions"]
    assert max(e["live_bytes"] for e in prof) == f.stats["live_peak_bytes"]
    trace = json.loads(f.chrome_trace([x, w]))["traceEvents"]
    assert sum(e["ph"] == "X" for e in trace) == len(prof)


def test_engine_and_checkpoint(tmp_path):
    tt.manual_seed(1)
    make = lambda: tt.nn.TransformerLM(tt.nn.TransformerConfig(vocab_size=17, dim=16, layers=2, heads=2, max_len=64))  # noqa: E731
    m = make()
    opt = tt.optim.AdamW(m.parameters(), lr=0.01)
    m.loss([1, 2, 3, 4], [2, 3, 4, 5]).backward()
    opt.step()
    path = str(tmp_path / "ckpt")
    tt.optim.save_checkpoint(path, m, opt)
    m2 = make()
    tt.optim.load_checkpoint(path, m2, tt.optim.AdamW(m2.parameters()))
    prompts = [[1, 2, 3], [4], [1, 2, 3, 9]]
    want = [tt.nn.generate(m, [p], max_new_tokens=6)[0] for p in prompts]
    engine = tt.nn.Engine(m2, page_size=4)
    ids = [engine.submit(p, max_new_tokens=6) for p in prompts]
    del m2  # the engine keeps its model alive
    gc.collect()
    got = engine.run()
    assert [got[i] for i in ids] == want
    with pytest.raises(AttributeError):
        tt.nn.TransformerConfig(no_such_field=1)
