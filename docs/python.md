# Python

```bash
pip install .                                   # builds a wheel; needs a C++20 compiler
# or, inside a CMake build tree:
cmake -S . -B build -DTT_BUILD_PYTHON=ON -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build -j && PYTHONPATH=build/python python
```

```python
import tinytorch as tt

w = tt.tensor([[0.1, 0.2]], requires_grad=True)
loss = (tt.tanh(tt.tensor([[1.0, 2.0]]) * w) ** 2).sum()
loss.backward(); print(w.grad)

value, Hv = tt.hvp(lambda x: (tt.sin(x) ** 2).sum(), tt.tensor([1.0, 2.0]), tt.tensor([1.0, 0.0]))
step = tt.compile(fn, [x, w])                   # docs/compiler.md
model = tt.nn.load_pretrained("path/to/gpt2")
tt.nn.generate(model, [[464, 3616]], max_new_tokens=20)
```

- `tensor(data, requires_grad=False, dtype="float32")` copies; `"float64"` gives a
  `TensorD`. The two do not mix.
- `t.numpy()` is a view without a copy. It is read-only, because writing through it
  would bypass the version counters that protect tensors saved for backward.
- `array * tensor` raises `TypeError` instead of quietly producing an array without
  a graph. Put the tensor first, or wrap the array.
- `generate` and compiled programs release the GIL.
- The binding does not cover everything: no custom `Module` subclasses, tokenizer
  or safetensors access.

`python/tests/test_against_torch.py` compares ops, layers and optimizers with
PyTorch: values, gradients and second derivatives.
