# The graph compiler

`compile(f, example_inputs, options)` turns a tensor function into a fixed
program: it runs `f` once, records every op, optimises the graph, and assigns all
intermediate results places in one block of memory. Because it records ops and not
source code, it sees through autograd: gradients, tangents and whole optimizer
steps compile like any other function.

```cpp
auto step = compile<float>([](const std::vector<Tensor>& in) { /* loss, grad, update */ }, {x, y, w});
auto out = step({x, y, w});
std::cout << step.ir();                                   // one line per instruction
std::ofstream("trace.json") << chrome_trace(step.profile({x, y, w}));   // ui.perfetto.dev
```

## Capture

Inside `compile`, every op reports its name, a key with all its parameters, its
inputs and outputs, and a function that recomputes it (`TT_TRACED` in
`src/op_hooks.h`). Values that are not op results are either

- inputs,
- constants: tensors that existed before the capture, or came from a factory such
  as `zeros`. A constant older than the capture is held by reference with its
  version, and a call throws if it was modified in place since;
- unknown: filled by code the tracer cannot see. If the outputs depend on one,
  `compile` throws and names the op that used it.

Shapes, control flow and values read with `item()` are frozen. `verify` (on by
default) runs the original and the program on perturbed inputs and throws if they
disagree. That catches most data-dependent functions, not all: a branch that both
runs take the same way goes unnoticed.

## Passes

1. Dead code elimination.
2. Constant folding.
3. Simplification: `x + 0`, `x * 1`, double negation, views that change nothing.
4. Common subexpression elimination, by op, key and inputs.
5. Fusion. Elementwise ops of one shape (with broadcast inputs and scalars) are
   grouped, up to 48 per group, and evaluated 2 KiB at a time so intermediates stay
   in L1. A group is only formed if contracting it creates no cycle. The kernels
   are the ones eager ops use, so fused results are bit-identical.
6. Scheduling (docs/scheduling.md), if asked for.
7. Memory planning. An observation run finds which results are views of which
   buffer. A buffer may take over the memory of an input that dies at the same op
   when that op is safe in place; the rest get offsets by best fit in order of size.

Programs keep their arena between calls. Outputs are always fresh memory.

## Verification

`tests/test_compile.cpp` compiles every op in `tests/op_table.h`, its gradient and
its Hessian-vector product under several option sets, plus random elementwise
programs and training steps, and compares with eager execution. It also checks
that captured constants, aliasing outputs, wrong shapes and data-dependent
functions are handled as described.

## Limitations

- One shape per program; no dynamic control flow.
- Ops other than elementwise ones are replayed through their eager kernels, so
  the gain on programs dominated by matmul or convolution is small.
- No code generation: fused groups are interpreted block by block.
- Checkpointed functions are inlined with their recomputation, which CSE may merge
  back into the original, undoing the memory saving.
