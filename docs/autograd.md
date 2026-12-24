# Automatic differentiation

## Graph construction

Each differentiable op that sees an input with `requires_grad` attaches a node
(`FunctionNode`) to its output. The node holds a closure that maps the gradient
of the output to gradients of the inputs, plus one edge per input: to the input's
own node, or to the input itself if it is a leaf. Tensors saved for backward
remember their storage version. If one is modified in place before backward runs,
backward throws instead of using the changed data.

## The engine

`backward` and `tt::grad` share one engine (`run_engine` in `src/tensor.cpp`):

1. Walk the graph from the roots and count, for every node, how many edges point at it.
2. Topologically order the nodes (Kahn's algorithm), so a node runs only after
   every consumer has added its contribution to the node's gradient. Ties are broken
   by the order the graph was walked, so repeated runs execute, and round, the same way.
3. Run the nodes in that order. Gradients arriving at the same node or leaf are summed.

`tt::grad(outputs, inputs, grad_outputs, {create_graph, retain_graph, allow_unused})`
additionally marks which nodes lie on a path to a requested input and runs only
those. It returns the gradients instead of writing `.grad`, and any tensor in the
graph may be an input, not just leaves.

## Higher-order derivatives

With `create_graph`, the engine runs with grad mode on, so the operations
inside each backward closure are themselves recorded and the returned gradients
can be differentiated again. For that to be correct, every closure must compute
its result from recorded ops when grad mode is on. Built-in ops do this in one of three ways:

- **Elementwise ops** have a fused loop for the first derivative and a second
  formula written in tensor ops (e.g. `d/dx tanh = 1 - tanh^2` as `rsub(square(y), 1)`).
- **Linear ops** (matmul, views, gather/scatter, cumsum, sum) have backward passes
  that are themselves recorded ops.
- **Fused normalisations** (layer norm, RMSNorm) rebuild their forward
  from primitives inside the backward closure and differentiate that
  (`vjp_by_composition`). This is slower than the fused kernel but obviously
  correct, and it is used only when second derivatives are requested.
- **Closed families.** The adjoints of conv2d in its input and in its weight are ops
  of their own, and the derivatives of those three are again among the three.
  Attention has dedicated second-order kernels (docs/attention.md).

A custom op registered with `set_history(out, name, inputs, fn)` is assumed
not to support this. `create_graph` throws when it reaches such a node,
rather than silently treating its derivative as constant. Pass
`twice_differentiable = true` when `fn` uses only recorded ops.

`gradgradcheck` verifies all of this: it applies the finite-difference check to
the function `(x, u) -> grad(f(x), x, u, create_graph)`. The test suite runs it for
every op that `gradcheck` covers (inputs up to 200 elements).

## Forward mode

Inside a `ForwardAD` scope, a tensor can carry a tangent (`make_dual`,
`tangent_of`). Each op computes the tangent of its output next to the output, so
`jvp` needs one pass, records no graph and keeps one tangent per live value.
Tangents are tagged with their scope; one from an earlier scope is ignored. Scopes
do not nest: forward over forward is not supported and throws.

Forward and reverse compose. Under forward over reverse, backward closures run on
tensors with tangents, and the tangent of the gradient is a Hessian-vector product.
With `ForwardAD(true)` the tangents themselves are recorded, which allows reverse
over forward.

The rules are checked for every op against finite differences and against
`jvp_by_double_vjp`, which uses only reverse mode.

## Functional transforms (`tinytorch/autograd.h`)

| function | computes | cost |
|---|---|---|
| `vjp(f, x, v)` | v^T J | one backward |
| `jvp(f, x, v)` | J v | one forward pass with tangents, no graph |
| `jvp_by_double_vjp(f, x, v)` | J v | two backwards (the derivative of u -> u^T J with respect to u) |
| `hvp(f, x, v, mode)` | H v for scalar f | forward over reverse (default), or two backwards; no Hessian formed |
| `jacobian(f, x)` | J, shape f(x).shape + x.shape | one backward per output element |
| `jacobian_forward(f, x)` | J | one forward pass per input element |
| `hessian(f, x)` | H, shape x.shape + x.shape | one backward per input element |

## Memory: checkpointing

`checkpoint(f, inputs)` runs `f` without recording and stores only its inputs.
During backward it re-runs `f` with recording on and backpropagates through the
copy. The global random generator is saved and restored around the re-run, so
dropout inside `f` produces the same masks; the test checks that checkpointed and
plain gradients are bit-identical and that live memory drops. `TransformerConfig::checkpoint`
applies it per transformer block.

## Hooks and anomaly detection

`t.register_hook(fn)` sees the gradient of `t` after all paths into it have
been summed, and may return a replacement. `AnomalyGuard` makes backward
throw at the first node that produces a NaN or infinity, and names that node.

## Graph lifetime

Backward frees each node's saved tensors after using it unless `retain_graph`
(implied by `create_graph`) is set. Destroying a long chain of nodes uses an
explicit work list instead of recursion, so a graph 10^5 nodes deep is freed
without overflowing the stack.
