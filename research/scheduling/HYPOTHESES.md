# Peak-memory scheduling: hypotheses

Written and committed before the study was run on any model graph. The only
results known at this point are the unit tests on small random graphs
(`tests/test_schedule.cpp`), which check correctness and say nothing about models.

**Question.** A differentiation program is usually executed in the order autograd
emits it. How much peak memory does that order waste, compared with a provably
optimal one, and does the answer depend on the kind of derivative?

**Setup.** Each graph is captured by `tt::compile` from a tensor function, after
constant folding, CSE and simplification, with and without elementwise fusion.
The gap is `peak(order) / peak(optimal) - 1` under the model in
`include/tinytorch/schedule.h`, where the denominator is the certified lower bound
if the search runs out of budget (so a reported gap is never understated).

| | Prediction | Refuted if |
|---|---|---|
| H1 | For first-order gradients of sequential models (MLP, CNN, transformer), program order is within 5% of optimal. Backward consumes activations in the reverse of the order they were made, which is already close to the best one can do without recomputation. | any such graph has a gap above 5% |
| H2 | For Hessian-vector products the gap exceeds 15%, because primal, tangent and adjoint streams can be interleaved in many ways and the emitted order was not chosen with memory in mind. | the median gap over HVP graphs is below 15% |
| H3 | The exact search proves optimality within 2 million states on at least 80% of the graphs, although the problem is NP-hard in general. | fewer than 80% are solved |
| H4 | The safe-chain rule is what makes that possible: without it, the search expands at least 10 times as many states (or runs out of budget) on most graphs that need a search at all. | the median ratio is below 10 |
| H5 | The model predicts the measured allocator peak of the compiled program to within 5%. What it leaves out is temporaries inside ops. | any graph is off by more than 5% |

Whatever the outcome, `RESULTS.md` reports every graph, not only the favourable ones.
