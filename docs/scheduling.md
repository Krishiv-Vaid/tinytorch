# Peak-memory scheduling

The order in which a graph's ops run decides how many intermediate results are
alive at once. `schedule.h` finds orders with low peak memory, and can prove when
one is optimal.

## Model

Running op v allocates its outputs while all live buffers, v's inputs included,
are still held. Then every buffer whose readers have all run is freed. For an order
v1..vn the peak is the maximum over i of live(v1..v(i-1)) + alloc(vi). Views read
and keep alive the buffer they point into. The problem contains one-shot pebbling
and is NP-hard in general.

What was executed so far matters only as a set (closed under predecessors: a
downset), so there is a shortest-path formulation: states are downsets, a step
costs its transient memory, and a path costs the maximum of its steps.

## Exact search

`min_peak_order` runs Dijkstra's algorithm with max in place of +. The key of the
cheapest open state is at every moment a lower bound on the optimum, so stopping
early still yields a certificate. Three things make it practical:

- **A static bound.** For each op v, everything written by an ancestor and read by v
  or a descendant is alive while v runs, in every order.
- **Incumbents** from program order, a greedy rule and a narrow beam search.
- **Safe chains**, below.

## Safe chains

Let f(A) be the live memory after running the downset A.

**f is submodular.** f(A) is the total size of buffers written in A minus the size
of those whose writer and readers all lie in A (and which are not kept). The first
part is modular. "All of these ops lie in A" is supermodular in A, so its negative
is submodular.

**Claim.** Let S be the current state, K the peak already paid for, and C = c1..ck
a chain, each c(i+1) depending on ci, that can run from S such that

1. no step of C needs more than K, and
2. f(S+C) <= f(S), while f(S+D) > f(S) for every proper nonempty prefix D of C.

Then some best completion of S starts with C.

**Proof.** Take any completion s and move C to its front, keeping the rest in
order; the result is valid because C can run from S. The steps of C cost at most K.
Consider another op v, which ran after the set S+P in s and now runs after S+P+C.
Because C is a chain, P and C intersect in a prefix D of C. By submodularity,

    f(S+P+C) + f(S+D) <= f(S+P) + f(S+C),

and f(S+C) <= f(S+D): for D = C trivially, for a proper prefix because
f(S+C) <= f(S) <= f(S+D). So f(S+P+C) <= f(S+P), and v needs no more memory than
before. (Its allocation is the same.) Hence the peak did not grow. ∎

The search therefore runs such chains without branching. The special case of a
single op that frees at least as much as it allocates is the familiar rule
"run it if it does not increase memory".

## Verification

`tests/test_schedule.cpp` compares with exhaustive enumeration on 400 random
graphs, with every combination of pruning rules, and the search with and without
safe chains on 40 larger ones.

## Related work

None of the ingredients is claimed as new. Liu (1987) solved the tree case of
pebbling with hill-valley segments, which safe chains resemble. SERENITY
([arXiv:2003.02369](https://arxiv.org/abs/2003.02369)) schedules networks with
dynamic programming over downsets; OLLA
([arXiv:2210.12924](https://arxiv.org/abs/2210.12924)) and ROAM
([arXiv:2310.19295](https://arxiv.org/abs/2310.19295)) optimise order and layout
with integer programming. Checkmate
([arXiv:1910.02653](https://arxiv.org/abs/1910.02653)) treats the different problem
of recomputing values.

The study that uses this is in
[research/scheduling](../research/scheduling/RESULTS.md).
