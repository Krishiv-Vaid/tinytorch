# Serving

`nn::Engine` (`tinytorch/engine.h`) runs many generation requests at once.

```cpp
nn::Engine engine(*model, {.pages = 512});
int64_t id = engine.submit(tokens, {.max_new_tokens = 64});
while (!engine.idle())
    for (auto& e : engine.step()) deliver(e.request, e.token, e.finished);
```

**Batches.** Each step feeds the model one matrix of rows: one row for every
request that is generating, then prompt chunks until `max_batch_tokens` is
reached. Rows of different requests have different positions and different
histories; only attention knows. There is no padding, requests join and leave
between steps, and a long prompt cannot stall the others for more than one step's
budget.

**Pages.** Keys and values live in pages of `page_size` positions. Attention is the
online softmax of docs/attention.md with a page as the key tile, so a sequence is
never copied into contiguous memory.

**Prefix sharing.** A full page never changes. It is indexed by its tokens and the
identity of the page before it, so a request whose prompt starts like an earlier
one retains those pages instead of computing them. Pages nobody uses stay cached
until the pool needs them, least recently used first. The index compares whole
token lists; there is no hash collision to worry about.

**Preemption.** When the pool is dry, the youngest request gives its pages back,
returns to the queue and is recomputed later (often from its own cached pages). The
oldest request always proceeds, so the engine cannot livelock. `submit` rejects a
request that could not fit even alone.

**Speculative decoding.** `generate_speculative(target, draft, prompt, k)` lets a
cheap model propose k tokens and checks them in one pass of the target. A proposal
x drawn from q is accepted with probability min(1, p(x)/q(x)), otherwise a token is
drawn from max(p - q, 0), normalised. The result follows p exactly (Leviathan et
al., 2023; Chen et al., 2023).

## Verification

`tests/test_engine.cpp`: outputs equal one-at-a-time generation for greedy and
sampled requests arriving at different times, under four combinations of page size,
batch budget and pool size, one of which forces preemptions; no page is leaked;
shared prefixes are computed exactly once. For speculative decoding, greedy
equality, and frequency tests of the acceptance rule and of whole sampled sequences.

Different batch compositions can change logits in the last bits, so with a real
model two candidates that are nearly tied may swap. `bench_serving` counts how many
outputs were identical.

## Limitations

- In-process only. There is no HTTP server and no tenant isolation: with the
  prefix cache on, response time reveals whether someone sent the same prefix.
- An engine must be used from one thread.
- Speculative decoding handles one sequence and is not integrated in the engine.
