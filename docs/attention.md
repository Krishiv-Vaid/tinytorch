# Exact attention without the score matrix

`tt::attention(q, k, v, opt, key_mask)` computes

    O = softmax(Q K^T / sqrt(d) + M) V

exactly (up to float rounding), for queries `Q` [Tq, d], keys and values `K`, `V`
[Tk, d] per batch and head, and a mask `M` that is 0 or -inf. It never stores the
Tq x Tk matrix of scores. This follows FlashAttention (Dao et al., 2022, "FlashAttention:
Fast and Memory-Efficient Exact Attention with IO-Awareness"); the online softmax
it rests on goes back to Milakov and Gimelshein (2018), "Online normalizer
calculation for softmax". Nothing here is new as an algorithm. The CPU tiling and the
tests are TinyTorch's own.

## Forward: online softmax

For one query row with scores s_1..s_n, split the keys into tiles and keep three
running values after each tile:

    m = max_j s_j                    (over keys seen so far)
    l = sum_j exp(s_j - m)
    o = sum_j exp(s_j - m) v_j

When a new tile has maximum m_t > m, the old sums were computed with the wrong
shift. Multiplying by exp(m - m_t) corrects both, because
exp(s - m) exp(m - m_t) = exp(s - m_t):

    l <- l exp(m - m_t) + sum_{j in tile} exp(s_j - m_t)
    o <- o exp(m - m_t) + sum_{j in tile} exp(s_j - m_t) v_j
    m <- m_t

At the end, o / l = sum_j softmax(s)_j v_j. Every exponent is <= 0, so nothing
overflows even for scores of 10^4 (tested). A row whose keys are all masked
keeps l = 0, and its output is defined as 0.

Causal masking with a KV cache: query i of Tq may see key j when
j <= i + (Tk - Tq), so the queries are the last Tq positions of the sequence.
Tiles entirely beyond a query block's limit are skipped, which halves the work
for causal attention.

## Backward without the matrix

Let P = softmax(S) row-wise and dO be the incoming gradient. Then

    dV = P^T dO
    dP = dO V^T
    dS_ij = P_ij (dP_ij - sum_k P_ik dP_ik)

The row sum looks like it needs all of P at once, but

    sum_k P_ik dP_ik = sum_k P_ik (dO_i . v_k) = dO_i . (sum_k P_ik v_k) = dO_i . O_i,

a single dot product with the saved output. So backward keeps O, m and l (O(T)
memory), recomputes each tile of P as exp(S - m) / l, and accumulates

    dQ += dS K / sqrt(d),   dK += dS^T Q / sqrt(d),   dV += P^T dO

one tile at a time. Grouped-query attention (several query heads per key head)
makes each task own one key head, so the accumulation into dK and dV needs no locks.

## Cost

Forward is 4 Tq Tk d FLOPs (2 for Q K^T, 2 for P V), backward about twice that
plus the recomputation. Extra memory is a tile of scores per thread
(64 x 256 floats = 64 KiB) and three values per query, compared with Tq x Tk floats
per head for the textbook version. `bench/results/attention_4t.md` measures
both; the test `attention: does not allocate the score matrix` asserts that peak
memory at T = 2048 is at least 20 times lower than the reference.

## Verification

- Against `attention_reference` (matmul + softmax): every combination of
  tile sizes {1x1, 3x5, 64x256}, 1/2/4 key heads, causal or not, masked or not,
  including a batch where every key is masked. Forward and all three gradients
  agree to 1e-13 in double precision.
- Finite differences (`gradcheck`) and second derivatives (`gradgradcheck`),
  including strided q/k/v views as multi-head attention passes them.
- End to end: GPT-2, SmolLM2 and stories15M reproduce PyTorch logits, gradients
  and greedy decoding (`ROADMAP.md`).

## Limitations

- Tile sizes are fixed defaults, not tuned per CPU.
- The double backward (needed only for `create_graph`) is computed through the
  reference implementation, so it does use O(T^2) memory.
- Only boolean-style key masks [B, Tk] and causal masks are supported, not
  arbitrary additive biases such as ALiBi.
