#!/usr/bin/env python3
"""Generates float GEMM micro-kernels for a space of register tiles, unroll
factors and prefetch distances, as C++ with AVX2 or AVX-512 intrinsics, plus an
analytical cost estimate for each. Writes kernels.inc (code) to argv[1].

A kernel computes the MR x NR tile C = alpha * A_panel * B_panel + beta * C from
packed panels (MR values of A and NR of B per k step), the interface of
src/gemm_kernels.h. Every loop is written out by the generator: the code has no
loops over tile rows or vectors for the compiler to unroll differently.
"""
import itertools
import sys

ISAS = {
    # vector lanes, registers, target attribute, type and intrinsic prefix
    "avx2": dict(w=8, regs=16, target="avx2,fma", t="__m256", p="_mm256"),
    "avx512": dict(w=16, regs=32, target="avx512f", t="__m512", p="_mm512"),
}
FMA_LATENCY, FMA_PORTS, LOAD_PORTS = 4, 2, 2  # Intel cores since Skylake(-SP)


def registers(mr, nv):
    return mr * nv + nv + 1  # accumulators, B vectors, one broadcast


def model(isa, mr, nv, unroll, pf):
    """Predicted fraction of peak FMA throughput for a long kc (cycles per k step)."""
    acc = mr * nv
    fma = acc / FMA_PORTS                          # FMA issue
    loads = (mr + nv) / LOAD_PORTS                 # B vectors plus broadcasts from memory
    latency = FMA_LATENCY                          # each accumulator is a chain of dependent FMAs
    spill = max(0, registers(mr, nv) - ISAS[isa]["regs"])
    cycles = max(fma, loads, latency) + 2.0 * spill  # a spilled register costs a store and a load
    cycles += 1.0 / unroll                         # loop control per k step
    eff = fma / cycles
    # Per call: C tile is loaded and stored once (2 * acc vector memory ops) per kc = 256 steps.
    eff *= 256 * cycles / (256 * cycles + 2 * acc / LOAD_PORTS)
    return eff


def model_v2(isa, mr, nv, unroll, pf):
    """Revised after seeing the results of model(), so its fit is optimistic:
    3 load ports (Golden Cove / Sapphire Rapids) and a penalty when the two
    packed panels for kc = 256 do not fit in a 48 KiB L1 data cache."""
    w = ISAS[isa]["w"]
    acc = mr * nv
    fma = acc / FMA_PORTS
    loads = (mr + nv) / 3
    spill = max(0, registers(mr, nv) - ISAS[isa]["regs"])
    cycles = max(fma, loads, FMA_LATENCY) + 2.0 * spill + 1.0 / unroll
    footprint = (mr + nv * w) * 256 * 4
    if footprint > 48 * 1024 * 0.75:  # leave room for C and the stack
        cycles *= 1.0 + 0.5 * (footprint / (48 * 1024 * 0.75) - 1.0)
    return fma / cycles


def space():
    for isa, d in ISAS.items():
        for nv in (1, 2, 3, 4):
            for mr in [*range(1, 17), 18, 20, 24, 28, 30]:
                r = registers(mr, nv)
                feasible = r <= d["regs"]
                # Keep a few infeasible tiles as controls for the model (they spill).
                control = not feasible and r <= d["regs"] + 6 and mr % 2 == 0
                if not (feasible or control) or mr * nv < 4:
                    continue
                for unroll, pf in itertools.product((1, 4), (0, 512)):
                    yield isa, mr, nv, unroll, pf, feasible


def kernel(name, isa, mr, nv, unroll, pf):
    d = ISAS[isa]
    w, t, p = d["w"], d["t"], d["p"]
    nr = w * nv
    L = []
    o = L.append
    o(f'__attribute__((target("{d["target"]}"))) void {name}(int64_t kc, const float* a, const float* b, float* c, int64_t rsc, float alpha, float beta) {{')
    for i in range(mr):
        o("    " + " ".join(f"{t} c{i}_{j} = {p}_setzero_ps();" for j in range(nv)))

    def step(u):
        s = ["        {"]  # one scope per unrolled step
        if pf:
            s.append(f"        _mm_prefetch(reinterpret_cast<const char*>(b + {u * nr} + {pf // 4}), _MM_HINT_T0);")
        s += [f"        const {t} b{j} = {p}_load_ps(b + {u * nr + j * w});" for j in range(nv)]
        for i in range(mr):
            s.append(f"        {{ const {t} ai = {p}_set1_ps(a[{u * mr + i}]); " + " ".join(f"c{i}_{j} = {p}_fmadd_ps(ai, b{j}, c{i}_{j});" for j in range(nv)) + " }")
        s.append("        }")
        return s

    o("    int64_t k = 0;")
    if unroll > 1:
        o(f"    for (; k + {unroll} <= kc; k += {unroll}, a += {unroll * mr}, b += {unroll * nr}) {{")
        for u in range(unroll):
            L.extend(step(u))
        o("    }")
    o(f"    for (; k < kc; ++k, a += {mr}, b += {nr}) {{")
    L.extend(step(0))
    o("    }")
    o(f"    const {t} va = {p}_set1_ps(alpha);")
    o("    if (beta == 0.0f) {")
    for i in range(mr):
        o("        " + " ".join(f"{p}_storeu_ps(c + {i} * rsc + {j * w}, {p}_mul_ps(va, c{i}_{j}));" for j in range(nv)))
    o("    } else {")
    o(f"        const {t} vb = {p}_set1_ps(beta);")
    for i in range(mr):
        o("        " + " ".join(f"{p}_storeu_ps(c + {i} * rsc + {j * w}, {p}_fmadd_ps(vb, {p}_loadu_ps(c + {i} * rsc + {j * w}), {p}_mul_ps(va, c{i}_{j})));" for j in range(nv)))
    o("    }")
    o("}")
    return "\n".join(L)


def main():
    out = [
        "// Generated by research/kernel_autotuning/gen.py. Do not edit.",
        "#include <immintrin.h>",
        "#include <cstdint>",
        "struct Candidate { const char* isa; int mr, nr, unroll, prefetch, registers; bool feasible; double model, model_v2; void (*fn)(int64_t, const float*, const float*, float*, int64_t, float, float); };",
    ]
    table = []
    for n, (isa, mr, nv, unroll, pf, feasible) in enumerate(space()):
        name = f"k{n}_{isa}_{mr}x{nv * ISAS[isa]['w']}_u{unroll}_p{pf}"
        out.append(kernel(name, isa, mr, nv, unroll, pf))
        table.append(f'    {{"{isa}", {mr}, {nv * ISAS[isa]["w"]}, {unroll}, {pf}, {registers(mr, nv)}, {str(feasible).lower()}, {model(isa, mr, nv, unroll, pf):.5f}, {model_v2(isa, mr, nv, unroll, pf):.5f}, {name}}},')
    out.append("const Candidate kCandidates[] = {")
    out += table
    out.append("};")
    with open(sys.argv[1], "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"{len(table)} kernels", file=sys.stderr)


if __name__ == "__main__":
    main()
