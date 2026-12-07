# lgemm — Parallel AVX2+FMA Matrix Multiplication Engine in LisaacΩ

**lgemm** is a high-performance `float32` matrix multiplication (`SGEMM`) engine written in **LisaacΩ** using its **COP (`-cop`)** actor model (8 workers, zero manual locks), L1-cache matrix packing (`64×64`), and a `6×16` AVX2+FMA YMM register micro-kernel.

---

## Visual Performance Comparison (`1024×1024` `float32` = 2.15B FLOPs)

```text
Throughput (GFLOPS) — Higher is better
──────────────────────────────────────────────────────────────────────
NumPy (OpenBLAS ASM)       ████████████████████████████████████  170.1 GFLOPS (12.6 ms)
lgemm (LisaacΩ -cop AVX2)  ███████████████████████████████       146.2 GFLOPS (14.7 ms)  [86% of hand-tuned ASM!]
lgemm (initial unpacked)   ████████████                           59.1 GFLOPS (36.3 ms)
Pure Python (estimated)    ▏                                       ~0.05 GFLOPS (~43,000 ms)
```

| Engine | Time (`1024×1024`) | Throughput | vs Pure Python |
| :--- | :---: | :---: | :---: |
| **`lgemm` (LisaacΩ `-cop`, 8 workers + AVX2/FMA)** | **14.69 ms** | **146.15 GFLOPS** | **~2,900x faster** |
| **NumPy (`OpenBLAS` hand-tuned assembly)** | 12.62 ms | 170.11 GFLOPS | ~3,400x faster |

- On `2048×2048` (`17.18 billion FLOPs`): **129.43 ms → 132.74 GFLOPS**.

---

## Build & Run

From `Lisaac/`:

```powershell
# Compile with COP concurrency + -hyper_boost (-O3) + native AVX2/FMA
.\bin\lisaac.exe projects\lgemm\lgemm.li -cop -hyper_boost -cc_option "-march=native -ffast-math" -q

# Run (matrix size N, default 1024)
.\projects\lgemm\lgemm.exe 1024
.\projects\lgemm\lgemm.exe 2048
```
