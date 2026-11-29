# Roofline: the 1 ms question on WebGPU

**Question.** Can one RADIANT forward pass (the 9-layer transformer that turns surface-patch tokens into indirect lighting) run in 1 ms or less of GPU time on WebGPU?

**Answer for the hardware this was measured on (Apple M1, 8-core GPU, Metal 3).** No, not as a single pass at the default patch LOD of any demo scene. The arithmetic alone needs more than 1 ms even if every arithmetic unit of the GPU did nothing else, so no kernel implementation can get there. What is reachable:

- the v4 kernels in this repository run the pass about 1.4–1.65× faster than the previous kernels, at roughly 2.4–3.3× the hardware floor;
- with the frame-budget mode, a full-quality update is spread over 14–19 frames, with a median GPU cost near 0.6 ms per frame and more than 9 slices in 10 under 1 ms on an otherwise idle GPU. It is a latency trade, not a faster pass, and the tail is not bounded (section 6).

Every number below is true GPU execution time from WebGPU `timestamp-query` (begin/end of the compute pass on the GPU clock), measured in headless Chromium on the real GPU. The tables are generated from the JSON logs sealed in `ORACLE.sha256` by `node tests/docs/renderTables.ts`.

## 1. The work: an exact operation count

A forward pass at `N` tokens performs a fixed number of multiply-accumulate operations (MACs: one multiply and one add). It follows from the architecture alone, and `tests/unit/roofline.test.ts` cross-checks the closed form against the weight binary.

<!-- BEGIN:model_summary -->
- Dense layers: **6,889,728 MACs per token** (every weight meets every token once).
- Attention: **4,608 MACs per token pair** (9 layers × 8 heads × 64).
- `W(N) = N * gemm_macs_per_token + attention_macs_per_token_pair * N^2`.
- Cacheable while materials and patch areas are unchanged: 228,608 MACs per token (stem + layer-0 projection).
- Largest token count whose floor is ≤ 1 ms at the vendor peak: **169 tokens**.
<!-- END:model_summary -->

Source: `artifacts/verification/roofline_model.json` (deterministic, reproduced byte for byte by `npm test`).

## 2. The ceiling: measured peak throughput of the GPU

`tests/gpu/run-roofline.mjs` measures what the GPU can do through the exact stack the engine uses (WGSL → Tint → Metal). The arithmetic probes keep all operands in registers, so they have no memory traffic at all: they are an upper bound for any kernel that also has to load weights and activations. Each timed pass follows an untimed warm pass in the same submission, so the GPU is in its sustained performance state.

<!-- BEGIN:probes -->
| Probe (register-only unless noted) | Best configuration | Peak sustained rate |
| --- | --- | --- |
| Multiply-accumulate, half float | `matvec`, 8 independent accumulators | **1225 G MAC/s** |
| Multiply-accumulate, 32-bit float | `matvec`, 16 independent accumulators | 1194 G MAC/s |
| Storage-buffer read, 16 MB (size of the weight set) | vec4 loads, 64-thread workgroups | 37.7 GB/s |
| Storage-buffer read, 256 MB | vec4 loads | 36.8 GB/s |
| Storage-buffer copy, 256 MB (read + write) | vec4 load + store | 19.2 GB/s |
| Fixed cost of one dispatch | 1024 trivial dispatches in one pass | 0.80 µs |

Adapter: apple metal-3 (Apple M1). Source: `artifacts/verification/roofline_probes.json`.
<!-- END:probes -->

Apple states 2.6 TFLOPS for this GPU. One MAC is two floating-point operations, so the vendor figure corresponds to 1300 G MAC/s. The measured peak sits just under it, which is good evidence that the probes found the real ceiling. The floors below are given for both.

Two observations from the probe sweep shaped the kernels:

- Half-float and 32-bit arithmetic reach about the same peak, but only when a thread has many independent operations in flight. In 32-bit, a chain of dependent fused multiply-adds runs at about a third of the peak.
- The rate collapses when a thread keeps too many values live (with 16 accumulators of 32-bit vec4s the accumulate kernels ran 4–25× slower than with 8), so register pressure, not arithmetic, limits how much work one thread can batch.

## 3. The floor

No implementation of the pass can finish faster than its MAC count divided by the peak MAC throughput:

```
T_floor(N) = W(N) / P_peak
```

<!-- BEGIN:floor_table -->
| Scene | LOD | Tokens | MACs per pass | Floor at measured peak | Floor at vendor peak | v3 kernels, min / median | v4 kernels, min / median | Speed-up (min) | v4 min ÷ floor | ≤ 1 ms single pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cornell` | auto | 240 | 1.919 G | 1.57 ms | 1.48 ms | 6.17 / 7.41 ms | **4.35** / 5.39 ms | 1.42× | 2.8× | impossible (floor > 1 ms) |
| `cornell` | fixed32 | 352 | 2.996 G | 2.45 ms | 2.30 ms | 10.03 / 12.02 ms | **6.10** / 8.71 ms | 1.64× | 2.5× | impossible (floor > 1 ms) |
| `cornell` | eco | 132 | 0.990 G | 0.81 ms | 0.76 ms | 4.18 / 5.00 ms | **2.61** / 3.23 ms | 1.60× | 3.2× | not reached |
| `cornell` | hero | 448 | 4.011 G | 3.27 ms | 3.09 ms | 12.97 / 15.00 ms | **8.29** / 9.08 ms | 1.56× | 2.5× | impossible (floor > 1 ms) |
| `vaulted_gallery` | auto | 320 | 2.677 G | 2.18 ms | 2.06 ms | 8.99 / 10.47 ms | **5.89** / 7.31 ms | 1.53× | 2.7× | impossible (floor > 1 ms) |
| `vaulted_gallery` | fixed32 | 416 | 3.664 G | 2.99 ms | 2.82 ms | 10.80 / 11.72 ms | **7.49** / 7.84 ms | 1.44× | 2.5× | impossible (floor > 1 ms) |
| `vaulted_gallery` | eco | 152 | 1.154 G | 0.94 ms | 0.89 ms | 4.37 / 5.34 ms | **2.94** / 3.74 ms | 1.48× | 3.1× | not reached |
| `vaulted_gallery` | hero | 544 | 5.112 G | 4.17 ms | 3.93 ms | 15.91 / 17.43 ms | **10.49** / 11.48 ms | 1.52× | 2.5× | impossible (floor > 1 ms) |
| `l_corridor` | auto | 284 | 2.328 G | 1.90 ms | 1.79 ms | 6.95 / 7.31 ms | **4.99** / 5.30 ms | 1.39× | 2.6× | impossible (floor > 1 ms) |
| `l_corridor` | fixed32 | 416 | 3.664 G | 2.99 ms | 2.82 ms | 10.66 / 11.31 ms | **7.56** / 8.86 ms | 1.41× | 2.5× | impossible (floor > 1 ms) |
| `l_corridor` | eco | 156 | 1.187 G | 0.97 ms | 0.91 ms | 4.37 / 4.72 ms | **2.97** / 3.09 ms | 1.47× | 3.1× | not reached |
| `l_corridor` | hero | 448 | 4.011 G | 3.27 ms | 3.09 ms | 11.60 / 12.39 ms | **8.10** / 8.57 ms | 1.43× | 2.5× | impossible (floor > 1 ms) |
| `studio_showcase` | auto | 248 | 1.992 G | 1.63 ms | 1.53 ms | 6.18 / 6.45 ms | **4.42** / 4.74 ms | 1.40× | 2.7× | impossible (floor > 1 ms) |
| `studio_showcase` | fixed32 | 352 | 2.996 G | 2.45 ms | 2.30 ms | 9.23 / 9.78 ms | **6.01** / 6.33 ms | 1.53× | 2.5× | impossible (floor > 1 ms) |
| `studio_showcase` | eco | 112 | 0.829 G | 0.68 ms | 0.64 ms | 3.72 / 3.98 ms | **2.26** / 2.44 ms | 1.65× | 3.3× | not reached |
| `studio_showcase` | hero | 384 | 3.325 G | 2.71 ms | 2.56 ms | 10.24 / 10.85 ms | **6.62** / 7.03 ms | 1.55× | 2.4× | impossible (floor > 1 ms) |
<!-- END:floor_table -->

"v3 kernels" are the previous `Q8·F16` kernels (still in the tree as the fallback path), "v4 kernels" the new ones; both are timed in the same run with the same instrumentation, 60 passes each. The minimum is the cleanest estimate of what the kernels cost; the median also contains whatever else was using the GPU during the run (other applications were active on the machine). The v4 column is the steady interactive case (object being dragged, materials unchanged, so the intrinsic cache is warm).

Reading the table:

- **Default LOD (`auto`), `fixed32` and `hero`:** the floor is above 1 ms for every scene. A single pass in 1 ms is impossible on this GPU with any kernels.
- **`eco` LOD:** the floor is below 1 ms, so the hard bound does not rule it out. Reaching 1 ms would need kernels that sustain roughly 70–97% of the register-only peak while also moving every weight and activation through memory. The best GEMM formulation found reaches about 60% in isolation (section 4), and the measured eco passes take 3–4× their floor.

What this argument does and does not cover:

- It is a bound for the classical evaluation, where each weight meets each token once. Sub-cubic matrix multiplication (Strassen-type) trades multiplies for many more additions and loses precision in half floats; it is not a route to the 1.5–2× needed here, but it is an assumption, not a theorem.
- `P_peak` is measured, not derived. It is the best of 50 register-only kernels and agrees with the vendor figure to within 6%.
- Memory is not the binding constraint: the half-float weights are 13.8 MB, and reading them once at the measured rate takes under 0.4 ms. The floor is the arithmetic.
- It says nothing about other GPUs. On hardware with several times the M1's throughput the same pass can fit in 1 ms; the suite and the probes can be re-run there.

The held-out parity probes (Python-tokenized scenes) behave the same way:

<!-- BEGIN:probe_scene_table -->
| Held-out parity probe | Tokens | v3 kernels, min / median | v4 kernels, min / median | Speed-up (min) | Floor at measured peak |
| --- | --- | --- | --- | --- | --- |
| `probe0` (fixed32) | 384 | 10.08 / 10.69 ms | 6.64 / 7.04 ms | 1.52× | 2.71 ms |
| `probe1` (fixed32) | 480 | 12.41 / 13.01 ms | 8.85 / 9.37 ms | 1.40× | 3.57 ms |
| `probe2` (fixed32) | 576 | 16.58 / 17.88 ms | 11.27 / 12.06 ms | 1.47× | 4.49 ms |
| `probe3` (fixed32) | 544 | 15.76 / 16.97 ms | 10.46 / 12.93 ms | 1.51× | 4.17 ms |
| `probe4` (distance_lod) | 492 | 14.57 / 15.77 ms | 9.65 / 10.21 ms | 1.51× | 3.68 ms |
| `probe5` (distance_lod) | 592 | 17.20 / 18.29 ms | 11.86 / 12.62 ms | 1.45× | 4.65 ms |
<!-- END:probe_scene_table -->

## 4. Where the time goes in v4

<!-- BEGIN:stage_table -->
| Kernel (summed over all layers) | GPU time | Share |
| --- | --- | --- |
| `fc2` | 1.171 ms | 26.6% |
| `fc1` | 0.967 ms | 22.0% |
| `attn` | 0.832 ms | 18.9% |
| `qkvProj` | 0.679 ms | 15.4% |
| `wO` | 0.349 ms | 7.9% |
| `qkvBuild` | 0.203 ms | 4.6% |
| `rms2` | 0.054 ms | 1.2% |
| `rms1` | 0.047 ms | 1.1% |
| `head1` | 0.037 ms | 0.9% |
| `decode` | 0.031 ms | 0.7% |
| `head2` | 0.018 ms | 0.4% |
| `centroid` | 0.006 ms | 0.1% |
| `finalNorm` | 0.006 ms | 0.1% |
| `prep` | 0.004 ms | 0.1% |

Cornell room, default LOD (240 tokens), one timed pass per dispatch (76 passes), minimum over runs.
<!-- END:stage_table -->

The dense layers dominate. In isolation and under sustained load, the v4 GEMM formulation reaches:

<!-- BEGIN:gemm_isolated -->
| Layer shape (256 tokens) | Tokens per thread | Time per dispatch | Throughput | Share of register-only peak |
| --- | --- | --- | --- | --- |
| `256->1024` | 8 | 93.6 µs | 717 G MAC/s | 59% |
| `1024->256` | 4 | 121.3 µs | 553 G MAC/s | 45% |
| `256->640` | 2 | 75.3 µs | 557 G MAC/s | 45% |
| `256->256` | 2 | 40.2 µs | 418 G MAC/s | 34% |
<!-- END:gemm_isolated -->

Inside the pipeline the same layers run about 15–25% slower than in isolation. The likely cause is that each layer's weights are touched once per pass and arrive cold; this was not isolated further.

Known headroom that was measured but not built: splitting the 1024-input FFN layer across threads (its serial loop is four times longer than the other layers'), and a leaner Q/K/V builder. Together they are worth an estimated 5–10%, which does not change the conclusion above.

## 5. What changed in the v4 kernels

Each item comes from a timestamp measurement, not from a rule of thumb (`tests/gpu/run-gemm-lab.mjs`, `tests/gpu/run-profile.mjs`):

1. **Matrix-form GEMM.** Weights are stored as `mat4x4<f16>` (four output rows × four inputs, 32 bytes) and activations as `vec4<f16>`; the inner operation is `acc += M * x`. One load feeds 16 MACs per token, there are no workgroup-shared tiles and no barriers. About 1.5× the throughput of the previous tiled kernel on the same shapes.
2. **Same numerics as before.** Half-float products are summed 32 inputs at a time and flushed into 32-bit accumulators, as the previous kernels did. Parity against the locked PyTorch reference is unchanged (see `VERIFICATION.md`).
3. **Thread shape per layer and token count.** A GPU thread is slow in isolation, so a dispatch wants roughly 4–8 thousand threads: fewer leaves the GPU idle behind each thread's serial loop, more wastes time on per-thread setup. Tokens per thread (1, 2, 4 or 8) is chosen from the layer shape and `N`.
4. **Block attention with split key ranges.** Keys are consumed four at a time in matrix form (`q * K` for scores, `V * w` for values) with a branch-free online softmax, and each (query, head) is served by two threads whose partial states are merged in workgroup memory. Attention was latency-bound; splitting the key range cut it by about a third at 240 tokens and more than half at 132.
5. **Intrinsic cache.** The stem and the layer-0 projection depend only on a token's area, material and emission. They are reused while those are unchanged, which is every frame of a drag. Output is bit-identical with the cache on or off.
6. **A flat dispatch plan.** The pass is a list of dispatch descriptors, which is what makes the per-kernel profile and the frame-budget mode possible.

Kernels that need `shader-f16` fall back automatically to the previous path when the feature (or shader validation) is unavailable.

## 6. One millisecond per frame: the frame-budget mode

Since a full-quality pass cannot fit in 1 ms, `RadiantComputeEngine.frameBudgetMs` splits it instead. With a budget set, the dispatch plan is cut into slices whose predicted GPU time fits the budget, one slice is submitted per rendered frame, and the new lighting is published atomically with the last slice. The cost model adapts online from the measured slice times. The price is latency: the update lands after as many frames as there are slices.

Measured on the benchmark page (nothing else on the GPU), budget 1 ms:

<!-- BEGIN:budget_table -->
| Scene | LOD | Tokens | GPU between slices | Frames per update | Slice GPU time median | p95 | max | Slices ≤ 1 ms | Total GPU per update |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cornell` | auto | 240 | idle | 14 | 0.582 ms | 0.677 ms | 1.351 ms | 99.6% of 223 | 7.82 ms |
| `cornell` | auto | 240 | busy | 14 | 0.579 ms | 0.672 ms | 1.687 ms | 95.1% of 224 | 8.43 ms |
| `cornell` | eco | 132 | idle | 9 | 0.519 ms | 0.671 ms | 1.106 ms | 99.3% of 143 | 4.70 ms |
| `cornell` | eco | 132 | busy | 9 | 0.530 ms | 0.671 ms | 1.747 ms | 97.2% of 144 | 4.79 ms |
| `vaulted_gallery` | auto | 320 | idle | 18 | 0.573 ms | 0.666 ms | 1.117 ms | 99.7% of 288 | 9.84 ms |
| `vaulted_gallery` | auto | 320 | busy | 18 | 0.578 ms | 0.677 ms | 1.686 ms | 97.2% of 288 | 10.33 ms |
| `vaulted_gallery` | eco | 152 | idle | 9 | 0.585 ms | 1.063 ms | 1.258 ms | 93.9% of 147 | 5.71 ms |
| `vaulted_gallery` | eco | 152 | busy | 9 | 0.574 ms | 1.559 ms | 2.195 ms | 87.5% of 144 | 6.03 ms |
| `l_corridor` | auto | 284 | idle | 18 | 0.517 ms | 0.838 ms | 6.384 ms | 98.3% of 288 | 9.85 ms |
| `l_corridor` | auto | 284 | busy | 18 | 0.509 ms | 1.113 ms | 1.577 ms | 92.7% of 288 | 10.34 ms |
| `l_corridor` | eco | 156 | idle | 10 | 0.599 ms | 1.065 ms | 1.270 ms | 91.6% of 166 | 6.70 ms |
| `l_corridor` | eco | 156 | busy | 9 | 0.605 ms | 1.238 ms | 1.833 ms | 89.6% of 144 | 6.16 ms |
| `studio_showcase` | auto | 248 | idle | 19 | 0.593 ms | 0.974 ms | 1.371 ms | 95.8% of 307 | 12.14 ms |
| `studio_showcase` | auto | 248 | busy | 14 | 0.609 ms | 1.105 ms | 1.663 ms | 93.8% of 226 | 8.90 ms |
| `studio_showcase` | eco | 112 | idle | 13 | 0.586 ms | 0.969 ms | 1.105 ms | 97.1% of 208 | 7.53 ms |
| `studio_showcase` | eco | 112 | busy | 7 | 0.568 ms | 1.422 ms | 2.138 ms | 87.5% of 112 | 5.00 ms |
<!-- END:budget_table -->

"Idle" waits one display frame between slices, so the GPU drops out of its sustained state and the same work costs more in total; "busy" submits slices back to back.

In the live viewer the renderer is drawing every frame while the slices run:

<!-- BEGIN:in_app_table -->
| Scene (live viewer, renderer running) | Tokens | Single pass GPU min / median | Budget 1 ms: frames per update | Slice window median | p95 | Windows ≤ 1 ms | Steady / drag fps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cornell` | 240 | 5.00 / 8.61 ms | 18 | 0.479 ms | 1.421 ms | 84.8% | 60.7 / 60.5 |
| `vaulted_gallery` | 320 | 7.06 / 8.32 ms | 23 | 0.477 ms | 1.506 ms | 81.3% | 61.2 / 60.4 |
| `l_corridor` | 284 | 6.30 / 8.60 ms | 19 | 0.498 ms | 1.196 ms | 88.9% | 60.6 / 60.6 |
| `studio_showcase` | 248 | 4.54 / 6.23 ms | 19 | 0.530 ms | 1.235 ms | 90.5% | 60.8 / 61.0 |
<!-- END:in_app_table -->

Two caveats on the viewer numbers. A timestamp window spans from the start to the end of a compute pass, and when the renderer's own passes execute concurrently the window includes their effect; that is the likely reason the single-pass median is higher than on the benchmark page and a larger share of slice windows exceed the budget there. WebGPU offers no way to separate the two. And occasional multi-millisecond outliers appear in every configuration, including the idle benchmark page; other applications were using the GPU during these runs.

Slices are packed to 65% of the budget so that normal variation stays under it. In summary: on the benchmark page the median slice costs about 0.5–0.6 ms and 88–99.7% of slices are within 1 ms; in the live viewer the median slice window is about 0.5 ms and 81–91% of windows are within 1 ms. The budget is met typically, not as a hard guarantee.

## 7. Reproduce

```bash
npm run roofline      # hardware probes  -> artifacts/verification/roofline_probes.json
npm run bench:gpu     # timestamp bench  -> artifacts/verification/gpu_benchmark.json
node tests/docs/renderTables.ts
```

Requires Node ≥ 22.18 and the Playwright Chromium build (`npx playwright install chromium`). The benchmark is machine-dependent; its logs are sealed in `ORACLE.sha256` as measurement records, not as reproducible outputs.
