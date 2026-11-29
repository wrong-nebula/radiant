# THREE-RADIANT-GI

**Zero-Shot, Zero-Bake, Real-Time Multi-Bounce Global Illumination for Three.js `0.187.0` (`three/webgpu` + `three/tsl`)**

**[Launch Live WebGPU Demo](https://wrong-nebula.github.io/radiant/)** *(requires a WebGPU-enabled browser such as Chrome, Edge, or Safari 18+)*

Based on **RADIANT** (*Object-Centric Feed-Forward Global Illumination*, `arXiv:2610.32075v1`), trained end-to-end on Google Colab GPU with NVIDIA Warp 3-bounce GPU patch path tracing and BF16 $SE(3)$-Invariant Form-Factor Attention, and deployed as a compact (`6.76 MB` INT8 `RDG8` / `13.18 MB` FP16 `RDGI`) pure-WebGPU WGSL Compute + `three/tsl` runtime running natively in the browser at 60 fps (`0 ms` when static).

![Cornell Color-Bleed Box](artifacts/playwright_audit/01_cornell_radiant_gi.png)
![Vaulted Brutalist Gallery](artifacts/playwright_audit/07_vaulted_gallery.png)

## Highlights (v3 A100 Area-Prior Distance-LOD + 1/2/3-Bounce Edition)

- **Zero-Bake 1-, 2-, and 3-Bounce Indirect GI + Live Saturation:** Drag any wall, partition, sculpture, or area lamp live — or drop in any textured `.glb` — for instant multi-LOD surface tokenization, **0-ms switching between 1-Bounce / 2-Bounce / 3-Bounce** (Neumann-series decomposition head), live **Bounce Saturation (`0%`–`200%`)**, dynamic doorway occlusion (`94.8%` live drop), and Order-1 SH directional diffuse + glossy specular indirect bounce light.
- **Riemann Area-Prior Distance Patch LOD (`4 / 8 / 16 / 32 / 64` patches/object):** Adding exact surface-area measure `+ log(A_j)` inside $SE(3)$ Form-Factor Attention makes softmax weights invariant across mesh patch LODs. Precomputed per-mesh LOD pyramids adapt dynamically to camera distance with 15% hysteresis, keeping the default view at `240`–`320` tokens (GPU cost per update is in the measured table below) while allowing `64`-patch Hero close-ups (`6.78 MB` fused-QKV INT8 `RDG8`, `0.0021` worst RMSE across 6 Uniform-32 + Distance-LOD probes).
- **Cross-Browser Fallback:** Automatically runs WebGL2 `384×48` `RGBA32F` `DataTexture` rendering + an off-main-thread L1-blocked Web Worker CPU fallback on browsers without WebGPU (e.g., Firefox macOS), supporting all mixed LODs and instant 1/2/3-bounce switching.
- **Verified Zero-Shot A100 Fidelity (`O1`–`O5`):** Trained on `64,000` Mixed-LOD scenes (`42,000` BF16 steps + EMA on NVIDIA A100-40GB): **`31.23 dB`** across `256` unseen uniform-32 rooms (`31.22 dB` INT8; `32.12 dB` Cornell, `31.83 dB` Vaulted Atrium; `r = 0.9960`), **`32.13 dB`** across `128` unseen Distance-LOD rooms (`32.11 dB` INT8, **`r = 0.9969`**), exact per-bounce PSNR (**1B `30.06 dB` / 2B `31.01 dB` / 3B `31.23 dB`**), `0.00035` $SE(3)$ invariance drift, and `98.4%` vs. `95.5%` dynamic occlusion accuracy.

## Measured Performance and Accuracy (v4 kernels)

GPU time per GI update on Apple M1 (8-core GPU, Metal 3), from WebGPU `timestamp-query`, minimum and median over 60 runs (the median includes whatever else the machine was doing):

<!-- BEGIN:readme_perf -->
| Demo room (default LOD) | Tokens | Previous kernels, min / median | v4 kernels, min / median | Speed-up (min) | Hardware floor |
| --- | --- | --- | --- | --- | --- |
| `cornell` | 240 | 6.17 / 7.41 ms | **4.35** / 5.39 ms | 1.42× | 1.57 ms |
| `vaulted_gallery` | 320 | 8.99 / 10.47 ms | **5.89** / 7.31 ms | 1.53× | 2.18 ms |
| `l_corridor` | 284 | 6.95 / 7.31 ms | **4.99** / 5.30 ms | 1.39× | 1.90 ms |
| `studio_showcase` | 248 | 6.18 / 6.45 ms | **4.42** / 4.74 ms | 1.40× | 1.63 ms |
<!-- END:readme_perf -->

- **v4 compute kernels** (`src/radiant/kernelsV4.ts`, `forwardV4.ts`): matrix-form half-float GEMMs, block attention with split key ranges, and an intrinsic cache. They need `shader-f16` and fall back to the previous kernels without it. Output parity with the PyTorch reference is unchanged.
- **Hardware floor.** One forward pass in 1 ms is not possible on this GPU at the default LOD: the arithmetic alone takes longer at the GPU's measured peak throughput. [`ROOFLINE.md`](ROOFLINE.md) has the operation count, the probes and the full table.
- **Frame budget.** `engine.frameBudgetMs = 1` (or the "GI GPU Budget / Frame" control in the viewer) spreads a full-quality update over 14–19 frames; the lighting updates when the last slice lands. Each slice costs about 0.6 ms of GPU time at the median, and most slices, not all, stay under the 1 ms ceiling.

Accuracy against path tracing on the demo rooms (NVIDIA Warp references, same tracer as the training data):

<!-- BEGIN:readme_accuracy -->
| Scene (default LOD) | Tokens | Patch PSNR vs path tracing | Image PSNR / SSIM vs path tracing | Ceiling of the patch representation |
| --- | --- | --- | --- | --- |
| `cornell` | 240 | 32.00 dB | 19.77 dB / 0.893 | 19.89 dB / 0.896 |
| `vaulted_gallery` | 320 | 27.22 dB | 26.48 dB / 0.933 | 26.19 dB / 0.938 |
| `l_corridor` | 284 | 25.20 dB | 19.73 dB / 0.802 | 21.83 dB / 0.851 |
| `studio_showcase` | 248 | 24.77 dB | 23.58 dB / 0.856 | 25.54 dB / 0.893 |
| `cornell_shifted` | 240 | 28.98 dB | 18.99 dB / 0.836 | 19.08 dB / 0.842 |
| `l_corridor_occluded` | 284 | 25.52 dB | 18.77 dB / 0.734 | 20.88 dB / 0.809 |
<!-- END:readme_accuracy -->

Patch-level accuracy on the Three.js-authored rooms is below the held-out figures quoted above except for the Cornell room, and image-space accuracy is limited by the per-object patch representation rather than by the network. [`VERIFICATION.md`](VERIFICATION.md) has the full tables, the Neumann-series stability and energy-conservation results, and the known deviations.

## Quick Start

```bash
npm install
npm run dev
# Open http://127.0.0.1:4173 in a WebGPU-enabled browser
```

## Drop-In Three.js `0.187.0` Usage

```ts
import * as THREE from 'three/webgpu';
import {
  RadiantComputeEngine,
  applyRadiantGI,
  createRadiantGIUniforms,
  sampleMeshPatches,
  writeWorldTokens,
} from './src/radiant';

const renderer = new THREE.WebGPURenderer({ antialias: true });
await renderer.init();

const engine = await RadiantComputeEngine.createFromRenderer(
  renderer,
  './artifacts/radiant_gi_fp16.bin',
);
const giUniforms = createRadiantGIUniforms();

// 1. Tokenize any Three.js Mesh / .glb once into 32 local-space surface patches
const wallTokens = sampleMeshPatches(wallMesh, 0);
applyRadiantGI(wallMesh.material as THREE.MeshStandardNodeMaterial, engine, 0, giUniforms);

// 2. Whenever any object or light moves, rigid-transform its 32 local tokens & run WebGPU Compute
const worldTokens = new Float32Array(32 * 21);
writeWorldTokens(wallTokens, worldTokens, 0);
await engine.inferTokens(worldTokens); // 0 ms when static!
```

## Verification & Reproducibility

- **`npm test` / `npm run verify:gpu` / `npm run oracle:check`**: the automated verification suite (Node ≥ 22.18). CPU tests compare the exact FP32 reference of the shipped weights with path-traced references on every demo scene (PSNR, SSIM), certify Neumann-series stability and check energy conservation; the GPU suite proves the WebGPU kernels match that reference and re-evaluates all 384 held-out scenes on the GPU. Inputs and logs are hashed in `ORACLE.sha256`. See [`VERIFICATION.md`](VERIFICATION.md).
- **`npm run bench:gpu` / `npm run roofline`**: GPU-timestamp benchmark and hardware roofline probes. See [`ROOFLINE.md`](ROOFLINE.md).
- **`colab/run_demo_references.py`**: traces the demo-scene references (patch SH, per-pixel irradiance, form factors) on a Colab GPU from the bundle exported by `npm run references:export`.
- **`THEORY.md`**: Exact Order-1 SH irradiance conventions, $SE(3)$-Invariant Form-Factor $Q \cdot K$ derivation, normal-gated bilateral TSL interpolation + glossy specular GI, and measured v2 oracle tables.
- **`colab/run_a100_pipeline.py`**: Single warm Colab GPU pipeline (smoke probe → O1 physics gate → 36k Warp GPU datagen with ephemeral CC0 meshes → O2 Slice 0 $SE(3)$ falsification → 18k-step BF16 training → FP16 export → unconditional VM teardown).
- **`scripts/playwright_audit.py`**: Real headless Chromium Apple M1 Metal 3 WebGPU verification (O4 PyTorch ↔ WGSL parity + O5 visual color-bleed shift, occlusion, and FPS).
- **`scripts/verify_radiant.py`**: Uncheatable final verification gate re-evaluating `artifacts/radiant_gi_fp16.bin` directly on the 256 held-out unseen scenes, checking all 5 oracles (`O1`–`O5`), local disk cap (`<= 120 MB`), `0` leaked Colab VMs, and `ORACLE.sha256`.
