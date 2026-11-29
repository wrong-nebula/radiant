# Verification suite

This suite answers three questions about the shipped model and kernels, with numbers:

1. **Accuracy.** How close is the engine's indirect lighting to path tracing on every demo scene, at patch level and in image space (PSNR and SSIM)?
2. **Stability.** Is the multi-bounce (Neumann) series contractive, so that bounces cannot blow up?
3. **Energy.** Does the result respect energy conservation, and where does the learned model deviate from it?

It also proves that the WebGPU kernels compute the same function as the reference the first three answers are based on.

The tables below are generated from the JSON logs by `node tests/docs/renderTables.ts`.

## How it is tied to `ORACLE.sha256`

`ORACLE.sha256` lists a SHA-256 for three kinds of files (`tests/lib/oracle.ts`):

| Class | Files | Role |
| --- | --- | --- |
| Inputs | both weight binaries, the held-out bundle, the parity probes, `data/demo_references.npz` | Every accuracy and stability test first checks these hashes and refuses to run if one differs, so nothing can be certified on swapped data. |
| Reproducible logs | `artifacts/verification/{accuracy_demo_scenes,accuracy_heldout,stability_neumann,energy_conservation,roofline_model}.json` | Deterministic CPU results. `npm test` must regenerate them byte for byte; `npm run oracle:check` verifies that. |
| Sealed records | GPU verification and benchmark logs, roofline probes, the reference-tracing report, the earlier O1–O5 reports and the two Python gate scripts | Machine-dependent measurements, hashed when sealed so later edits are detectable. |

`scripts/verify_radiant.py` (the earlier Python gate) reads the same manifest.

## Running it

```bash
npm test               # CPU suite (Vitest): accuracy, stability, energy, unit tests; writes the reproducible logs
npm run verify:gpu     # WebGPU suite: kernels vs CPU reference, full held-out sets, stress inputs
npm run oracle:check   # every sealed file matches ORACLE.sha256
npm run verify         # typecheck + build + all of the above
```

Node ≥ 22.18 is required (`.nvmrc`). The GPU suite drives headless Chromium through Playwright on the machine's real GPU.

Two evaluation paths are used:

- The **CPU reference** (`runRadiantCPU`, exact 32-bit float) evaluates the shipped INT8 weights. It is deterministic, so its logs are reproducible. The first run takes about two minutes; predictions are cached under `.cache/`.
- The **WebGPU kernels** are then shown to agree with that reference on every demo token set, and are evaluated directly on all 384 held-out scenes.

## Path-traced references

Each demo room is exported exactly as the viewer tokenizes it (`tests/reference/sceneExport.ts`), including the two live edits the Playwright audit performs (wall moved and recoloured; doorway blocked). References are traced on a Colab GPU with the same NVIDIA Warp tracer and conventions the network was trained on (`colab/run_demo_references.py`): three bounces, direct emitter hits excluded.

Three kinds of reference are stored in `data/demo_references.npz`:

- per-patch, per-bounce Order-1 SH for every LOD mode (the quantity the network predicts);
- per-pixel indirect irradiance at the scene camera, 320×190 (what the network plus patch interpolation should reproduce);
- patch-to-patch form-factor matrices (for the stability analysis).

<!-- BEGIN:reference_table -->
| Reference scene | Triangles | LOD modes | Patch reference: half vs half PSNR (worst LOD) | Camera samples | Pixel reference: half vs half PSNR |
| --- | --- | --- | --- | --- | --- |
| `cornell` | 11928 | auto, fixed32, eco, hero | 47.8 dB | 59636 | 40.9 dB |
| `vaulted_gallery` | 9584 | auto, fixed32, eco, hero | 49.0 dB | 58855 | 42.3 dB |
| `l_corridor` | 9456 | auto, fixed32, eco, hero | 46.7 dB | 60108 | 39.3 dB |
| `studio_showcase` | 15008 | auto, fixed32, eco, hero | 45.6 dB | 40199 | 39.1 dB |
| `cornell_shifted` | 11928 | auto, fixed32 | 47.4 dB | 52569 | 41.3 dB |
| `l_corridor_occluded` | 9456 | auto, fixed32 | 46.0 dB | 60108 | 38.0 dB |

Traced on cuda:0 with 131,072 rays per patch and 32,768 rays per pixel (two independent seeds, averaged; the averaged reference is about 3 dB cleaner than the half-vs-half figure). The tracer's O1 physics gate was re-run in the same session: passed (white-furnace I0 error 0.0018%).
<!-- END:reference_table -->

A unit test asserts that tokenizing the scenes today gives bit-identical tokens to the ones the references were traced for, and the camera G-buffer is re-rendered and hash-checked against the one used for tracing.

## 1. Accuracy

Metric definitions follow the existing held-out gate: values are tone-mapped (Reinhard, then gamma 1/2.2) and PSNR uses peak 1. SSIM is the standard 11×11 Gaussian form; windows touching emitter or background pixels are excluded rather than padded.

- **Patch PSNR**: predicted vs path-traced indirect irradiance per patch.
- **Image, end to end**: the engine's indirect-irradiance image (network output interpolated across each object's patches, exactly as the shader does) vs the per-pixel path-traced image.
- **Representation ceiling**: the same image built from *path-traced* patch values. This is the best the 4–64-patch representation and its interpolation can do, whatever the network predicts.
- **Network-only**: network patch values vs path-traced patch values, both through the same interpolation.
- **Bounce radiance**: end to end again, for albedo × irradiance, the diffuse bounce light actually added to the frame.

<!-- BEGIN:accuracy_table -->
| Scene | LOD | Tokens | Patch PSNR 1 / 2 / 3 bounces (dB) | Colour-bleed r | Image PSNR (dB) / SSIM, end to end | Representation ceiling PSNR / SSIM | Network-only PSNR / SSIM | Bounce-radiance PSNR / SSIM | Patch PSNR ≥ 28 dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cornell` | auto | 240 | 33.20 / 32.39 / **32.00** | 0.9956 | **19.77** / **0.893** | 19.89 / 0.896 | 35.00 / 0.984 | 23.68 / 0.925 | yes |
| `cornell` | fixed32 | 352 | 31.36 / 30.53 / **29.71** | 0.9921 | **19.85** / **0.900** | 19.90 / 0.899 | 38.28 / 0.990 | 23.84 / 0.933 | yes |
| `cornell` | eco | 132 | 29.61 / 28.42 / **27.60** | 0.9923 | **19.42** / **0.877** | 19.48 / 0.887 | 29.06 / 0.983 | 23.06 / 0.916 | no |
| `cornell` | hero | 448 | 30.22 / 29.53 / **28.93** | 0.9900 | **20.18** / **0.897** | 20.49 / 0.900 | 33.72 / 0.983 | 24.21 / 0.928 | yes |
| `vaulted_gallery` | auto | 320 | 28.04 / 27.62 / **27.22** | 0.9841 | **26.48** / **0.933** | 26.19 / 0.938 | 30.34 / 0.982 | 28.50 / 0.959 | no |
| `vaulted_gallery` | fixed32 | 416 | 27.92 / 27.47 / **27.03** | 0.9804 | **27.42** / **0.937** | 26.19 / 0.938 | 32.38 / 0.987 | 29.47 / 0.962 | no |
| `vaulted_gallery` | eco | 152 | 26.78 / 26.11 / **25.75** | 0.9836 | **25.24** / **0.922** | 24.57 / 0.925 | 28.48 / 0.985 | 27.55 / 0.953 | no |
| `vaulted_gallery` | hero | 544 | 27.98 / 27.46 / **27.06** | 0.9823 | **28.25** / **0.944** | 28.26 / 0.948 | 31.89 / 0.985 | 30.12 / 0.965 | no |
| `l_corridor` | auto | 284 | 27.10 / 25.82 / **25.20** | 0.9792 | **19.73** / **0.802** | 21.83 / 0.851 | 23.29 / 0.928 | 21.53 / 0.831 | no |
| `l_corridor` | fixed32 | 416 | 27.69 / 26.35 / **25.71** | 0.9822 | **19.82** / **0.808** | 21.87 / 0.855 | 23.41 / 0.932 | 21.62 / 0.834 | no |
| `l_corridor` | eco | 156 | 25.83 / 25.12 / **24.54** | 0.9786 | **18.79** / **0.780** | 20.51 / 0.827 | 22.62 / 0.923 | 20.48 / 0.811 | no |
| `l_corridor` | hero | 448 | 28.27 / 27.16 / **26.68** | 0.9830 | **20.43** / **0.811** | 23.11 / 0.861 | 23.61 / 0.931 | 22.30 / 0.837 | no |
| `studio_showcase` | auto | 248 | 27.67 / 25.56 / **24.77** | 0.9762 | **23.58** / **0.856** | 25.54 / 0.893 | 26.65 / 0.939 | 24.69 / 0.873 | no |
| `studio_showcase` | fixed32 | 352 | 28.56 / 26.38 / **25.42** | 0.9816 | **24.32** / **0.887** | 25.62 / 0.900 | 27.97 / 0.976 | 25.48 / 0.905 | no |
| `studio_showcase` | eco | 112 | 28.78 / 28.11 / **27.72** | 0.9859 | **23.36** / **0.858** | 24.51 / 0.880 | 30.77 / 0.966 | 24.70 / 0.884 | no |
| `studio_showcase` | hero | 384 | 30.77 / 28.73 / **27.89** | 0.9868 | **26.22** / **0.878** | 26.86 / 0.891 | 30.66 / 0.969 | 27.32 / 0.897 | no |
| `cornell_shifted` | auto | 240 | 30.59 / 29.52 / **28.98** | 0.9913 | **18.99** / **0.836** | 19.08 / 0.842 | 33.82 / 0.979 | 23.04 / 0.881 | yes |
| `cornell_shifted` | fixed32 | 352 | 29.61 / 28.71 / **27.89** | 0.9884 | **19.11** / **0.845** | 19.11 / 0.846 | 36.38 / 0.988 | 23.22 / 0.891 | no |
| `l_corridor_occluded` | auto | 284 | 28.29 / 26.40 / **25.52** | 0.9808 | **18.77** / **0.734** | 20.88 / 0.809 | 23.51 / 0.907 | 20.80 / 0.762 | no |
| `l_corridor_occluded` | fixed32 | 416 | 28.45 / 26.64 / **25.63** | 0.9824 | **18.87** / **0.730** | 21.36 / 0.817 | 23.10 / 0.899 | 20.73 / 0.757 | no |
<!-- END:accuracy_table -->

<!-- BEGIN:accuracy_objects -->
| Scene (default LOD) | Least accurate objects (patch PSNR) | Most accurate object | Visible irradiance energy, engine ÷ path traced |
| --- | --- | --- | --- |
| `cornell` | Short White Plinth (23.0 dB), Sculptural Knot (23.3 dB) | 42.9 dB (Back Wall) | 1.029 |
| `vaulted_gallery` | Travertine Plinth (22.4 dB), West Column (24.2 dB) | 38.0 dB (Concrete Floor) | 0.914 |
| `l_corridor` | East Pedestal (18.3 dB), Doorway Pier Front (19.0 dB) | 34.3 dB (Corridor Floor) | 0.970 |
| `studio_showcase` | Hero Studio Sculpture (19.5 dB), Hero Stage Plinth (20.6 dB) | 30.4 dB (Studio Floor) | 1.186 |
| `cornell_shifted` | Short White Plinth (22.8 dB), Sculptural Knot (23.4 dB) | 40.1 dB (Emerald Right Wall) | 0.947 |
| `l_corridor_occluded` | Doorway Pier Front (19.1 dB), Amber West Wall (23.2 dB) | 34.1 dB (Doorway Pier Back) | 0.994 |
<!-- END:accuracy_objects -->

Held-out scenes (tokenized by the Python pipeline, 1024-spp ground truth):

<!-- BEGIN:heldout_table -->
| Held-out set | Evaluated on | Scenes | Patch PSNR | Colour-bleed r | Gate |
| --- | --- | --- | --- | --- | --- |
| Uniform-32 unseen rooms | CPU reference (stratified subset) | 12 of 256 | 31.89 dB | 0.9963 | ≥ 28 dB, r ≥ 0.92 |
| Distance-LOD unseen rooms | CPU reference (stratified subset) | 8 of 128 | 31.62 dB | 0.9959 | ≥ 28 dB, r ≥ 0.92 |
| Uniform-32 unseen rooms | WebGPU v4 kernels (all scenes) | 256 | **31.22 dB** | 0.9960 | ≥ 28 dB |
| Distance-LOD unseen rooms | WebGPU v4 kernels (all scenes) | 128 | **32.12 dB** | 0.9969 | ≥ 28 dB |
<!-- END:heldout_table -->

What the numbers say:

- On the held-out sets the WebGPU kernels reproduce the published accuracy.
- On the Three.js-authored demo rooms the network is less accurate than on held-out data. Only the Cornell room clears the 28 dB bar at default LOD; the other three rooms score roughly 25–27 dB. This is a zero-shot gap of the model on these rooms, not a kernel effect: the CPU reference and the GPU agree.
- In image space the limit is the patch representation more than the network. The representation ceiling sits within about 3 dB of the end-to-end score in every scene, and the network-only comparison is 3–18 dB better than the end-to-end score.
- The shader blends an object's patches with a weighted mean whose luminance is scaled to the weighted fourth-root mean of the patch luminances (`THEORY.md` §4). With the plain weighted mean used before, very bright ceiling patches hidden in the 5 cm gap above a lamp box flooded the visible ceiling around it: the visible Cornell ceiling came out 2.2× as bright as path tracing with network values (2.35× with path-traced patch values). It is now 1.3×, and the end-to-end image PSNR is 0.7–2.1 dB higher in every scene and LOD (representation ceiling 0.8–4.2 dB higher), with SSIM equal or higher everywhere. The WebGPU and WebGL2 builds of the shader were rendered into a float target and agree with the CPU port used here to a relative 8·10⁻⁶.
- What interpolation cannot recover, because a patch value is the average over the whole patch: the patch that straddles a lamp footprint is still too bright for the visible ceiling next to the lamp; floor patches that run under walls and plinths are too dark; and patches that span a partition wall mix the bright and the dark room. In the Cornell room 78% of the remaining squared error is the 0.2 m strip of both side walls that lies in front of the virtual front bounce wall, where path tracing gives exactly zero. A few dozen patches per object also cannot follow irradiance gradients along a wall.
- The demo gates in `tests/accuracy/gates.json` are locked 0.3 dB / 0.01 SSIM below these measured values. They protect against regressions; they do not assert that the demo rooms meet the 28 dB bar.

## 2. Neumann-series stability

Multi-bounce indirect light is a Neumann series: with `F[i][j]` the probability that a cosine-weighted ray leaving patch `i` lands on patch `j` and `ρ` the albedo, one bounce applies `T = F·diag(ρ)`, and the series converges exactly when the spectral radius of `T` is below 1.

The suite checks this at three levels:

- **Operator.** `F` is path traced per scene. For a non-negative matrix and any positive vector `v`, `max_i (T v)_i / v_i` is a rigorous upper bound on the spectral radius; the suite computes it after power iteration and requires it to be below 1 for every scene and colour channel.
- **Path-traced bounces.** The per-bounce references need no patch-constant assumption. Each bounce must carry no more flux than the previous bounce reflected (`Σ A·I0` of bounce k+1 against `Σ ρ·A·I0` of bounce k).
- **Network.** The bounce head predicts bounces 1, 2 and 3 separately. Their energies must decay, stay below the emitted power, and stay close to the reflected-flux bound.

<!-- BEGIN:stability_table -->
| Scene | LOD | ρ(T) upper bound (R / G / B) | ‖T‖∞ (R / G / B) | Path-traced bounce ratios 2÷1, 3÷2 | Path-traced next bounce ÷ reflected flux | Network bounce ratios 2÷1, 3÷2 | Network next bounce ÷ reflected flux | Network bounce energy ÷ emitted power (max) | Network total energy ÷ path traced (R / G / B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cornell` | auto | **0.609 / 0.591 / 0.569** | 0.868 / 0.818 / 0.794 | 0.766, 0.621 | 1.0014 | 0.754, 0.590 | 1.024 | 0.580 | 0.955 / 0.935 / 0.928 |
| `cornell` | fixed32 | **0.613 / 0.594 / 0.575** | 0.868 / 0.818 / 0.794 | 0.766, 0.622 | 1.0018 | 0.745, 0.600 | 1.004 | 0.578 | 0.949 / 0.935 / 0.928 |
| `cornell` | eco | – | – | 0.766, 0.616 | 1.0038 | 0.884, 0.454 | 1.295 | 0.421 | 0.722 / 0.714 / 0.708 |
| `cornell` | hero | – | – | 0.766, 0.622 | 1.0007 | 0.721, 0.614 | 0.998 | 0.584 | 0.946 / 0.920 / 0.908 |
| `vaulted_gallery` | auto | **0.555 / 0.540 / 0.514** | 0.964 / 0.961 / 0.958 | 0.712, 0.464 | 1.0036 | 0.526, 0.658 | 1.520 | 0.423 | 0.867 / 0.931 / 0.909 |
| `vaulted_gallery` | fixed32 | **0.569 / 0.565 / 0.538** | 0.964 / 0.961 / 0.958 | 0.711, 0.466 | 1.0013 | 0.523, 0.652 | 1.555 | 0.428 | 0.872 / 0.940 / 0.929 |
| `vaulted_gallery` | eco | – | – | 0.711, 0.466 | 1.0024 | 0.544, 0.600 | 1.357 | 0.377 | 0.772 / 0.826 / 0.797 |
| `vaulted_gallery` | hero | – | – | 0.709, 0.467 | 1.0024 | 0.525, 0.674 | 1.567 | 0.426 | 0.871 / 0.945 / 0.921 |
| `l_corridor` | auto | **0.586 / 0.511 / 0.460** | 0.710 / 0.644 / 0.597 | 0.781, 0.644 | 1.0017 | 0.795, 0.628 | 1.020 | 0.594 | 0.940 / 0.919 / 0.898 |
| `l_corridor` | fixed32 | **0.588 / 0.513 / 0.462** | 0.710 / 0.682 / 0.646 | 0.781, 0.644 | 1.0014 | 0.792, 0.631 | 1.012 | 0.582 | 0.919 / 0.900 / 0.877 |
| `l_corridor` | eco | – | – | 0.783, 0.640 | 1.0055 | 0.911, 0.525 | 1.251 | 0.445 | 0.734 / 0.705 / 0.690 |
| `l_corridor` | hero | – | – | 0.782, 0.644 | 1.0007 | 0.803, 0.627 | 1.030 | 0.605 | 0.961 / 0.941 / 0.919 |
| `studio_showcase` | auto | **0.518 / 0.509 / 0.522** | 0.732 / 0.715 / 0.728 | 0.745, 0.581 | 0.9256 | 0.801, 0.563 | 1.017 | 0.522 | 1.071 / 1.079 / 1.079 |
| `studio_showcase` | fixed32 | **0.521 / 0.513 / 0.526** | 0.732 / 0.715 / 0.728 | 0.746, 0.580 | 0.9255 | 0.794, 0.565 | 1.010 | 0.523 | 1.067 / 1.079 / 1.076 |
| `studio_showcase` | eco | – | – | 0.742, 0.578 | 0.9225 | 0.935, 0.430 | 1.246 | 0.364 | 0.767 / 0.784 / 0.786 |
| `studio_showcase` | hero | – | – | 0.746, 0.581 | 0.9260 | 0.795, 0.547 | 1.003 | 0.503 | 1.022 / 1.028 / 1.028 |
| `cornell_shifted` | auto | **0.608 / 0.592 / 0.564** | 0.871 / 0.786 / 0.793 | 0.763, 0.619 | 1.0019 | 0.753, 0.584 | 1.042 | 0.559 | 0.917 / 0.924 / 0.946 |
| `cornell_shifted` | fixed32 | **0.612 / 0.597 / 0.568** | 0.871 / 0.786 / 0.793 | 0.763, 0.620 | 1.0024 | 0.745, 0.596 | 1.021 | 0.556 | 0.912 / 0.920 / 0.941 |
| `l_corridor_occluded` | auto | **0.576 / 0.507 / 0.464** | 0.705 / 0.644 / 0.597 | 0.771, 0.638 | 1.0009 | 0.790, 0.627 | 1.026 | 0.584 | 0.952 / 0.928 / 0.905 |
| `l_corridor_occluded` | fixed32 | **0.578 / 0.509 / 0.466** | 0.708 / 0.690 / 0.652 | 0.771, 0.638 | 1.0013 | 0.789, 0.627 | 1.020 | 0.570 | 0.926 / 0.904 / 0.877 |
<!-- END:stability_table -->

<!-- BEGIN:stability_heldout -->
Held-out scenes (CPU subset, 12 scenes): worst bounce ratio **0.815**, worst next-bounce ÷ reflected-flux 1.039. On the WebGPU kernels over all 384 held-out scenes: worst bounce ratio **0.875**, worst next-bounce ÷ reflected-flux 1.083, no non-finite output.
<!-- END:stability_heldout -->

What the numbers say:

- The transport operator is contractive in every demo scene, with a spectral radius bound between 0.46 and 0.61, and the path-traced bounces never exceed the reflected-flux bound by more than about half a percent (Monte-Carlo and patch-discretisation error).
- The network's bounce energies decay in every scene and LOD, and no bounce exceeds the emitted power.
- The network's split between bounces is only approximately energy-consistent. In the vaulted gallery its third bounce carries up to about 1.6× the flux its own second bounce could reflect, and at `eco` LOD its second bounce is over-predicted. The gate (1.75) locks this behaviour in; it is a documented deviation, not a proof of exact conservation. Held-out scenes are much tighter.
- The head emits exactly three bounce terms and nothing feeds back, and each term's irradiance is clamped at 64 in the decode. Unbounded growth is therefore structurally impossible; the tests above measure how far the three terms can drift from physics.

## 3. Energy conservation under controlled interventions

`tests/stability/energy.test.ts` edits the Cornell room's tokens and compares the network's response with what physics requires.

<!-- BEGIN:energy_dark -->
- **No emitters:** residual indirect energy 0.002% of the lit scene (max I0 0.00001); physics: 0.
- **Zero albedo everywhere:** residual 5.5% of the lit scene's indirect energy (max I0 0.049); physics: 0.
<!-- END:energy_dark -->

Linearity in emitted radiance:

<!-- BEGIN:energy_linearity -->
| Emitter radiance scale | Indirect energy ÷ linear prediction (R / G / B), physics: 1 | Worst bounce energy ÷ emitted power | Max I0 |
| --- | --- | --- | --- |
| ×0.25 | 1.007 / 0.999 / 1.001 | 0.424 | 1.19 |
| ×0.5 | 1.014 / 1.008 / 1.008 | 0.426 | 2.30 |
| ×2 | 1.044 / 1.054 / 1.021 | 0.446 | 10.45 |
| ×4 | 0.793 / 0.797 / 0.764 | 0.337 | 16.89 |
| ×16 | 0.164 / 0.174 / 0.177 | 0.075 | 15.76 |
| ×1000 | 0.002 / 0.003 / 0.003 | 0.001 | 11.53 |
<!-- END:energy_linearity -->

Uniform wall albedo, swept up to perfectly white:

<!-- BEGIN:energy_albedo -->
| LOD | Wall albedo | Total indirect energy | Bounce 2 ÷ bounce 1 (physics ≤ 1) | Bounce 3 ÷ bounce 2 | Worst bounce energy ÷ emitted power |
| --- | --- | --- | --- | --- | --- |
| eco | 0.1 | 9.6 | 0.409 | 0.089 | 0.102 |
| eco | 0.3 | 28.3 | 0.685 | 0.208 | 0.221 |
| eco | 0.5 | 54.5 | 0.829 | 0.382 | 0.362 |
| eco | 0.7 | 88.3 | 0.979 | 0.558 | 0.497 |
| eco | 0.8 | 108.7 | 1.065 | 0.649 | 0.598 |
| eco | 0.9 | 130.4 | 1.148 | 0.736 | 0.710 |
| eco | 1.0 | 151.8 | 1.221 | 0.819 | 0.815 |
| auto | 0.1 | 11.7 | 0.378 | 0.092 | 0.127 |
| auto | 0.3 | 35.5 | 0.565 | 0.282 | 0.296 |
| auto | 0.5 | 70.5 | 0.723 | 0.477 | 0.487 |
| auto | 0.7 | 116.3 | 0.866 | 0.669 | 0.678 |
| auto | 0.8 | 142.8 | 0.934 | 0.767 | 0.770 |
| auto | 0.9 | 169.6 | 0.997 | 0.856 | 0.851 |
| auto | 1.0 | 195.0 | 1.054 | 0.936 | 0.958 |
<!-- END:energy_albedo -->

Closed white furnace (every wall emitting, far outside the training distribution; exact answer known):

<!-- BEGIN:energy_furnace -->
| Albedo | Analytic bounces 1 / 2 / 3 | Network mean bounces 1 / 2 / 3 | Network total ÷ analytic | Brightest patch ÷ analytic |
| --- | --- | --- | --- | --- |
| 0.30 | 0.300 / 0.090 / 0.027 | 0.095 / 0.043 / 0.013 | 0.362 | 0.459 |
| 0.50 | 0.500 / 0.250 / 0.125 | 0.138 / 0.077 / 0.040 | 0.291 | 0.350 |
| 0.75 | 0.750 / 0.563 / 0.422 | 0.163 / 0.129 / 0.097 | 0.224 | 0.259 |
| 0.95 | 0.950 / 0.902 / 0.857 | 0.166 / 0.163 / 0.146 | 0.175 | 0.201 |
| 1.00 | 1.000 / 1.000 / 1.000 | 0.165 / 0.170 / 0.158 | 0.164 | 0.189 |
<!-- END:energy_furnace -->

What the numbers say:

- Without emitters the output is zero to four decimal places.
- The response is linear in emitter strength within a few percent across the trained range and saturates beyond it. It under-predicts very strong emitters; it never over-shoots.
- For uniformly bright walls the second bounce can exceed the first, which physics forbids. It happens from albedo 0.8 at `eco` LOD and only at albedo 1.0 at default LOD, stays within the 1.25 gate, and the third bounce always decays.
- In the white furnace the network returns a fraction of the analytic value. That scene is unlike anything it was trained on; the test only requires boundedness there.

## 4. WebGPU kernels against the reference

<!-- BEGIN:gpu_summary -->
| Check (WebGPU v4 kernels, headless Chromium on the real GPU) | Result | Gate |
| --- | --- | --- |
| Parity vs locked PyTorch FP16 reference, 6 probes (O4) | worst RMSE **0.00205** (v3 kernels: 0.00222) | ≤ 0.005 |
| GPU vs exact FP32 CPU reference, 20 demo token sets (SH and per bounce) | worst RMSE **0.00262** | ≤ 0.005 |
| v4 vs v3 kernels on the same inputs | worst RMSE 0.00269 | reported |
| SE(3) invariance: rigid rotation + 100 m translation | drift RMSE 0.00184 | ≤ 0.005 |
| Stress inputs (10 cases incl. 1 / 2 / 5 / 2048 tokens, ×1000 emission, zero and huge areas, coincident patches) | all finite: yes; worst GPU-vs-CPU relative error 0.63% | finite, ≤ 2% |
| Intrinsic (stem) cache on vs off | bit-identical output | identical |
| Browser console / page errors, external requests | 0 / 0, 0 | 0 |

Overall: **PASSED** on apple metal-3 (Apple M1). Source: `artifacts/verification/gpu_verification.json`.
<!-- END:gpu_summary -->

## What the suite does not cover

- Direct lighting, shadows and tone mapping of the final frame are Three.js's and are not compared with path tracing; the image metrics are for the indirect term the engine contributes.
- The glossy specular lobe of the shader is not evaluated in image space.
- Image-space metrics use the scene's default camera only.
- The CPU held-out evaluation uses a stratified subset; the full sets are evaluated on the GPU.
