/**
 * In-browser side of the GPU benchmark / parity harness.
 *
 * Exposes `window.__RADIANT_BENCH__`, driven headlessly by `tests/gpu/*.mjs` through Playwright.
 * All timings come from WebGPU `timestamp-query` (true GPU execution time), never from wall clocks.
 */

import type { LODMode } from '../../src/radiant/patchSampler.ts';
import { RadiantComputeEngine } from '../../src/radiant/RadiantComputeEngine.ts';
import { type CPUWeightLayout, combineBounceSH, runRadiantCPU, unpackRDG8ToCanonicalF32, unpackRDGIWeightsF32 } from '../../src/radiant/cpuFallback.ts';
import { TOKEN_STRIDE } from '../../src/radiant/shMath.ts';
import { DEMO_ROOM_KEYS, tokenizeDemoRoom } from '../../src/viewer/sceneTokens.ts';
import { GpuTimer } from '../../src/radiant/gpuTimer.ts';
import { type ProbeResult, probeAluPeak, probeBandwidth, probeDispatchOverhead } from './roofline.ts';
import { type GemmLabOpts, runGemmLab } from './gemmLab.ts';

interface SceneEntry {
  id: string;
  room: string;
  lodMode: string;
  nTokens: number;
  tokens: Float32Array;
  objects?: { name: string; isEmitter: boolean; lod: number; patchStart: number; patchCount: number }[];
}

function stats(xs: number[]) {
  const s = xs.slice().sort((a, b) => a - b);
  const n = s.length;
  const q = (p: number) => s[Math.min(n - 1, Math.max(0, Math.round(p * (n - 1))))];
  return {
    n,
    min: s[0],
    p25: q(0.25),
    median: q(0.5),
    p75: q(0.75),
    p95: q(0.95),
    max: s[n - 1],
    mean: s.reduce((a, b) => a + b, 0) / Math.max(n, 1),
  };
}

class BenchHarness {
  public device!: GPUDevice;
  public engine!: RadiantComputeEngine;
  public adapterInfo: Record<string, unknown> = {};
  public scenes = new Map<string, SceneEntry>();
  private weightsRaw: ArrayBuffer | null = null;
  private cpuRef: { weights: Float32Array; layout: CPUWeightLayout } | null = null;

  public setKernelMode(mode: 'v4' | 'v3'): string {
    this.engine.kernelMode = mode;
    return this.engine.activeKernels;
  }

  public setAttentionTuning(tb: 1 | 2 | 4, wg: number, split: 0 | 1 | 2 | 4 = 0): void {
    this.engine.setAttentionTuning(tb, wg, split);
  }

  public setStemCache(enabled: boolean): void {
    this.engine.setStemCacheEnabled(enabled);
  }

  private getCpuRef(): { weights: Float32Array; layout: CPUWeightLayout } {
    if (this.cpuRef) return this.cpuRef;
    if (!this.weightsRaw) throw new Error('weights not loaded');
    const dv = new DataView(this.weightsRaw);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic === 'RDG8') {
      this.cpuRef = unpackRDG8ToCanonicalF32(this.weightsRaw, this.engine.header, dv.getUint32(24, true), dv.getUint32(28, true));
    } else {
      // RDGI: the engine's private FP16 layout is rebuilt by the CPU unpacker only for RDG8; not needed here.
      void unpackRDGIWeightsF32;
      throw new Error('CPU reference parity is implemented for RDG8 weights');
    }
    return this.cpuRef;
  }

  /**
   * Run the GPU forward pass on caller-supplied tokens and return the combined SH for 1, 2 and 3
   * bounces (the 1- and 2-bounce results come from the instant re-decode path, `setBounceCount`).
   */
  public async inferBounceSet(tokenList: number[]): Promise<{ kernels: string; gpuMs: number; sh1: number[]; sh2: number[]; sh3: number[] }> {
    const tokens = Float32Array.from(tokenList);
    this.engine.enableGpuTiming(false);
    const sh3 = await this.engine.inferTokens(tokens, false, true, null, 3.0);
    const gpuMs = this.engine.lastGpuMs;
    const sh1 = await this.engine.setBounceCount(1, false, null, true);
    const sh2 = await this.engine.setBounceCount(2, false, null, true);
    await this.engine.setBounceCount(3, false, null, true);
    return { kernels: this.engine.activeKernels, gpuMs, sh1: Array.from(sh1), sh2: Array.from(sh2), sh3: Array.from(sh3) };
  }

  /** O4-style parity: GPU output vs the locked PyTorch FP16 reference SH for every parity probe. */
  public async parityVsPyTorch(probesUrl = '/data/parity_probes.json'): Promise<Record<string, unknown>> {
    const resp = await fetch(probesUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${probesUrl}`);
    const data = await resp.json();
    const probes = [];
    let worst = 0;
    for (const p of data.probes) {
      const n: number = p.n_tokens;
      const tokens = new Float32Array(n * TOKEN_STRIDE);
      const ref = new Float32Array(n * 12);
      for (let i = 0; i < n; i++) {
        for (let k = 0; k < TOKEN_STRIDE; k++) tokens[i * TOKEN_STRIDE + k] = p.tokens[i][k];
        for (let k = 0; k < 12; k++) ref[i * 12 + k] = p.pytorch_fp16_ref_sh[i][k];
      }
      const sh = await this.engine.inferTokens(tokens, false, true, null, 3.0);
      let sq = 0;
      let maxAbs = 0;
      for (let i = 0; i < ref.length; i++) {
        const d = Math.abs(sh[i] - ref[i]);
        sq += d * d;
        if (d > maxAbs) maxAbs = d;
      }
      const rmse = Math.sqrt(sq / ref.length);
      worst = Math.max(worst, rmse);
      probes.push({ scene_index: p.scene_index, lod_mode: p.lod_mode, n_tokens: n, rmse, maxAbs });
    }
    return { kernels: this.engine.activeKernels, worst_rmse: worst, gate: 0.005, passed: worst <= 0.005, probes };
  }

  /** GPU (current kernel mode) vs exact FP32 CPU reference on the same dequantised weights. */
  public async parityVsCpu(id: string, bounces = 3.0): Promise<Record<string, unknown>> {
    const scene = this.scenes.get(id);
    if (!scene) throw new Error(`Unknown scene ${id}`);
    const ref = this.getCpuRef();
    const gpu = await this.engine.inferTokens(scene.tokens, false, true, null, bounces);
    const raw = await runRadiantCPU(scene.tokens, scene.nTokens, this.engine.header, ref.weights, ref.layout);
    const cpu = combineBounceSH(raw, scene.nTokens, bounces, Boolean(this.engine.header.isMultiBounce));
    let sq = 0;
    let maxAbs = 0;
    let nan = 0;
    for (let i = 0; i < cpu.length; i++) {
      const g = gpu[i];
      if (!Number.isFinite(g)) nan++;
      const d = Math.abs(g - cpu[i]);
      sq += d * d;
      if (d > maxAbs) maxAbs = d;
    }
    let refSq = 0;
    for (let i = 0; i < cpu.length; i++) refSq += cpu[i] * cpu[i];
    return {
      id,
      nTokens: scene.nTokens,
      kernels: this.engine.activeKernels,
      rmse: Math.sqrt(sq / Math.max(cpu.length, 1)),
      maxAbs,
      nonFinite: nan,
      refRms: Math.sqrt(refSq / Math.max(cpu.length, 1)),
    };
  }

  public async init(weightsUrl = '/artifacts/radiant_gi_q8.bin'): Promise<Record<string, unknown>> {
    if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const requiredFeatures: GPUFeatureName[] = [];
    for (const f of ['shader-f16', 'timestamp-query', 'subgroups'] as GPUFeatureName[]) {
      if (adapter.features.has(f)) requiredFeatures.push(f);
    }
    this.device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits: {
        maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
        maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
        maxComputeInvocationsPerWorkgroup: adapter.limits.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
        maxComputeWorkgroupSizeY: adapter.limits.maxComputeWorkgroupSizeY,
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 1024 * 1024 * 1024),
      },
    });
    this.device.addEventListener('uncapturederror', (ev) => {
      console.error('[bench] uncaptured GPU error:', (ev as GPUUncapturedErrorEvent).error.message);
    });
    this.engine = new RadiantComputeEngine(this.device);
    const resp = await fetch(weightsUrl);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${weightsUrl}`);
    this.weightsRaw = await resp.arrayBuffer();
    this.engine.loadWeightsFromBuffer(this.weightsRaw.slice(0));
    this.adapterInfo = {
      vendor: adapter.info?.vendor,
      architecture: adapter.info?.architecture,
      device: adapter.info?.device,
      description: adapter.info?.description,
      features: requiredFeatures,
      userAgent: navigator.userAgent,
      isQ8Turbo: this.engine.isQ8Turbo,
      hasF16: this.engine.hasF16,
      activeKernels: this.engine.activeKernels,
      timestampQuery: this.device.features.has('timestamp-query'),
      header: this.engine.header,
    };
    return this.adapterInfo;
  }

  public async buildScenes(
    lodModes: LODMode[] = ['auto', 'fixed32', 'eco', 'hero'],
    probesUrl = '/data/parity_probes.json',
  ): Promise<{ id: string; room: string; lodMode: string; nTokens: number }[]> {
    this.scenes.clear();
    for (const room of DEMO_ROOM_KEYS) {
      for (const lodMode of lodModes) {
        const set = tokenizeDemoRoom(room, lodMode);
        const id = `${room}:${lodMode}`;
        this.scenes.set(id, {
          id,
          room,
          lodMode,
          nTokens: set.nTokens,
          tokens: set.tokens,
          objects: set.objects,
        });
      }
    }
    const resp = await fetch(probesUrl);
    if (resp.ok) {
      const data = await resp.json();
      for (const p of data.probes) {
        const n: number = p.n_tokens;
        const tokens = new Float32Array(n * TOKEN_STRIDE);
        for (let i = 0; i < n; i++) for (let k = 0; k < TOKEN_STRIDE; k++) tokens[i * TOKEN_STRIDE + k] = p.tokens[i][k];
        const id = `probe${p.scene_index}:${p.lod_mode}`;
        this.scenes.set(id, { id, room: `probe${p.scene_index}`, lodMode: p.lod_mode, nTokens: n, tokens });
      }
    }
    return [...this.scenes.values()].map((s) => ({ id: s.id, room: s.room, lodMode: s.lodMode, nTokens: s.nTokens }));
  }

  public sceneObjects(id: string) {
    return this.scenes.get(id)?.objects ?? null;
  }

  /** Register an arbitrary token set (e.g. synthetic sizes for scaling sweeps). */
  public addSyntheticScene(id: string, baseId: string, nTokens: number): number {
    const base = this.scenes.get(baseId);
    if (!base) throw new Error(`Unknown base scene ${baseId}`);
    const tokens = new Float32Array(nTokens * TOKEN_STRIDE);
    for (let i = 0; i < nTokens; i++) {
      const src = (i % base.nTokens) * TOKEN_STRIDE;
      tokens.set(base.tokens.subarray(src, src + TOKEN_STRIDE), i * TOKEN_STRIDE);
      // Jitter repeated copies slightly so duplicated tokens are not exactly coincident.
      const rep = Math.floor(i / base.nTokens);
      tokens[i * TOKEN_STRIDE + 0] += rep * 0.013;
      tokens[i * TOKEN_STRIDE + 2] += rep * 0.007;
    }
    this.scenes.set(id, { id, room: 'synthetic', lodMode: `n${nTokens}`, nTokens, tokens });
    return nTokens;
  }

  /** Time the full forward pass with GPU timestamps. */
  public async timeScene(
    id: string,
    opts: { iters?: number; warmup?: number; perStage?: boolean } = {},
  ): Promise<Record<string, unknown>> {
    const scene = this.scenes.get(id);
    if (!scene) throw new Error(`Unknown scene ${id}`);
    const iters = opts.iters ?? 40;
    const warmup = opts.warmup ?? 8;
    const perStage = Boolean(opts.perStage);
    if (!this.engine.enableGpuTiming(perStage)) throw new Error('timestamp-query unavailable');

    const gpu: number[] = [];
    const span: number[] = [];
    const wall: number[] = [];
    const stageAcc = new Map<string, number[]>();
    for (let it = 0; it < warmup + iters; it++) {
      await this.engine.inferTokens(scene.tokens, false, true, null, 3.0);
      if (it < warmup) continue;
      gpu.push(this.engine.lastGpuMs);
      span.push(this.engine.lastGpuSpanMs);
      wall.push(this.engine.lastComputeMs);
      if (perStage) {
        const agg = new Map<string, number>();
        for (const st of this.engine.lastGpuStages) agg.set(st.label, (agg.get(st.label) ?? 0) + st.ms);
        for (const [k, v] of agg) {
          if (!stageAcc.has(k)) stageAcc.set(k, []);
          stageAcc.get(k)!.push(v);
        }
      }
    }
    const stages: Record<string, { median: number; min: number }> = {};
    for (const [k, v] of stageAcc) {
      const st = stats(v);
      stages[k] = { median: st.median, min: st.min };
    }
    return {
      id,
      nTokens: scene.nTokens,
      perStage,
      kernels: this.engine.activeKernels,
      forwardInfo: this.engine.lastForwardInfo,
      gpuMs: stats(gpu),
      gpuSpanMs: stats(span),
      wallMs: stats(wall),
      stages: perStage ? stages : undefined,
      nPasses: this.engine.lastGpuStages.length,
    };
  }

  /**
   * Frame-budgeted mode: time every slice of `iters` forward passes with GPU timestamps.
   * `yieldMode` 'raf' waits a display frame between slices (GPU idle in between, as in a page that
   * renders nothing else); 'immediate' submits slices back to back (GPU kept busy).
   */
  public async timeSliced(
    id: string,
    opts: { budgetMs?: number; iters?: number; warmup?: number; yieldMode?: 'raf' | 'immediate' } = {},
  ): Promise<Record<string, unknown>> {
    const scene = this.scenes.get(id);
    if (!scene) throw new Error(`Unknown scene ${id}`);
    const budgetMs = opts.budgetMs ?? 1.0;
    const iters = opts.iters ?? 12;
    const warmup = opts.warmup ?? 4;
    if (!this.engine.enableGpuTiming(false)) throw new Error('timestamp-query unavailable');
    const defaultYield = this.engine.frameYield;
    if (opts.yieldMode === 'immediate') this.engine.frameYield = () => Promise.resolve();
    this.engine.frameBudgetMs = budgetMs;
    const slices: number[] = [];
    const totals: number[] = [];
    const counts: number[] = [];
    const maxPerPass: number[] = [];
    const wall: number[] = [];
    try {
      for (let it = 0; it < warmup + iters; it++) {
        await this.engine.inferTokens(scene.tokens, false, true, null, 3.0);
        if (it < warmup) continue;
        const ms = this.engine.lastSliceGpuMs;
        counts.push(this.engine.lastSliceCount);
        if (ms.length === this.engine.lastSliceCount) {
          slices.push(...ms);
          totals.push(ms.reduce((a, b) => a + b, 0));
          maxPerPass.push(Math.max(...ms));
        }
        wall.push(this.engine.lastComputeMs);
      }
    } finally {
      this.engine.frameBudgetMs = 0;
      this.engine.frameYield = defaultYield;
    }
    const over = slices.filter((v) => v > budgetMs).length;
    return {
      id,
      nTokens: scene.nTokens,
      budgetMs,
      yieldMode: opts.yieldMode ?? 'raf',
      slicesPerPass: stats(counts),
      sliceGpuMs: stats(slices),
      maxSlicePerPassMs: stats(maxPerPass),
      totalGpuMsPerPass: stats(totals),
      wallMsPerPass: stats(wall),
      slicesOverBudget: over,
      slicesMeasured: slices.length,
      fractionWithinBudget: slices.length > 0 ? 1 - over / slices.length : 0,
    };
  }

  /** Run one forward pass and return the decoded local SH (for GPU <-> CPU parity checks). */
  public async infer(id: string, bounces = 3.0): Promise<number[]> {
    const scene = this.scenes.get(id);
    if (!scene) throw new Error(`Unknown scene ${id}`);
    const sh = await this.engine.inferTokens(scene.tokens, false, true, null, bounces);
    return Array.from(sh);
  }

  private _probeTimer: GpuTimer | null = null;
  private get probeTimer(): GpuTimer {
    if (!this._probeTimer) this._probeTimer = new GpuTimer(this.device, 8);
    return this._probeTimer;
  }

  public async aluProbe(opts: Parameters<typeof probeAluPeak>[2]): Promise<ProbeResult> {
    return probeAluPeak(this.device, this.probeTimer, opts);
  }

  public async bandwidthProbe(opts: Parameters<typeof probeBandwidth>[2]): Promise<ProbeResult> {
    return probeBandwidth(this.device, this.probeTimer, opts);
  }

  public async gemmLab(opts: GemmLabOpts): Promise<Record<string, unknown>> {
    return runGemmLab(this.device, this.probeTimer, opts);
  }

  public async dispatchProbe(n: number): Promise<ProbeResult> {
    return probeDispatchOverhead(this.device, this.probeTimer, n);
  }

  public sceneTokens(id: string): number[] {
    const scene = this.scenes.get(id);
    if (!scene) throw new Error(`Unknown scene ${id}`);
    return Array.from(scene.tokens);
  }
}

const harness = new BenchHarness();
(window as unknown as { __RADIANT_BENCH__: BenchHarness }).__RADIANT_BENCH__ = harness;
