/**
 * RADIANT v4 GPU forward pass: weight packing, workspace buffers, pipelines and the dispatch plan.
 *
 * The plan is a flat list of `ForwardStep` descriptors, so the caller can encode it into one compute
 * pass, into one timed pass per kernel (profiling), or spread it across frames under a GPU-time budget.
 */

import type { CPUWeightLayout } from './cpuFallback.ts';
import { f32ToF16Bits } from './half.ts';
import {
  GEMM_FLUSH_V4,
  type GemmKernelConfig,
  QKV_ROWS_PER_HEAD_V4,
  WGSL_BUILD_QKV_V4,
  WGSL_PREP_V4,
  WGSL_RMS_NORM_V4,
  buildAttentionV4WGSL,
  buildGemmV4WGSL,
  gemmKernelKey,
} from './kernelsV4.ts';
import { TOKEN_STRIDE } from './shMath.ts';

export interface ForwardV4Header {
  dModel: number;
  nHeads: number;
  nLayers: number;
  dFF: number;
  posScale: number;
  hasAreaPrior: boolean;
  isMultiBounce: boolean;
}

export interface ForwardStep {
  label: string;
  layer: number; // -1 for stem / head
  pipeline: GPUComputePipeline;
  bindGroup: GPUBindGroup;
  paramOffset: number;
  dispatch: [number, number, number];
  /** Multiply-accumulate operations performed by this step (for roofline accounting). */
  macs: number;
}

interface PackedGemm {
  wOff: number; // mat4x4 units
  bOff: number; // vec4 units
  inV4: number;
  outV4: number;
  K: number; // true (unpadded) input dim
  O: number; // true (unpadded) output dim
}

interface RowSpec {
  w: number; // float offset of the row's first weight, or -1 for a zero row
  b: number; // float offset of the row's bias, or -1
}

const PARAM_STRIDE = 256;
const MAX_PARAM_SLOTS = 160;
const INTR_PAD_DIM = 32;

function rowsOf(wOffU32: number, bOffU32: number, rows: number, K: number): RowSpec[] {
  const out: RowSpec[] = [];
  for (let r = 0; r < rows; r++) out.push({ w: wOffU32 * 2 + r * K, b: bOffU32 * 2 + r });
  return out;
}

export interface ForwardMacCount {
  /** Multiply-accumulates in dense layers (every weight meets every token exactly once). */
  gemm: number;
  /** Multiply-accumulates in attention: per layer and head, N^2 pairs x (32 score + 32 value) dims. */
  attention: number;
  total: number;
  /** GEMM MACs that depend only on token intrinsics (stem + layer-0 projections) and can be cached. */
  cacheable: number;
  /** Bytes of half-float weights every forward pass has to read. */
  weightBytesF16: number;
}

/**
 * Exact multiply-accumulate (MAC) count of one RADIANT forward pass at `nTokens`, from the architecture
 * alone. This is the arithmetic any classical dense evaluation must perform; the hardware roofline
 * (ROOFLINE.md) divides it by the GPU's peak MAC throughput.
 */
export function countForwardMacs(header: ForwardV4Header, nTokens: number): ForwardMacCount {
  const { dModel, nHeads, nLayers, dFF } = header;
  const head2 = header.isMultiBounce ? 36 : 12;
  const qkvRows = nHeads * 78; // 19 q + 19 k + 26 v + 7 geoQ + 7 geoK per head
  const stem = dModel * 13 + dModel * dModel;
  const perLayer = qkvRows * dModel + dModel * dModel + 2 * dFF * dModel;
  const head = dModel * dModel + head2 * dModel;
  const perToken = stem + nLayers * perLayer + head;
  const gemm = perToken * nTokens;
  const attention = nLayers * nHeads * nTokens * nTokens * 64;
  return {
    gemm,
    attention,
    total: gemm + attention,
    cacheable: (stem + qkvRows * dModel) * nTokens,
    weightBytesF16: perToken * 2,
  };
}

/**
 * Thread-shape selection, calibrated with GPU timestamps on Apple M1 (tests/gpu/run-gemm-lab.mjs).
 * A dispatch runs fastest with ~4-8k threads: fewer leaves the GPU idle behind each thread's serial
 * loop, more wastes time on per-thread prologue/epilogue.
 */
export function chooseGemmShape(K: number, O: number, nTokens: number): { C: 1 | 2 | 4 | 8; wgY: number } {
  const big = nTokens >= 192;
  const mid = nTokens >= 96;
  if (O >= 1024) {
    if (mid) return { C: 8, wgY: 8 };
    return { C: 2, wgY: 4 };
  }
  if (K >= 1024) {
    if (big) return { C: 4, wgY: 8 };
    if (mid) return { C: 2, wgY: 4 };
    return { C: 1, wgY: 4 };
  }
  if (O <= 64) return { C: 1, wgY: 8 };
  return { C: 2, wgY: 8 };
}

export class RadiantForwardV4 {
  public readonly header: ForwardV4Header;
  public readonly head2OutDim: number;
  /** Total multiply-accumulates in all weight matrices, per token (unpadded). */
  public readonly gemmMacsPerToken: number;
  public attentionTileBlocks: 1 | 2 | 4 = 1;
  /** Attention workgroup size; 0 = choose from the token count. */
  public attentionWorkgroupSize = 0;
  /** Key-range split per (query, head); 0 = choose from the token count. */
  public attentionSplit: 0 | 1 | 2 | 4 = 0;
  /** Reuse stem + layer-0 projections while token intrinsics (area/material/emission) are unchanged. */
  public stemCacheEnabled = true;
  public lastPlanUsedStemCache = false;

  private readonly device: GPUDevice;
  private readonly wmBuf: GPUBuffer;
  private readonly auxBuf: GPUBuffer;
  private readonly ringBuf: GPUBuffer;
  private readonly paramsCPU = new Uint32Array((PARAM_STRIDE * MAX_PARAM_SLOTS) / 4);
  private readonly paramsF32 = new Float32Array(this.paramsCPU.buffer);

  private gStem1!: PackedGemm;
  private gStem2!: PackedGemm;
  private gLayers: { norm1: number; qkv: PackedGemm; wO: PackedGemm; norm2: number; fc1: PackedGemm; fc2: PackedGemm }[] = [];
  private gFinalNorm = 0;
  private gHead1!: PackedGemm;
  private gHead2!: PackedGemm;

  private readonly gemmLayout: GPUBindGroupLayout;
  private readonly gemmPipelineLayout: GPUPipelineLayout;
  private readonly gemmPipes = new Map<string, GPUComputePipeline>();
  private readonly attnPipes = new Map<number, GPUComputePipeline>();
  private readonly attnLayout: GPUPipelineLayout;
  private pipeCentroid: GPUComputePipeline;
  private pipePrep: GPUComputePipeline;
  private pipeRms: GPUComputePipeline;
  private pipeBuild: GPUComputePipeline;

  private capacity = 0;
  private tokensBuf: GPUBuffer | null = null;
  private rawHeadBuf: GPUBuffer | null = null;
  private centroidBuf!: GPUBuffer;
  private geoBuf!: GPUBuffer;
  private intrBuf!: GPUBuffer;
  private x0Buf!: GPUBuffer;
  private xABuf!: GPUBuffer;
  private xBBuf!: GPUBuffer;
  private xnBuf!: GPUBuffer;
  private t16Buf!: GPUBuffer;
  private ffnBuf!: GPUBuffer;
  private qkv0Buf!: GPUBuffer;
  private qkvBuf!: GPUBuffer;
  private qBuf!: GPUBuffer;
  private ktBuf!: GPUBuffer;
  private vtBuf!: GPUBuffer;
  private mergedBuf!: GPUBuffer;
  private bgCache = new Map<string, GPUBindGroup>();
  private bufIds = new WeakMap<GPUBuffer, number>();
  private nextBufId = 1;

  // Stem cache state
  private stemKey: Float32Array | null = null;
  private stemKeyTokens = 0;
  private stemBuffersValid = false;

  constructor(device: GPUDevice, header: ForwardV4Header, weights: Float32Array, layout: CPUWeightLayout, centroidWGSL: string) {
    this.device = device;
    this.header = header;
    this.head2OutDim = header.isMultiBounce ? 36 : 12;
    const { dModel, nHeads, nLayers, dFF } = header;
    if (dModel % 32 !== 0 || dFF % 32 !== 0) {
      throw new Error(`RadiantForwardV4 requires dModel/dFF divisible by 32 (got ${dModel}, ${dFF})`);
    }

    // ---------------------------------------------------------------------
    // 1. Describe every GEMM as a list of weight rows (allows fusing / re-ordering for free).
    // ---------------------------------------------------------------------
    const specs: { rows: RowSpec[]; K: number }[] = [];
    const addSpec = (rows: RowSpec[], K: number): number => {
      specs.push({ rows, K });
      return specs.length - 1;
    };
    const iStem1 = addSpec(rowsOf(layout.stem1W, layout.stem1B, dModel, 13), 13);
    const iStem2 = addSpec(rowsOf(layout.stem2W, layout.stem2B, dModel, dModel), dModel);
    const iLayers: { qkv: number; wO: number; fc1: number; fc2: number }[] = [];
    const Z: RowSpec = { w: -1, b: -1 };
    for (let l = 0; l < nLayers; l++) {
      const L = layout.layers[l];
      const qSem = rowsOf(L.qSemW, L.qSemB, nHeads * 19, dModel);
      const kSem = rowsOf(L.kSemW, L.kSemB, nHeads * 19, dModel);
      const vInv = rowsOf(L.vInvW, L.vInvB, nHeads * 26, dModel);
      const geoQ = rowsOf(L.geoQW, L.geoQB, nHeads * 7, dModel);
      const geoK = rowsOf(L.geoKW, L.geoKB, nHeads * 7, dModel);
      // Per-head, vec4-aligned fused layout (see WGSL_BUILD_QKV_V4):
      //   [0..18] q_sem | [19] alpha | [20..38] k_sem | [39] beta | [40..65] v | [66..71] geoQ[1..6]
      //   | [72..77] geoK[1..6] | [78..79] zero
      const fused: RowSpec[] = [];
      for (let h = 0; h < nHeads; h++) {
        for (let s = 0; s < 19; s++) fused.push(qSem[h * 19 + s]);
        fused.push(geoQ[h * 7]);
        for (let s = 0; s < 19; s++) fused.push(kSem[h * 19 + s]);
        fused.push(geoK[h * 7]);
        for (let s = 0; s < 26; s++) fused.push(vInv[h * 26 + s]);
        for (let s = 1; s < 7; s++) fused.push(geoQ[h * 7 + s]);
        for (let s = 1; s < 7; s++) fused.push(geoK[h * 7 + s]);
        fused.push(Z, Z);
      }
      iLayers.push({
        qkv: addSpec(fused, dModel),
        wO: addSpec(rowsOf(L.wOW, L.wOB, dModel, dModel), dModel),
        fc1: addSpec(rowsOf(L.fc1W, L.fc1B, dFF, dModel), dModel),
        fc2: addSpec(rowsOf(L.fc2W, L.fc2B, dModel, dFF), dFF),
      });
    }
    const iHead1 = addSpec(rowsOf(layout.head1W, layout.head1B, dModel, dModel), dModel);
    const iHead2 = addSpec(rowsOf(layout.head2W, layout.head2B, this.head2OutDim, dModel), dModel);

    // ---------------------------------------------------------------------
    // 2. Pack weights as mat4x4<f16> (column j = input 4*kq + j, row r = output 4*og + r) + f32 aux.
    // ---------------------------------------------------------------------
    const padK = (K: number) => Math.ceil(K / (GEMM_FLUSH_V4 * 4)) * GEMM_FLUSH_V4 * 4;
    let totalMats = 0;
    let totalAuxV4 = 0;
    let macs = 0;
    for (const s of specs) {
      const outV4 = Math.ceil(s.rows.length / 4);
      totalMats += outV4 * (padK(s.K) / 4);
      totalAuxV4 += outV4;
      for (const r of s.rows) if (r.w >= 0) macs += s.K;
    }
    this.gemmMacsPerToken = macs;
    const gainV4 = dModel / 4;
    totalAuxV4 += gainV4 * (2 * nLayers + 1);

    const wm = new Uint16Array(totalMats * 16);
    const aux = new Float32Array(totalAuxV4 * 4);
    let matCursor = 0;
    let auxCursor = 0;
    const packed: PackedGemm[] = [];
    for (const s of specs) {
      const O = s.rows.length;
      const outV4 = Math.ceil(O / 4);
      const inV4 = padK(s.K) / 4;
      const wOff = matCursor;
      const bOff = auxCursor;
      for (let og = 0; og < outV4; og++) {
        for (let r = 0; r < 4; r++) {
          const row = og * 4 + r < O ? s.rows[og * 4 + r] : Z;
          if (row.b >= 0) aux[(bOff + og) * 4 + r] = weights[row.b];
          if (row.w < 0) continue;
          const src = row.w;
          const dstRow = (wOff + og * inV4) * 16 + r;
          for (let k = 0; k < s.K; k++) {
            // element (kq = k >> 2, column j = k & 3, row r)
            wm[dstRow + (k >> 2) * 16 + (k & 3) * 4] = f32ToF16Bits(weights[src + k]);
          }
        }
      }
      matCursor += outV4 * inV4;
      auxCursor += outV4;
      packed.push({ wOff, bOff, inV4, outV4, K: s.K, O });
    }
    const packGain = (offU32: number): number => {
      const g = auxCursor;
      aux.set(weights.subarray(offU32 * 2, offU32 * 2 + dModel), g * 4);
      auxCursor += gainV4;
      return g;
    };
    this.gStem1 = packed[iStem1];
    this.gStem2 = packed[iStem2];
    for (let l = 0; l < nLayers; l++) {
      const L = layout.layers[l];
      this.gLayers.push({
        norm1: packGain(L.norm1W),
        qkv: packed[iLayers[l].qkv],
        wO: packed[iLayers[l].wO],
        norm2: packGain(L.norm2W),
        fc1: packed[iLayers[l].fc1],
        fc2: packed[iLayers[l].fc2],
      });
    }
    this.gFinalNorm = packGain(layout.finalNormW);
    this.gHead1 = packed[iHead1];
    this.gHead2 = packed[iHead2];

    this.wmBuf = device.createBuffer({ size: wm.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.wmBuf, 0, wm);
    this.auxBuf = device.createBuffer({ size: aux.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.auxBuf, 0, aux);
    this.ringBuf = device.createBuffer({
      size: PARAM_STRIDE * MAX_PARAM_SLOTS,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // ---------------------------------------------------------------------
    // 3. Pipelines (explicit layouts, dynamic uniform offset on binding 0).
    // ---------------------------------------------------------------------
    const mkLayout = (storage: GPUBufferBindingType[]): GPUBindGroupLayout =>
      device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 32 } },
          ...storage.map((type, i) => ({ binding: i + 1, visibility: GPUShaderStage.COMPUTE, buffer: { type } })),
        ],
      });
    const mkPipe = (code: string, bgl: GPUBindGroupLayout): GPUComputePipeline =>
      device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
    const RO: GPUBufferBindingType = 'read-only-storage';
    const RW: GPUBufferBindingType = 'storage';
    this.gemmLayout = mkLayout([RO, RO, RO, RO, RW]);
    this.gemmPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.gemmLayout] });
    this.attnLayout = device.createPipelineLayout({ bindGroupLayouts: [mkLayout([RO, RO, RO, RO, RW])] });
    this.pipeCentroid = mkPipe(centroidWGSL, mkLayout([RO, RW]));
    this.pipePrep = mkPipe(WGSL_PREP_V4, mkLayout([RO, RO, RW, RW]));
    this.pipeRms = mkPipe(WGSL_RMS_NORM_V4, mkLayout([RO, RO, RW]));
    this.pipeBuild = mkPipe(WGSL_BUILD_QKV_V4, mkLayout([RO, RO, RW, RW, RW]));
  }

  private gemmPipe(cfg: GemmKernelConfig): GPUComputePipeline {
    const key = gemmKernelKey(cfg);
    let pipe = this.gemmPipes.get(key);
    if (!pipe) {
      pipe = this.device.createComputePipeline({
        layout: this.gemmPipelineLayout,
        compute: { module: this.device.createShaderModule({ code: buildGemmV4WGSL(cfg) }), entryPoint: 'main' },
      });
      this.gemmPipes.set(key, pipe);
    }
    return pipe;
  }

  private attnPipe(tb: 1 | 2 | 4, split: 1 | 2 | 4, wg: number): GPUComputePipeline {
    const key = (tb * 8 + split) * 4096 + wg;
    let pipe = this.attnPipes.get(key);
    if (!pipe) {
      pipe = this.device.createComputePipeline({
        layout: this.attnLayout,
        compute: { module: this.device.createShaderModule({ code: buildAttentionV4WGSL(tb, wg, split) }), entryPoint: 'main' },
      });
      this.attnPipes.set(key, pipe);
    }
    return pipe;
  }

  /**
   * Threads per (query, head). The attention kernel is latency-bound until roughly 3-4k threads are
   * in flight (Apple M1), so small token counts split the key range across more threads.
   */
  public attentionSplitFor(nTokens: number): 1 | 2 | 4 {
    if (this.attentionSplit !== 0) return this.attentionSplit;
    // Calibrated on Apple M1: two threads per (query, head) wins from 132 to 592 tokens; four only
    // pays off while the dispatch would otherwise leave most of the GPU idle.
    return nTokens * this.header.nHeads * 4 <= 2600 ? 4 : 2;
  }

  public attentionWorkgroupFor(nTokens: number): number {
    if (this.attentionWorkgroupSize !== 0) return this.attentionWorkgroupSize;
    return nTokens >= 280 ? 64 : 32;
  }

  /** Pre-compile every pipeline a forward pass at `nTokens` needs (avoids a first-frame hitch). */
  public warmPipelines(nTokens: number): void {
    const { dModel, dFF, nHeads } = this.header;
    const shapes: [number, number, boolean][] = [
      [INTR_PAD_DIM, dModel, true],
      [dModel, dModel, false],
      [dModel, nHeads * QKV_ROWS_PER_HEAD_V4, false],
      [dModel, dFF, true],
      [dFF, dModel, false],
      [dModel, dModel, true],
      [dModel, this.head2OutDim, false],
    ];
    for (const [K, O, outF16] of shapes) {
      const s = chooseGemmShape(K, O, nTokens);
      this.gemmPipe({ C: s.C, wgX: 8, wgY: s.wgY, outF16 });
    }
    this.attnPipe(this.attentionTileBlocks, this.attentionSplitFor(nTokens), this.attentionWorkgroupFor(nTokens));
  }

  public get tokenCapacity(): number {
    return this.capacity;
  }

  /** (Re)allocate workspace buffers and attach the engine-owned token input / raw head output buffers. */
  public configure(capacity: number, tokensBuf: GPUBuffer, rawHeadBuf: GPUBuffer): void {
    const device = this.device;
    const { dModel, nHeads, dFF } = this.header;
    if (capacity !== this.capacity) {
      for (const b of [
        this.centroidBuf, this.geoBuf, this.intrBuf, this.x0Buf, this.xABuf, this.xBBuf, this.xnBuf, this.t16Buf,
        this.ffnBuf, this.qkv0Buf, this.qkvBuf, this.qBuf, this.ktBuf, this.vtBuf, this.mergedBuf,
      ]) {
        if (b) b.destroy();
      }
      const mk = (bytes: number): GPUBuffer =>
        device.createBuffer({
          size: Math.max(32, Math.ceil(bytes / 4) * 4),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
      const nb = Math.ceil(capacity / 4);
      const qkvDim = nHeads * QKV_ROWS_PER_HEAD_V4;
      this.capacity = capacity;
      this.centroidBuf = mk(16);
      this.geoBuf = mk(capacity * 16 * 4);
      this.intrBuf = mk(capacity * INTR_PAD_DIM * 2);
      this.x0Buf = mk(capacity * dModel * 4);
      this.xABuf = mk(capacity * dModel * 4);
      this.xBBuf = mk(capacity * dModel * 4);
      this.xnBuf = mk(capacity * dModel * 2);
      this.t16Buf = mk(capacity * dModel * 2);
      this.ffnBuf = mk(capacity * dFF * 2);
      this.qkv0Buf = mk(capacity * qkvDim * 4);
      this.qkvBuf = mk(capacity * qkvDim * 4);
      this.qBuf = mk(capacity * nHeads * 32 * 2);
      this.ktBuf = mk(nHeads * nb * 8 * 32);
      this.vtBuf = mk(nHeads * nb * 8 * 32);
      this.mergedBuf = mk(capacity * dModel * 2);
      this.bgCache.clear();
      this.invalidateStemCache();
    }
    if (tokensBuf !== this.tokensBuf || rawHeadBuf !== this.rawHeadBuf) {
      this.tokensBuf = tokensBuf;
      this.rawHeadBuf = rawHeadBuf;
      this.bgCache.clear();
    }
  }

  public invalidateStemCache(): void {
    this.stemBuffersValid = false;
    this.stemKey = null;
    this.stemKeyTokens = 0;
  }

  /** Mark the stem buffers as produced for the intrinsics captured by the last `plan()` call. */
  public commitStemCache(): void {
    if (this.stemKey) this.stemBuffersValid = true;
  }

  private bufId(b: GPUBuffer): number {
    let id = this.bufIds.get(b);
    if (!id) {
      id = this.nextBufId++;
      this.bufIds.set(b, id);
    }
    return id;
  }

  private bg(pipe: GPUComputePipeline, kind: string, bufs: GPUBuffer[]): GPUBindGroup {
    const key = `${kind}:${bufs.map((b) => this.bufId(b)).join(',')}`;
    let g = this.bgCache.get(key);
    if (!g) {
      g = this.device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.ringBuf, offset: 0, size: 32 } },
          ...bufs.map((buffer, i) => ({ binding: i + 1, resource: { buffer } })),
        ],
      });
      this.bgCache.set(key, g);
    }
    return g;
  }

  private intrinsicsUnchanged(tokens: Float32Array, nTokens: number): boolean {
    const key = this.stemKey;
    if (!key || this.stemKeyTokens !== nTokens) return false;
    for (let i = 0; i < nTokens; i++) {
      const tb = i * TOKEN_STRIDE + 12;
      const kb = i * 9;
      for (let k = 0; k < 9; k++) {
        if (key[kb + k] !== tokens[tb + k]) return false;
      }
    }
    return true;
  }

  private captureIntrinsics(tokens: Float32Array, nTokens: number): void {
    if (!this.stemKey || this.stemKey.length < nTokens * 9) this.stemKey = new Float32Array(nTokens * 9);
    for (let i = 0; i < nTokens; i++) {
      const tb = i * TOKEN_STRIDE + 12;
      this.stemKey.set(tokens.subarray(tb, tb + 9), i * 9);
    }
    this.stemKeyTokens = nTokens;
  }

  /**
   * Build the dispatch plan for `nTokens` tokens and upload its uniform parameters.
   * Ends with `rawHeadBuf` holding the [N][head2OutDim] raw head outputs (decode/pack stay in the engine).
   */
  public plan(tokens: Float32Array, nTokens: number): ForwardStep[] {
    if (!this.tokensBuf || !this.rawHeadBuf || nTokens > this.capacity) {
      throw new Error('RadiantForwardV4.plan() called before configure() or beyond capacity');
    }
    const { dModel, nHeads, nLayers, dFF, posScale, hasAreaPrior } = this.header;
    const N = nTokens;
    const NB = Math.ceil(N / 4);
    const steps: ForwardStep[] = [];
    let slot = 0;
    const push = (vals: number[], f32At = -1, f32Val = 0): number => {
      if (slot >= MAX_PARAM_SLOTS) throw new Error('RadiantForwardV4 param ring overflow');
      const s = slot++;
      const base = (s * PARAM_STRIDE) >> 2;
      for (let k = 0; k < 8; k++) this.paramsCPU[base + k] = (vals[k] ?? 0) >>> 0;
      if (f32At >= 0) this.paramsF32[base + f32At] = f32Val;
      return s * PARAM_STRIDE;
    };
    const tokensBuf = this.tokensBuf;
    const dummyRes = this.geoBuf;

    const gemm = (
      label: string, layer: number, g: PackedGemm,
      x: GPUBuffer, res: GPUBuffer | null, y: GPUBuffer,
      gelu: boolean, outF16: boolean,
    ): void => {
      const shape = chooseGemmShape(g.inV4 * 4, g.outV4 * 4, N);
      const cfg: GemmKernelConfig = { C: shape.C, wgX: 8, wgY: shape.wgY, outF16 };
      const pipe = this.gemmPipe(cfg);
      steps.push({
        label,
        layer,
        pipeline: pipe,
        bindGroup: this.bg(pipe, 'gemm', [x, this.wmBuf, this.auxBuf, res ?? dummyRes, y]),
        paramOffset: push([N, g.inV4, g.outV4, g.wOff, g.bOff, (gelu ? 1 : 0) | (res ? 2 : 0), 0, 0]),
        dispatch: [Math.ceil(g.outV4 / cfg.wgX), Math.ceil(Math.ceil(N / cfg.C) / cfg.wgY), 1],
        macs: N * g.K * g.O,
      });
    };
    const rms = (label: string, layer: number, gOff: number, x: GPUBuffer): void => {
      steps.push({
        label,
        layer,
        pipeline: this.pipeRms,
        bindGroup: this.bg(this.pipeRms, 'rms', [x, this.auxBuf, this.xnBuf]),
        paramOffset: push([N, dModel / 4, gOff, 0]),
        dispatch: [N, 1, 1],
        macs: N * dModel,
      });
    };

    steps.push({
      label: 'centroid',
      layer: -1,
      pipeline: this.pipeCentroid,
      bindGroup: this.bg(this.pipeCentroid, 'centroid', [tokensBuf, this.centroidBuf]),
      paramOffset: push([N, 0, 0, 0]),
      dispatch: [1, 1, 1],
      macs: 0,
    });
    steps.push({
      label: 'prep',
      layer: -1,
      pipeline: this.pipePrep,
      bindGroup: this.bg(this.pipePrep, 'prep', [tokensBuf, this.centroidBuf, this.geoBuf, this.intrBuf]),
      paramOffset: push([N, 0, hasAreaPrior ? 1 : 0, 0], 1, posScale),
      dispatch: [Math.ceil(N / 64), 1, 1],
      macs: 0,
    });

    const reuseStem = this.stemCacheEnabled && this.stemBuffersValid && this.intrinsicsUnchanged(tokens, N);
    this.lastPlanUsedStemCache = reuseStem;
    if (!reuseStem) {
      this.stemBuffersValid = false;
      this.captureIntrinsics(tokens, N);
      gemm('stem1', -1, this.gStem1, this.intrBuf, null, this.t16Buf, true, true);
      gemm('stem2', -1, this.gStem2, this.t16Buf, null, this.x0Buf, false, false);
    }

    const TB = this.attentionTileBlocks;
    const split = this.attentionSplitFor(N);
    const attnWG = this.attentionWorkgroupFor(N);
    const attn = this.attnPipe(TB, split, attnWG);
    const segBlocks = Math.ceil(Math.ceil(NB / split) / TB) * TB;
    for (let l = 0; l < nLayers; l++) {
      const L = this.gLayers[l];
      const xIn = l === 0 ? this.x0Buf : this.xABuf;
      const qkvOut = l === 0 ? this.qkv0Buf : this.qkvBuf;
      if (l > 0 || !reuseStem) {
        rms('rms1', l, L.norm1, xIn);
        gemm('qkvProj', l, L.qkv, this.xnBuf, null, qkvOut, false, false);
      }
      steps.push({
        label: 'qkvBuild',
        layer: l,
        pipeline: this.pipeBuild,
        bindGroup: this.bg(this.pipeBuild, 'build', [this.geoBuf, qkvOut, this.qBuf, this.ktBuf, this.vtBuf]),
        paramOffset: push([N, nHeads, NB, 0]),
        dispatch: [Math.ceil((NB * 4 * nHeads) / 64), 1, 1],
        macs: 0,
      });
      steps.push({
        label: 'attn',
        layer: l,
        pipeline: attn,
        bindGroup: this.bg(attn, 'attn', [this.geoBuf, this.qBuf, this.ktBuf, this.vtBuf, this.mergedBuf]),
        paramOffset: push([N, nHeads, NB, segBlocks]),
        dispatch: [Math.ceil((N * split) / attnWG), nHeads, 1],
        macs: nHeads * N * N * 64,
      });
      gemm('wO', l, L.wO, this.mergedBuf, xIn, this.xBBuf, false, false);
      rms('rms2', l, L.norm2, this.xBBuf);
      gemm('fc1', l, L.fc1, this.xnBuf, null, this.ffnBuf, true, true);
      gemm('fc2', l, L.fc2, this.ffnBuf, this.xBBuf, this.xABuf, false, false);
    }

    rms('finalNorm', -1, this.gFinalNorm, this.xABuf);
    gemm('head1', -1, this.gHead1, this.xnBuf, null, this.t16Buf, true, true);
    gemm('head2', -1, this.gHead2, this.t16Buf, null, this.rawHeadBuf, false, false);

    this.device.queue.writeBuffer(this.ringBuf, 0, this.paramsCPU.buffer, 0, slot * PARAM_STRIDE);
    void dFF;
    return steps;
  }

  /** Exact multiply-accumulate count of a full forward pass at `nTokens` (no caching). */
  public totalMacs(nTokens: number): ForwardMacCount {
    return countForwardMacs(this.header, nTokens);
  }

  public destroy(): void {
    for (const b of [
      this.wmBuf, this.auxBuf, this.ringBuf, this.centroidBuf, this.geoBuf, this.intrBuf, this.x0Buf, this.xABuf,
      this.xBBuf, this.xnBuf, this.t16Buf, this.ffnBuf, this.qkv0Buf, this.qkvBuf, this.qBuf, this.ktBuf, this.vtBuf,
      this.mergedBuf,
    ]) {
      if (b) b.destroy();
    }
    this.bgCache.clear();
    this.capacity = 0;
  }
}

export function encodeForwardSteps(pass: GPUComputePassEncoder, steps: ForwardStep[], from = 0, to = steps.length): void {
  for (let i = from; i < to; i++) {
    const s = steps[i];
    pass.setPipeline(s.pipeline);
    pass.setBindGroup(0, s.bindGroup, [s.paramOffset]);
    pass.dispatchWorkgroups(s.dispatch[0], s.dispatch[1], s.dispatch[2]);
  }
}
