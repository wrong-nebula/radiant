/**
 * GEMM kernel laboratory: candidate WGSL formulations of Y[t,o] = sum_k X[t,k] * W[o,k] measured with
 * GPU timestamps on the real layer shapes, each checked against an f64 CPU reference.
 */
import { GpuTimer } from '../../src/radiant/gpuTimer.ts';
import { buildLinearQ8WGSL } from '../../src/radiant/wgslTurboQ8.ts';

export interface GemmLabOpts {
  variant: string;
  N: number;
  K: number;
  O: number;
  C?: number; // tokens per thread
  R4?: number; // output vec4 groups per thread
  FL?: number; // f16 partial-sum flush interval, in vec4 (4-k) steps
  wgX?: number;
  wgY?: number;
  tokMajor?: boolean; // gid.x indexes token groups instead of output groups
  xF32?: boolean; // keep X as f32 in memory and convert on load
  dual?: boolean; // two alternating f16 accumulator sets
  KT?: number; // shared-tile K extent in vec4 steps
  TT?: number; // shared-tile tokens per workgroup
  TOG?: number; // shared-tile output groups per workgroup
  reps?: number;
  seed?: number;
  inner?: number; // dispatch repetitions inside the timed pass
  warm?: number; // untimed warm-up dispatches preceding the timed pass
}

function mulberry32(a: number) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rnd: () => number) {
  const u = Math.max(rnd(), 1e-12);
  const v = rnd();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);
export function toF16Bits(val: number): number {
  f32buf[0] = val;
  const x = u32buf[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >> (1 - exp);
    if (mant & 0x1000) mant += 0x2000;
    return sign | (mant >> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  if (mant & 0x1000) {
    mant += 0x2000;
    if (mant & 0x800000) {
      mant = 0;
      exp += 1;
      if (exp >= 31) return sign | 0x7c00;
    }
  }
  return sign | (exp << 10) | (mant >> 13);
}
export function f16BitsToNumber(h: number): number {
  const s = (h & 0x8000) ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * Math.pow(2, -24);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

/** Variant A: axpy form, direct global loads, f16 X + K-major f16 W, f16 partial sums flushed to f32. */
function wgslAxpyDirect(o: Required<Pick<GemmLabOpts, 'C' | 'R4' | 'FL' | 'wgX' | 'wgY' | 'tokMajor'>>): string {
  const { C, R4, FL, wgX, wgY, tokMajor } = o;
  const L: string[] = [];
  L.push('enable f16;');
  L.push('struct P { n_tokens: u32, in_v4: u32, out_v4: u32, _p: u32 };');
  L.push('@group(0) @binding(0) var<uniform> p: P;');
  L.push('@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;');
  L.push('@group(0) @binding(2) var<storage, read> WT: array<vec4<f16>>;');
  L.push('@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;');
  L.push(`@compute @workgroup_size(${wgX}, ${wgY})`);
  L.push('fn main(@builtin(global_invocation_id) gid: vec3<u32>) {');
  L.push(tokMajor ? `  let og0 = gid.y * ${R4}u; let t0 = gid.x * ${C}u;` : `  let og0 = gid.x * ${R4}u; let t0 = gid.y * ${C}u;`);
  L.push('  if (og0 >= p.out_v4 || t0 >= p.n_tokens) { return; }');
  L.push('  let in_v4 = p.in_v4; let K = in_v4 * 4u;');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`  var s${c}_${r} = vec4<f32>(0.0);`);
  for (let c = 0; c < C; c++) L.push(`  let xb${c} = min(t0 + ${c}u, p.n_tokens - 1u) * in_v4;`);
  for (let r = 0; r < R4; r++) L.push(`  let wb${r} = min(og0 + ${r}u, p.out_v4 - 1u) * K;`);
  L.push(`  for (var kb: u32 = 0u; kb < in_v4; kb += ${FL}u) {`);
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    var a${c}_${r} = vec4<f16>(0.0h);`);
  L.push(`    for (var q: u32 = 0u; q < ${FL}u; q++) {`);
  L.push('      let kq = kb + q;');
  for (let c = 0; c < C; c++) L.push(`      let x${c} = X[xb${c} + kq];`);
  for (let r = 0; r < R4; r++) {
    L.push(`      let w${r}0 = WT[wb${r} + kq * 4u]; let w${r}1 = WT[wb${r} + kq * 4u + 1u]; let w${r}2 = WT[wb${r} + kq * 4u + 2u]; let w${r}3 = WT[wb${r} + kq * 4u + 3u];`);
  }
  const comp = ['x', 'y', 'z', 'w'];
  for (let j = 0; j < 4; j++) {
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`      a${c}_${r} = fma(vec4<f16>(x${c}.${comp[j]}), w${r}${j}, a${c}_${r});`);
  }
  L.push('    }');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    s${c}_${r} += vec4<f32>(a${c}_${r});`);
  L.push('  }');
  for (let c = 0; c < C; c++) {
    L.push(`  if (t0 + ${c}u < p.n_tokens) {`);
    for (let r = 0; r < R4; r++) L.push(`    if (og0 + ${r}u < p.out_v4) { Y[(t0 + ${c}u) * p.out_v4 + og0 + ${r}u] = s${c}_${r}; }`);
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

/** Variant D: dot form, direct global loads, f16 X + row-major f16 W (R outputs x C tokens register block). */
function wgslDotDirect(o: Required<Pick<GemmLabOpts, 'C' | 'R4' | 'FL' | 'wgX' | 'wgY' | 'tokMajor'>>): string {
  const { C, R4, FL, wgX, wgY, tokMajor } = o;
  const R = R4 * 4;
  const L: string[] = [];
  L.push('enable f16;');
  L.push('struct P { n_tokens: u32, in_v4: u32, out_v4: u32, _p: u32 };');
  L.push('@group(0) @binding(0) var<uniform> p: P;');
  L.push('@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;');
  L.push('@group(0) @binding(2) var<storage, read> W: array<vec4<f16>>;');
  L.push('@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;');
  L.push(`@compute @workgroup_size(${wgX}, ${wgY})`);
  L.push('fn main(@builtin(global_invocation_id) gid: vec3<u32>) {');
  L.push(tokMajor ? `  let og0 = gid.y * ${R4}u; let t0 = gid.x * ${C}u;` : `  let og0 = gid.x * ${R4}u; let t0 = gid.y * ${C}u;`);
  L.push('  if (og0 >= p.out_v4 || t0 >= p.n_tokens) { return; }');
  L.push('  let in_v4 = p.in_v4;');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`  var s${c}_${r} = vec4<f32>(0.0);`);
  for (let c = 0; c < C; c++) L.push(`  let xb${c} = min(t0 + ${c}u, p.n_tokens - 1u) * in_v4;`);
  for (let r = 0; r < R; r++) L.push(`  let wb${r} = min(og0 * 4u + ${r}u, p.out_v4 * 4u - 1u) * in_v4;`);
  L.push(`  for (var kb: u32 = 0u; kb < in_v4; kb += ${FL}u) {`);
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    var a${c}_${r} = vec4<f16>(0.0h);`);
  L.push(`    for (var q: u32 = 0u; q < ${FL}u; q++) {`);
  L.push('      let kq = kb + q;');
  for (let c = 0; c < C; c++) L.push(`      let x${c} = X[xb${c} + kq];`);
  for (let r = 0; r < R; r++) L.push(`      let w${r} = W[wb${r} + kq];`);
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) {
    L.push(`      a${c}_${r} += vec4<f16>(dot(x${c}, w${r * 4}), dot(x${c}, w${r * 4 + 1}), dot(x${c}, w${r * 4 + 2}), dot(x${c}, w${r * 4 + 3}));`);
  }
  L.push('    }');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    s${c}_${r} += vec4<f32>(a${c}_${r});`);
  L.push('  }');
  for (let c = 0; c < C; c++) {
    L.push(`  if (t0 + ${c}u < p.n_tokens) {`);
    for (let r = 0; r < R4; r++) L.push(`    if (og0 + ${r}u < p.out_v4) { Y[(t0 + ${c}u) * p.out_v4 + og0 + ${r}u] = s${c}_${r}; }`);
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

/**
 * Variant M: matrix form. W is stored as array<mat4x4<f16>> [O/4][K/4] (4 output rows x 4 inputs per
 * matrix), X as array<vec4<f16>>; the inner operation is `a_c += M * x_c` (16 MACs per mat-vec).
 */
function wgslMatDirect(o: Required<Pick<GemmLabOpts, 'C' | 'R4' | 'FL' | 'wgX' | 'wgY' | 'tokMajor'>> & { xF32?: boolean; dual?: boolean }): string {
  const { C, R4, FL, wgX, wgY, tokMajor } = o;
  const xF32 = Boolean(o.xF32);
  const L: string[] = [];
  L.push('enable f16;');
  L.push('struct P { n_tokens: u32, in_v4: u32, out_v4: u32, _p: u32 };');
  L.push('@group(0) @binding(0) var<uniform> p: P;');
  L.push(`@group(0) @binding(1) var<storage, read> X: array<vec4<${xF32 ? 'f32' : 'f16'}>>;`);
  L.push('@group(0) @binding(2) var<storage, read> WM: array<mat4x4<f16>>;');
  L.push('@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;');
  L.push(`@compute @workgroup_size(${wgX}, ${wgY})`);
  L.push('fn main(@builtin(global_invocation_id) gid: vec3<u32>) {');
  L.push(tokMajor ? `  let og0 = gid.y * ${R4}u; let t0 = gid.x * ${C}u;` : `  let og0 = gid.x * ${R4}u; let t0 = gid.y * ${C}u;`);
  L.push('  if (og0 >= p.out_v4 || t0 >= p.n_tokens) { return; }');
  L.push('  let in_v4 = p.in_v4;');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`  var s${c}_${r} = vec4<f32>(0.0);`);
  for (let c = 0; c < C; c++) L.push(`  let xb${c} = min(t0 + ${c}u, p.n_tokens - 1u) * in_v4;`);
  for (let r = 0; r < R4; r++) L.push(`  let wb${r} = min(og0 + ${r}u, p.out_v4 - 1u) * in_v4;`);
  L.push(`  for (var kb: u32 = 0u; kb < in_v4; kb += ${FL}u) {`);
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    var a${c}_${r} = vec4<f16>(0.0h);`);
  L.push(`    for (var q: u32 = 0u; q < ${FL}u; q++) {`);
  L.push('      let kq = kb + q;');
  if (o.dual) {
    // Two alternating accumulator sets: halves each accumulator's dependency chain.
    L.pop(); // remove 'let kq = kb + q;'
    L.pop(); // remove inner for header
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    var b${c}_${r} = vec4<f16>(0.0h);`);
    L.push(`    for (var q: u32 = 0u; q < ${FL}u; q += 2u) {`);
    L.push('      let kq = kb + q;');
    for (let r = 0; r < R4; r++) L.push(`      let m${r} = WM[wb${r} + kq]; let n${r} = WM[wb${r} + kq + 1u];`);
    for (let c = 0; c < C; c++) L.push(`      let x${c} = X[xb${c} + kq]; let z${c} = X[xb${c} + kq + 1u];`);
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`      a${c}_${r} += m${r} * x${c}; b${c}_${r} += n${r} * z${c};`);
    L.push('    }');
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    s${c}_${r} += vec4<f32>(a${c}_${r} + b${c}_${r});`);
  } else {
    for (let r = 0; r < R4; r++) L.push(`      let m${r} = WM[wb${r} + kq];`);
    for (let c = 0; c < C; c++) L.push(`      let x${c} = ${xF32 ? 'vec4<f16>(X[xb' + c + ' + kq])' : 'X[xb' + c + ' + kq]'};`);
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`      a${c}_${r} += m${r} * x${c};`);
    L.push('    }');
    for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    s${c}_${r} += vec4<f32>(a${c}_${r});`);
  }
  L.push('  }');
  for (let c = 0; c < C; c++) {
    L.push(`  if (t0 + ${c}u < p.n_tokens) {`);
    for (let r = 0; r < R4; r++) L.push(`    if (og0 + ${r}u < p.out_v4) { Y[(t0 + ${c}u) * p.out_v4 + og0 + ${r}u] = s${c}_${r}; }`);
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

/**
 * Variant S: matrix form with workgroup-shared tiles. A workgroup covers TT tokens x TO output groups
 * (threads = (TT/C) x (TO/R4)); X and W K-tiles of KT vec4 steps are staged in workgroup memory.
 */
function wgslMatShared(o: { C: number; R4: number; KT: number; TT: number; TOG: number }): string {
  const { C, R4, KT, TT, TOG } = o;
  const tx = TOG / R4; // threads along outputs
  const ty = TT / C; // threads along tokens
  const nThreads = tx * ty;
  const xSlots = TT * KT;
  const wSlots = TOG * KT;
  const L: string[] = [];
  L.push('enable f16;');
  L.push('struct P { n_tokens: u32, in_v4: u32, out_v4: u32, _p: u32 };');
  L.push('@group(0) @binding(0) var<uniform> p: P;');
  L.push('@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;');
  L.push('@group(0) @binding(2) var<storage, read> WM: array<mat4x4<f16>>;');
  L.push('@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f32>>;');
  L.push(`var<workgroup> xt: array<vec4<f16>, ${xSlots}>;`);
  L.push(`var<workgroup> wt: array<mat4x4<f16>, ${wSlots}>;`);
  L.push(`@compute @workgroup_size(${tx}, ${ty})`);
  L.push('fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {');
  L.push(`  let tid = lid.y * ${tx}u + lid.x;`);
  L.push(`  let og_base = wg.x * ${TOG}u; let t_base = wg.y * ${TT}u;`);
  L.push(`  let og0 = og_base + lid.x * ${R4}u; let t0 = t_base + lid.y * ${C}u;`);
  L.push('  let in_v4 = p.in_v4;');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`  var s${c}_${r} = vec4<f32>(0.0);`);
  L.push(`  for (var kb: u32 = 0u; kb < in_v4; kb += ${KT}u) {`);
  L.push(`    for (var i: u32 = tid; i < ${xSlots}u; i += ${nThreads}u) {`);
  L.push(`      let tl = i / ${KT}u; let kq = i % ${KT}u;`);
  L.push('      xt[i] = X[min(t_base + tl, p.n_tokens - 1u) * in_v4 + kb + kq];');
  L.push('    }');
  L.push(`    for (var i: u32 = tid; i < ${wSlots}u; i += ${nThreads}u) {`);
  L.push(`      let ol = i / ${KT}u; let kq = i % ${KT}u;`);
  L.push('      wt[i] = WM[min(og_base + ol, p.out_v4 - 1u) * in_v4 + kb + kq];');
  L.push('    }');
  L.push('    workgroupBarrier();');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    var a${c}_${r} = vec4<f16>(0.0h);`);
  L.push(`    for (var q: u32 = 0u; q < ${KT}u; q++) {`);
  for (let r = 0; r < R4; r++) L.push(`      let m${r} = wt[(lid.x * ${R4}u + ${r}u) * ${KT}u + q];`);
  for (let c = 0; c < C; c++) L.push(`      let x${c} = xt[(lid.y * ${C}u + ${c}u) * ${KT}u + q];`);
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`      a${c}_${r} += m${r} * x${c};`);
  L.push('    }');
  for (let c = 0; c < C; c++) for (let r = 0; r < R4; r++) L.push(`    s${c}_${r} += vec4<f32>(a${c}_${r});`);
  L.push('    workgroupBarrier();');
  L.push('  }');
  for (let c = 0; c < C; c++) {
    L.push(`  if (t0 + ${c}u < p.n_tokens) {`);
    for (let r = 0; r < R4; r++) L.push(`    if (og0 + ${r}u < p.out_v4) { Y[(t0 + ${c}u) * p.out_v4 + og0 + ${r}u] = s${c}_${r}; }`);
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

export async function runGemmLab(device: GPUDevice, timer: GpuTimer, opts: GemmLabOpts): Promise<Record<string, unknown>> {
  const { variant, N, K, O } = opts;
  const C = opts.C ?? 4;
  const R4 = opts.R4 ?? 1;
  const FL = opts.FL ?? 8;
  const wgX = opts.wgX ?? 8;
  const wgY = opts.wgY ?? 8;
  const tokMajor = Boolean(opts.tokMajor);
  const reps = opts.reps ?? 9;
  const rnd = mulberry32(opts.seed ?? 1234);

  // Realistic magnitudes: RMS-normalised activations, int8-quantised weights with per-row scales.
  const x = new Float32Array(N * K);
  for (let i = 0; i < x.length; i++) x[i] = gauss(rnd);
  const wq = new Int8Array(O * K);
  const scale = new Float32Array(O);
  const wDeq = new Float32Array(O * K);
  for (let o = 0; o < O; o++) {
    scale[o] = 0.15 + 0.2 * rnd();
    for (let k = 0; k < K; k++) {
      const q = Math.max(-127, Math.min(127, Math.round(gauss(rnd) * 40)));
      wq[o * K + k] = q;
      wDeq[o * K + k] = (q / 127) * scale[o];
    }
  }
  const bias = new Float32Array(O);

  const xF16 = new Uint16Array(N * K);
  for (let i = 0; i < x.length; i++) xF16[i] = toF16Bits(x[i]);

  let code = '';
  let buffers: GPUBuffer[] = [];
  let dispatch: [number, number] = [1, 1];
  const mk = (data: ArrayBufferView, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
    const b = device.createBuffer({ size: Math.max(16, Math.ceil(data.byteLength / 4) * 4), usage });
    device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
    return b;
  };
  const yBuf = device.createBuffer({ size: N * O * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  let uboData: Uint32Array<ArrayBuffer>;
  let postScale = false;

  if (variant === 'baseline_q8') {
    code = buildLinearQ8WGSL(true);
    const xBuf = mk(x);
    const wBuf = mk(new Uint32Array(wq.buffer.slice(0)));
    const aux = new Float32Array(O * 2);
    aux.set(scale, 0);
    aux.set(bias, O);
    const auxBuf = mk(aux);
    const resBuf = device.createBuffer({ size: N * O * 4, usage: GPUBufferUsage.STORAGE });
    buffers = [xBuf, wBuf, auxBuf, resBuf, yBuf];
    uboData = new Uint32Array([N, K, O, 0, 0, O, 0, 0]);
    dispatch = [Math.ceil(O / 32), Math.ceil(N / 32)];
  } else if (variant === 'axpy_direct') {
    code = wgslAxpyDirect({ C, R4, FL, wgX, wgY, tokMajor });
    const wt = new Uint16Array(O * K);
    // K-major per output group: WT[(og*K + k)*4 + j] = W[og*4 + j, k]
    for (let og = 0; og < O / 4; og++) for (let k = 0; k < K; k++) for (let j = 0; j < 4; j++) wt[(og * K + k) * 4 + j] = toF16Bits(wDeq[(og * 4 + j) * K + k]);
    buffers = [mk(xF16), mk(wt), yBuf];
    uboData = new Uint32Array([N, K / 4, O / 4, 0]);
    const nOG = Math.ceil(O / 4 / R4);
    const nTG = Math.ceil(N / C);
    dispatch = tokMajor ? [Math.ceil(nTG / wgX), Math.ceil(nOG / wgY)] : [Math.ceil(nOG / wgX), Math.ceil(nTG / wgY)];
  } else if (variant === 'dot_direct') {
    code = wgslDotDirect({ C, R4, FL, wgX, wgY, tokMajor });
    const w16 = new Uint16Array(O * K);
    for (let i = 0; i < w16.length; i++) w16[i] = toF16Bits(wDeq[i]);
    buffers = [mk(xF16), mk(w16), yBuf];
    uboData = new Uint32Array([N, K / 4, O / 4, 0]);
    const nOG = Math.ceil(O / 4 / R4);
    const nTG = Math.ceil(N / C);
    dispatch = tokMajor ? [Math.ceil(nTG / wgX), Math.ceil(nOG / wgY)] : [Math.ceil(nOG / wgX), Math.ceil(nTG / wgY)];
  } else if (variant === 'mat_direct' || variant === 'mat_shared') {
    // mat4x4<f16> column j = input k4*4+j, rows = 4 outputs of the group.
    const wm = new Uint16Array((O / 4) * (K / 4) * 16);
    for (let og = 0; og < O / 4; og++) {
      for (let kq = 0; kq < K / 4; kq++) {
        const base = (og * (K / 4) + kq) * 16;
        for (let j = 0; j < 4; j++) for (let r = 0; r < 4; r++) wm[base + j * 4 + r] = toF16Bits(wDeq[(og * 4 + r) * K + kq * 4 + j]);
      }
    }
    const xB = opts.xF32 ? mk(x) : mk(xF16);
    buffers = [xB, mk(wm), yBuf];
    uboData = new Uint32Array([N, K / 4, O / 4, 0]);
    if (variant === 'mat_direct') {
      code = wgslMatDirect({ C, R4, FL, wgX, wgY, tokMajor, xF32: opts.xF32, dual: opts.dual });
      const nOG = Math.ceil(O / 4 / R4);
      const nTG = Math.ceil(N / C);
      dispatch = tokMajor ? [Math.ceil(nTG / wgX), Math.ceil(nOG / wgY)] : [Math.ceil(nOG / wgX), Math.ceil(nTG / wgY)];
    } else {
      const KT = opts.KT ?? 8;
      const TT = opts.TT ?? 32;
      const TOG = opts.TOG ?? 8;
      code = wgslMatShared({ C, R4, KT, TT, TOG });
      dispatch = [Math.ceil(O / 4 / TOG), Math.ceil(N / TT)];
    }
  } else {
    throw new Error(`Unknown GEMM variant ${variant}`);
  }
  void postScale;

  const ubo = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ubo, 0, uboData);
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const bg = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: ubo, size: variant === 'baseline_q8' ? 32 : 16 } }, ...buffers.map((buffer, i) => ({ binding: i + 1, resource: { buffer } }))],
  });
  const err = await device.popErrorScope();
  if (err) throw new Error(`GEMM lab validation error (${variant}): ${err.message}`);

  // Sustained-load timing: an untimed warm pass (same kernel) precedes the timed pass in the same
  // submission so the GPU is already in its high-performance state, and the timed pass repeats the
  // dispatch `inner` times so one measurement spans several milliseconds.
  const inner = opts.inner ?? 16;
  const warm = opts.warm ?? 24;
  const ms: number[] = [];
  for (let r = 0; r < reps + 2; r++) {
    const enc = device.createCommandEncoder();
    const wp = enc.beginComputePass();
    wp.setPipeline(pipeline);
    wp.setBindGroup(0, bg);
    for (let i = 0; i < warm; i++) wp.dispatchWorkgroups(dispatch[0], dispatch[1], 1);
    wp.end();
    timer.reset();
    const pass = timer.beginPass(enc, 'gemm');
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    for (let i = 0; i < inner; i++) pass.dispatchWorkgroups(dispatch[0], dispatch[1], 1);
    pass.end();
    timer.resolve(enc);
    device.queue.submit([enc.finish()]);
    const t = await timer.read();
    if (r >= 2) ms.push(t.totalMs / inner);
  }

  // Correctness vs f64 reference on a token sample.
  const rb = device.createBuffer({ size: N * O * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(yBuf, 0, rb, 0, N * O * 4);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const y = new Float32Array(rb.getMappedRange().slice(0));
  rb.unmap();
  let maxAbs = 0;
  let sq = 0;
  let cnt = 0;
  const sampleTok = [0, 1, 2, 3, Math.floor(N / 2), N - 2, N - 1];
  for (const t of sampleTok) {
    for (let o = 0; o < O; o++) {
      let acc = 0;
      for (let k = 0; k < K; k++) acc += f16BitsToNumber(xF16[t * K + k]) * wDeq[o * K + k];
      const d = Math.abs(acc - y[t * O + o]);
      if (d > maxAbs) maxAbs = d;
      sq += d * d;
      cnt++;
    }
  }
  for (const b of buffers) b.destroy();
  rb.destroy();
  ubo.destroy();

  ms.sort((a, b) => a - b);
  const msMin = ms[0];
  const msMed = ms[Math.floor(ms.length / 2)];
  const flops = 2 * N * K * O;
  return {
    variant,
    N, K, O, C, R4, FL, wgX, wgY, tokMajor,
    msMin,
    msMedian: msMed,
    gflopsPeak: flops / (msMin * 1e-3) / 1e9,
    gflopsMedian: flops / (msMed * 1e-3) / 1e9,
    maxAbsErr: maxAbs,
    rmsErr: Math.sqrt(sq / Math.max(cnt, 1)),
  };
}
