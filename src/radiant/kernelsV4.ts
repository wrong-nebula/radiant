/**
 * RADIANT v4 WGSL compute kernels ("matrix-form half-float" generation).
 *
 * Design rules, each derived from GPU-timestamp measurements on Apple M1 Metal 3 (see ROOFLINE.md):
 *
 *   1. GEMMs use the matrix form `acc += M * x`: weights live in memory as `mat4x4<f16>` (4 output
 *      rows x 4 inputs, 32 bytes) and activations as `vec4<f16>`, so one 32-byte load feeds 16
 *      multiply-accumulates per token. No workgroup-shared tiles, no barriers.
 *   2. Half-float partial sums are flushed into f32 accumulators every 32 inputs, matching the
 *      numerics of the previous `Q8.F16` kernels (f16 products, f32 outer sums).
 *   3. Tokens-per-thread (`C`) is a pipeline parameter: a GPU thread is slow in isolation, so small
 *      dispatches want many light threads while large ones want fewer loads per MAC.
 *   4. Attention processes keys in blocks of four using the same matrix form (scores via
 *      `q * KM`, values via `VM * w`), with a branch-free block-wise online softmax.
 */

export interface GemmKernelConfig {
  /** Tokens handled per thread (register block height). */
  C: 1 | 2 | 4 | 8;
  wgX: number;
  wgY: number;
  /** Store the result as half floats (it only ever feeds another half-float GEMM). */
  outF16: boolean;
}

export const GEMM_FLUSH_V4 = 8; // vec4 steps (= 32 inputs) per f16 partial sum

export function gemmKernelKey(cfg: GemmKernelConfig): string {
  return `c${cfg.C}_wg${cfg.wgX}x${cfg.wgY}_${cfg.outF16 ? 'f16' : 'f32'}`;
}

const GELU_V4 = /* wgsl */ `
fn gelu_tanh_v4(x: vec4<f32>) -> vec4<f32> {
  let c = 0.7978845608028654;
  let arg = clamp(c * (x + 0.044715 * x * x * x), vec4<f32>(-15.0), vec4<f32>(15.0));
  return 0.5 * x * (vec4<f32>(1.0) + tanh(arg));
}
`;

/**
 * Y[t, og] = act(sum_k WM[og][k/4] * X[t][k/4] + bias[og]) (+ RES[t, og]).
 * Requires in_dim % 32 == 0 and out_dim % 4 == 0 (weights are zero-padded at pack time).
 */
export function buildGemmV4WGSL(cfg: GemmKernelConfig): string {
  const { C, wgX, wgY, outF16 } = cfg;
  const outT = outF16 ? 'f16' : 'f32';
  const L: string[] = [];
  L.push('enable f16;');
  L.push(/* wgsl */ `
struct Params {
  n_tokens: u32,
  in_v4: u32,
  out_v4: u32,
  w_off: u32,   // offset into WM, in mat4x4 units
  b_off: u32,   // offset into AUX, in vec4 units
  flags: u32,   // bit 0: GELU, bit 1: add residual
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> WM: array<mat4x4<f16>>;
@group(0) @binding(3) var<storage, read> AUX: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> RES: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> Y: array<vec4<${outT}>>;
${GELU_V4}
@compute @workgroup_size(${wgX}, ${wgY})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let og = gid.x;
  let t0 = gid.y * ${C}u;
  if (og >= p.out_v4 || t0 >= p.n_tokens) { return; }
  let in_v4 = p.in_v4;
  let n_last = p.n_tokens - 1u;
  let wb = p.w_off + og * in_v4;`);
  for (let c = 0; c < C; c++) L.push(`  let xb${c} = min(t0 + ${c}u, n_last) * in_v4;`);
  for (let c = 0; c < C; c++) L.push(`  var s${c} = vec4<f32>(0.0);`);
  L.push(`  for (var kb: u32 = 0u; kb < in_v4; kb += ${GEMM_FLUSH_V4}u) {`);
  for (let c = 0; c < C; c++) L.push(`    var a${c} = vec4<f16>(0.0h);`);
  L.push(`    for (var q: u32 = 0u; q < ${GEMM_FLUSH_V4}u; q++) {`);
  L.push('      let kq = kb + q;');
  L.push('      let m = WM[wb + kq];');
  for (let c = 0; c < C; c++) L.push(`      a${c} += m * X[xb${c} + kq];`);
  L.push('    }');
  for (let c = 0; c < C; c++) L.push(`    s${c} += vec4<f32>(a${c});`);
  L.push('  }');
  L.push('  let bias = AUX[p.b_off + og];');
  L.push('  let use_gelu = (p.flags & 1u) != 0u;');
  L.push('  let use_res = (p.flags & 2u) != 0u;');
  for (let c = 0; c < C; c++) {
    L.push(`  if (t0 + ${c}u <= n_last) {`);
    L.push(`    var v = s${c} + bias;`);
    L.push('    if (use_gelu) { v = gelu_tanh_v4(v); }');
    L.push(`    let idx = (t0 + ${c}u) * p.out_v4 + og;`);
    L.push('    if (use_res) { v += RES[idx]; }');
    L.push(outF16 ? '    Y[idx] = vec4<f16>(v);' : '    Y[idx] = v;');
    L.push('  }');
  }
  L.push('}');
  return L.join('\n');
}

/**
 * RMSNorm: f32 residual stream -> half-float normalised activations.
 * One 64-thread workgroup per token (one vec4 per thread, tree reduction in workgroup memory).
 */
export const WGSL_RMS_NORM_V4 = /* wgsl */ `enable f16;
struct Params {
  n_tokens: u32,
  dim_v4: u32,
  g_off: u32,   // gain offset into AUX, in vec4 units
  _p: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> AUX: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> Y: array<vec4<f16>>;

var<workgroup> sq_sum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let tid = lid.x;
  let dim_v4 = p.dim_v4;
  let base = wg.x * dim_v4;

  var s = 0.0;
  for (var d: u32 = tid; d < dim_v4; d += 64u) {
    let v = X[base + d];
    s += dot(v, v);
  }
  sq_sum[tid] = s;
  workgroupBarrier();

  for (var stride: u32 = 32u; stride > 0u; stride >>= 1u) {
    if (tid < stride) {
      sq_sum[tid] += sq_sum[tid + stride];
    }
    workgroupBarrier();
  }

  let inv_rms = inverseSqrt(sq_sum[0] / f32(dim_v4 * 4u) + 1e-5);
  for (var d: u32 = tid; d < dim_v4; d += 64u) {
    Y[base + d] = vec4<f16>(X[base + d] * (inv_rms * AUX[p.g_off + d]));
  }
}
`;

/** Centroid-normalised geometry [N][4 vec4<f32>] + half-float intrinsic stem features [N][8 vec4<f16>]. */
export const WGSL_PREP_V4 = /* wgsl */ `enable f16;
struct Params {
  n_tokens: u32,
  pos_scale: f32,
  area_prior: u32,
  _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> tokens: array<f32>;
@group(0) @binding(2) var<storage, read> centroid: array<f32>;
@group(0) @binding(3) var<storage, read_write> geo: array<vec4<f32>>;   // [N][4]
@group(0) @binding(4) var<storage, read_write> intr: array<vec4<f16>>;  // [N][8]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n_tokens) { return; }

  let tb = i * 21u;
  let inv_s = 1.0 / params.pos_scale;
  let p = vec3<f32>(
    (tokens[tb + 0u] - centroid[0]) * inv_s,
    (tokens[tb + 1u] - centroid[1]) * inv_s,
    (tokens[tb + 2u] - centroid[2]) * inv_s
  );
  let area = max(tokens[tb + 12u], 0.0);
  let log_area_prior = select(0.0, log(max(area, 1e-4)), params.area_prior != 0u);

  let gb = i * 4u;
  geo[gb + 0u] = vec4<f32>(p, dot(p, p));
  geo[gb + 1u] = vec4<f32>(tokens[tb + 3u], tokens[tb + 4u], tokens[tb + 5u], log_area_prior);
  geo[gb + 2u] = vec4<f32>(tokens[tb + 6u], tokens[tb + 7u], tokens[tb + 8u], 0.0);
  geo[gb + 3u] = vec4<f32>(tokens[tb + 9u], tokens[tb + 10u], tokens[tb + 11u], 0.0);

  let alb = clamp(vec3<f32>(tokens[tb + 13u], tokens[tb + 14u], tokens[tb + 15u]), vec3<f32>(0.0), vec3<f32>(1.0));
  let rough = clamp(tokens[tb + 16u], 0.0, 1.0);
  let metal = clamp(tokens[tb + 17u], 0.0, 1.0);
  let em = max(vec3<f32>(tokens[tb + 18u], tokens[tb + 19u], tokens[tb + 20u]), vec3<f32>(0.0));
  let is_em = select(0.0, 1.0, max(em.x, max(em.y, em.z)) > 1e-3);
  let log_em = log(vec3<f32>(1.0) + em);
  let log_ema = log(vec3<f32>(1.0) + em * area);

  let ib = i * 8u;
  intr[ib + 0u] = vec4<f16>(vec4<f32>(log(1.0 + area), alb.x, alb.y, alb.z));
  intr[ib + 1u] = vec4<f16>(vec4<f32>(rough, metal, log_em.x, log_em.y));
  intr[ib + 2u] = vec4<f16>(vec4<f32>(log_em.z, is_em, log_ema.x, log_ema.y));
  intr[ib + 3u] = vec4<f16>(vec4<f32>(log_ema.z, 0.0, 0.0, 0.0));
  intr[ib + 4u] = vec4<f16>(0.0h);
  intr[ib + 5u] = vec4<f16>(0.0h);
  intr[ib + 6u] = vec4<f16>(0.0h);
  intr[ib + 7u] = vec4<f16>(0.0h);
}
`;

/** Rows per head of the fused, vec4-aligned QKV projection (78 real + 2 zero pad). */
export const QKV_ROWS_PER_HEAD_V4 = 80;

/**
 * SE(3) Q / K / V builder. One thread per (key slot, head).
 *   Q   -> array<vec4<f16>>   [(t*H + h)*8 + d]
 *   KM  -> array<mat4x4<f16>> [(h*NB + t/4)*8 + d], column = key (t%4), row = dim within block d
 *   VM  -> array<mat4x4<f16>> [(h*NB + t/4)*8 + d], column = key (t%4), row = dim within block d
 * Each thread writes whole matrix columns only: WGSL treats a vector as a single memory location, so
 * four threads writing different components of one column would race.
 * Key slots past n_tokens (padding of the last 4-key block) get a -30000 score bias and zero values.
 */
export const WGSL_BUILD_QKV_V4 = /* wgsl */ `enable f16;
struct Params {
  n_tokens: u32,
  n_heads: u32,
  n_blocks: u32,
  _p: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4<f32>>;          // [N][4]
@group(0) @binding(2) var<storage, read> qkv: array<vec4<f32>>;          // [N][H*20]
@group(0) @binding(3) var<storage, read_write> Q: array<vec4<f16>>;      // [N*H][8]
@group(0) @binding(4) var<storage, read_write> KM: array<mat4x4<f16>>;   // [H*NB][8]
@group(0) @binding(5) var<storage, read_write> VM: array<mat4x4<f16>>;   // [H*NB][8]

fn softplus_clamped(x: f32) -> f32 {
  var sp = 0.0;
  if (x > 20.0) {
    sp = x;
  } else {
    sp = log(1.0 + exp(x));
  }
  return clamp(sp, 0.0, 20.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let H = params.n_heads;
  let t = gid.x / H;
  let h = gid.x - t * H;
  if (t >= params.n_blocks * 4u) { return; }
  let r = t & 3u;
  let mb = (h * params.n_blocks + (t >> 2u)) * 8u;

  if (t >= params.n_tokens) {
    for (var d: u32 = 0u; d < 8u; d++) {
      KM[mb + d][r] = vec4<f16>(0.0h);
      VM[mb + d][r] = vec4<f16>(0.0h);
    }
    // K dim 27 pairs with Q dim 27 == 1.0, so this drives the padded key's score to -30000.
    KM[mb + 6u][r] = vec4<f16>(0.0h, 0.0h, 0.0h, -30000.0h);
    return;
  }

  let gb = t * 4u;
  let g0 = geo[gb + 0u];
  let p = g0.xyz;
  let pn2 = g0.w;
  let g1 = geo[gb + 1u];
  let T = g1.xyz;
  let log_area_prior = g1.w;
  let B = geo[gb + 2u].xyz;
  let N = geo[gb + 3u].xyz;

  let sb = t * (H * 20u) + h * 20u;
  let a4 = qkv[sb + 4u];
  let b4 = qkv[sb + 9u];
  let c16 = qkv[sb + 16u];
  let c17 = qkv[sb + 17u];
  let c18 = qkv[sb + 18u];
  let c19 = qkv[sb + 19u];
  let ss = 0.22941573387056177; // 1 / sqrt(19)

  let alpha = softplus_clamped(a4.w);
  let u_w = c16.z * T + c16.w * B + c17.x * N;
  let m_w = c17.y * T + c17.z * B + c17.w * N;
  let q0 = 2.0 * alpha * p + u_w;

  let qb = (t * H + h) * 8u;
  Q[qb + 0u] = vec4<f16>(qkv[sb + 0u] * ss);
  Q[qb + 1u] = vec4<f16>(qkv[sb + 1u] * ss);
  Q[qb + 2u] = vec4<f16>(qkv[sb + 2u] * ss);
  Q[qb + 3u] = vec4<f16>(qkv[sb + 3u] * ss);
  Q[qb + 4u] = vec4<f16>(vec4<f32>(a4.x * ss, a4.y * ss, a4.z * ss, q0.x));
  Q[qb + 5u] = vec4<f16>(vec4<f32>(q0.y, q0.z, -alpha * pn2 - dot(u_w, p), -alpha));
  Q[qb + 6u] = vec4<f16>(vec4<f32>(p.x, p.y, p.z, 1.0));
  Q[qb + 7u] = vec4<f16>(vec4<f32>(pn2, m_w.x, m_w.y, m_w.z));

  let beta = softplus_clamped(b4.w);
  let v_w = c18.x * T + c18.y * B + c18.z * N;
  let r_w = c18.w * T + c19.x * B + c19.y * N;
  let k3 = 2.0 * beta * p + v_w;

  KM[mb + 0u][r] = vec4<f16>(qkv[sb + 5u]);
  KM[mb + 1u][r] = vec4<f16>(qkv[sb + 6u]);
  KM[mb + 2u][r] = vec4<f16>(qkv[sb + 7u]);
  KM[mb + 3u][r] = vec4<f16>(qkv[sb + 8u]);
  KM[mb + 4u][r] = vec4<f16>(vec4<f32>(b4.x, b4.y, b4.z, p.x));
  KM[mb + 5u][r] = vec4<f16>(vec4<f32>(p.y, p.z, 1.0, pn2));
  KM[mb + 6u][r] = vec4<f16>(vec4<f32>(k3.x, k3.y, k3.z, -beta * pn2 - dot(v_w, p) + log_area_prior));
  KM[mb + 7u][r] = vec4<f16>(vec4<f32>(-beta, r_w.x, r_w.y, r_w.z));

  VM[mb + 0u][r] = vec4<f16>(qkv[sb + 10u]);
  VM[mb + 1u][r] = vec4<f16>(qkv[sb + 11u]);
  VM[mb + 2u][r] = vec4<f16>(qkv[sb + 12u]);
  VM[mb + 3u][r] = vec4<f16>(qkv[sb + 13u]);
  VM[mb + 4u][r] = vec4<f16>(qkv[sb + 14u]);
  VM[mb + 5u][r] = vec4<f16>(qkv[sb + 15u]);
  VM[mb + 6u][r] = vec4<f16>(vec4<f32>(c16.x, c16.y, p.x, p.y));
  VM[mb + 7u][r] = vec4<f16>(vec4<f32>(p.z, N.x, N.y, N.z));
}
`;

/**
 * Block attention. Each (query, head) is served by `S` threads, each scanning a contiguous range of
 * 4-key blocks (`TB` blocks per tile); their partial online-softmax states are merged through
 * workgroup memory. A GPU thread is slow in isolation, so splitting the key range across otherwise
 * idle threads shortens the serial path without adding any arithmetic.
 *
 * Scores come from `q * KM` (half-float products, f32 pairwise sums); the online softmax rescales
 * once per tile (no branches); values are accumulated as `VM * w` and flushed into f32.
 */
export function buildAttentionV4WGSL(TB: 1 | 2 | 4, wgSize = 32, S: 1 | 2 | 4 = 1): string {
  const QPW = wgSize / S; // queries per workgroup
  if (!Number.isInteger(QPW) || QPW < 1) throw new Error(`attention workgroup size ${wgSize} not divisible by split ${S}`);
  const L: string[] = [];
  L.push(/* wgsl */ `enable f16;
struct Params {
  n_tokens: u32,
  n_heads: u32,
  n_blocks: u32,
  seg_blocks: u32,   // key blocks per split segment (multiple of the tile size)
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4<f32>>;        // [N][4]
@group(0) @binding(2) var<storage, read> Q: array<vec4<f16>>;          // [N*H][8]
@group(0) @binding(3) var<storage, read> KM: array<mat4x4<f16>>;       // [H*NB][8]
@group(0) @binding(4) var<storage, read> VM: array<mat4x4<f16>>;       // [H*NB][8]
@group(0) @binding(5) var<storage, read_write> merged: array<vec4<f16>>; // [N][H*8]
${
  S > 1
    ? `
var<workgroup> part_m: array<f32, ${wgSize}>;
var<workgroup> part_l: array<f32, ${wgSize}>;
var<workgroup> part_a: array<vec4<f32>, ${wgSize * 8}>;
`
    : ''
}
fn max4(v: vec4<f32>) -> f32 {
  return max(max(v.x, v.y), max(v.z, v.w));
}

@compute @workgroup_size(${wgSize}, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let seg = lid.x % ${S}u;
  let i_raw = wg.x * ${QPW}u + lid.x / ${S}u;
  let h = wg.y;
  let H = params.n_heads;
  let valid = i_raw < params.n_tokens;
  let i = min(i_raw, params.n_tokens - 1u);
  let NB = params.n_blocks;
  let nb_last = NB - 1u;

  let qb = (i * H + h) * 8u;
  let q0 = Q[qb + 0u]; let q1 = Q[qb + 1u]; let q2 = Q[qb + 2u]; let q3 = Q[qb + 3u];
  let q4 = Q[qb + 4u]; let q5 = Q[qb + 5u]; let q6 = Q[qb + 6u]; let q7 = Q[qb + 7u];

  var m_run = -1e30;
  var l_sum = 0.0;
  var a0 = vec4<f32>(0.0); var a1 = vec4<f32>(0.0); var a2 = vec4<f32>(0.0); var a3 = vec4<f32>(0.0);
  var a4 = vec4<f32>(0.0); var a5 = vec4<f32>(0.0); var a6 = vec4<f32>(0.0); var a7 = vec4<f32>(0.0);

  let hb = h * NB * 8u;
  let kb_begin = seg * params.seg_blocks;
  let kb_end = min(NB, kb_begin + params.seg_blocks);
  for (var kb: u32 = kb_begin; kb < kb_end; kb += ${TB}u) {`);
  for (let b = 0; b < TB; b++) {
    L.push(`    let e${b} = hb + min(kb + ${b}u, nb_last) * 8u;`);
    L.push(
      `    var s${b} = vec4<f32>(q0 * KM[e${b}] + q1 * KM[e${b} + 1u]) + vec4<f32>(q2 * KM[e${b} + 2u] + q3 * KM[e${b} + 3u])` +
        ` + vec4<f32>(q4 * KM[e${b} + 4u] + q5 * KM[e${b} + 5u]) + vec4<f32>(q6 * KM[e${b} + 6u] + q7 * KM[e${b} + 7u]);`,
    );
    if (b > 0) L.push(`    if (kb + ${b}u >= kb_end) { s${b} = vec4<f32>(-1e30); }`);
  }
  let mx = 'max4(s0)';
  for (let b = 1; b < TB; b++) mx = `max(${mx}, max4(s${b}))`;
  L.push(`    let m_new = max(m_run, ${mx});`);
  L.push('    let resc = exp(m_run - m_new);');
  for (let b = 0; b < TB; b++) L.push(`    let w${b} = exp(s${b} - vec4<f32>(m_new));`);
  let ws = 'w0';
  for (let b = 1; b < TB; b++) ws = `${ws} + w${b}`;
  L.push(`    let wsum = ${ws};`);
  L.push('    l_sum = l_sum * resc + ((wsum.x + wsum.y) + (wsum.z + wsum.w));');
  for (let b = 0; b < TB; b++) L.push(`    let h${b} = vec4<f16>(w${b});`);
  for (let d = 0; d < 8; d++) {
    let acc = `vec4<f32>(VM[e0 + ${d}u] * h0)`;
    for (let b = 1; b < TB; b++) acc = `${acc} + vec4<f32>(VM[e${b} + ${d}u] * h${b})`;
    L.push(`    a${d} = a${d} * resc + ${acc};`);
  }
  L.push('    m_run = m_new;');
  L.push('  }');
  if (S > 1) {
    L.push(/* wgsl */ `
  // Publish this segment's partial state, then let segment 0 merge all ${S} of them.
  part_m[lid.x] = m_run;
  part_l[lid.x] = l_sum;
  let pb = lid.x * 8u;
  part_a[pb + 0u] = a0; part_a[pb + 1u] = a1; part_a[pb + 2u] = a2; part_a[pb + 3u] = a3;
  part_a[pb + 4u] = a4; part_a[pb + 5u] = a5; part_a[pb + 6u] = a6; part_a[pb + 7u] = a7;
  workgroupBarrier();
  if (seg != 0u || !valid) { return; }
`);
    let mm = 'm_run';
    for (let k = 1; k < S; k++) mm = `max(${mm}, part_m[lid.x + ${k}u])`;
    L.push(`  let m_all = ${mm};`);
    L.push('  let f0 = exp(m_run - m_all);');
    L.push('  l_sum *= f0;');
    for (let d = 0; d < 8; d++) L.push(`  a${d} *= f0;`);
    for (let k = 1; k < S; k++) {
      L.push(`  let f${k} = exp(part_m[lid.x + ${k}u] - m_all);`);
      L.push(`  l_sum += part_l[lid.x + ${k}u] * f${k};`);
      L.push(`  let pk${k} = (lid.x + ${k}u) * 8u;`);
      for (let d = 0; d < 8; d++) L.push(`  a${d} += part_a[pk${k} + ${d}u] * f${k};`);
    }
  } else {
    L.push('  if (!valid) { return; }');
  }
  L.push(/* wgsl */ `
  let inv_l = 1.0 / max(l_sum, 1e-12);
  a0 *= inv_l; a1 *= inv_l; a2 *= inv_l; a3 *= inv_l;
  a4 *= inv_l; a5 *= inv_l; a6 *= inv_l; a7 *= inv_l;

  // Exact SE(3)-invariant local-frame projection of (pos_bar - p_i) and nrm_bar.
  let gb = i * 4u;
  let p_i = geo[gb + 0u].xyz;
  let T = geo[gb + 1u].xyz;
  let B = geo[gb + 2u].xyz;
  let N = geo[gb + 3u].xyz;
  let dp = vec3<f32>(a6.z, a6.w, a7.x) - p_i;
  let nb = vec3<f32>(a7.y, a7.z, a7.w);

  merged[qb + 0u] = vec4<f16>(a0);
  merged[qb + 1u] = vec4<f16>(a1);
  merged[qb + 2u] = vec4<f16>(a2);
  merged[qb + 3u] = vec4<f16>(a3);
  merged[qb + 4u] = vec4<f16>(a4);
  merged[qb + 5u] = vec4<f16>(a5);
  merged[qb + 6u] = vec4<f16>(vec4<f32>(a6.x, a6.y, dot(dp, T), dot(dp, B)));
  merged[qb + 7u] = vec4<f16>(vec4<f32>(dot(dp, N), dot(nb, T), dot(nb, B), dot(nb, N)));
}
`);
  return L.join('\n');
}
