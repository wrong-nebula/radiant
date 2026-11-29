/**
 * Hardware roofline probes: measure the GPU's peak sustained arithmetic throughput (GFLOP/s) and
 * memory bandwidth (GB/s) through the exact same stack the engine uses (WGSL -> Tint -> Metal),
 * timed with `timestamp-query`. These two numbers bound ANY implementation of the forward pass.
 */
import { GpuTimer } from '../../src/radiant/gpuTimer.ts';

export interface ProbeResult {
  name: string;
  work: number; // MACs, bytes or dispatches per run
  unit: 'mac' | 'byte' | 'dispatch';
  msMin: number;
  msMedian: number;
  ratePeak: number; // G MAC/s, GB/s, or us/dispatch at msMin
  rateMedian: number;
  detail?: Record<string, unknown>;
}

async function timePass(
  device: GPUDevice,
  timer: GpuTimer,
  encode: (pass: GPUComputePassEncoder) => void,
  reps: number,
  warmup = 2,
  warmEncode?: (pass: GPUComputePassEncoder) => void,
): Promise<number[]> {
  const out: number[] = [];
  for (let r = 0; r < reps + warmup; r++) {
    const enc = device.createCommandEncoder();
    if (warmEncode) {
      // Untimed warm pass in the same submission: brings the GPU to its sustained performance state.
      const wp = enc.beginComputePass();
      warmEncode(wp);
      wp.end();
    }
    timer.reset();
    const pass = timer.beginPass(enc, 'probe');
    encode(pass);
    pass.end();
    timer.resolve(enc);
    device.queue.submit([enc.finish()]);
    const t = await timer.read();
    if (r >= warmup) out.push(t.totalMs);
  }
  return out;
}

function med(xs: number[]): number {
  const s = xs.slice().sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/**
 * Register-only multiply-accumulate kernels: no memory traffic inside the loop, so these measure the
 * pure ALU roof. Operands come from a uniform with distinct per-lane values so nothing can be
 * strength-reduced or hoisted, and work is counted in MACs (one multiply + one accumulate each).
 *   fma     a_c = fma(a_c, m_c, k_c)            4 MAC / op
 *   muladd  a_c = a_c * m_c + k_c               4 MAC / op
 *   matvec  a_c = M_c * a_c                     16 MAC / op (the GEMM inner operation)
 *   dot     a_c = a_c.yzwx*g + dot(a_c, m_c)    4 MAC (dot) + 4 MAC (scale-add) / op
 */
export type AluForm = 'fma' | 'muladd' | 'matvec' | 'dot' | 'accmat' | 'accmat2' | 'accfma';

function aluShader(kind: 'f32' | 'f16', form: AluForm, chains: number, wgSize: number): string {
  const T = kind === 'f16' ? 'f16' : 'f32';
  const V = `vec4<${T}>`;
  const M = `mat4x4<${T}>`;
  const decl: string[] = [];
  const body: string[] = [];
  const sum: string[] = [];
  for (let c = 0; c < chains; c++) {
    decl.push(`  var a${c} = ${V}(P.seed) + ${V}(${T}(f32(gid.x & 255u) * 0.001 + ${(0.1 + 0.07 * c).toFixed(2)}));`);
    decl.push(`  let m${c} = ${V}(P.m) * ${T}(${(1.0 - 0.0001 * c).toFixed(4)});`);
    decl.push(`  let k${c} = ${V}(P.k) * ${T}(${(1.0 + 0.01 * c).toFixed(2)});`);
    if (form === 'matvec') {
      decl.push(`  let M${c} = ${M}(${V}(P.r0) * ${T}(${(1.0 - 0.001 * c).toFixed(3)}), ${V}(P.r1), ${V}(P.r2), ${V}(P.r3));`);
      body.push(`    a${c} = M${c} * a${c};`);
    } else if (form === 'accmat') {
      // GEMM inner operation with register operands: accumulator is the addend, x rotates each step.
      decl.push(`  let M${c} = ${M}(${V}(P.r0) * ${T}(${(1.0 - 0.001 * c).toFixed(3)}), ${V}(P.r1), ${V}(P.r2), ${V}(P.r3));`);
      decl.push(`  var x${c} = ${V}(P.m) * ${T}(${(0.01 + 0.001 * c).toFixed(3)});`);
      body.push(`    a${c} += M${c} * x${c}; x${c} = x${c}.yzwx;`);
    } else if (form === 'accmat2') {
      // Same, but two alternating accumulator sets (halves the accumulator dependency chain).
      decl.push(`  let M${c} = ${M}(${V}(P.r0) * ${T}(${(1.0 - 0.001 * c).toFixed(3)}), ${V}(P.r1), ${V}(P.r2), ${V}(P.r3));`);
      decl.push(`  var x${c} = ${V}(P.m) * ${T}(${(0.01 + 0.001 * c).toFixed(3)});`);
      decl.push(`  var b${c} = ${V}(P.k);`);
      body.push(`    a${c} += M${c} * x${c}; b${c} += M${c} * x${c}.zwxy; x${c} = x${c}.yzwx;`);
      sum.push(`b${c}`);
    } else if (form === 'accfma') {
      // Accumulator-as-addend FMA with a rotating multiplicand: acc = fma(x, w, acc).
      decl.push(`  var x${c} = ${V}(P.m) * ${T}(${(0.01 + 0.001 * c).toFixed(3)});`);
      body.push(`    a${c} = fma(x${c}, k${c}, a${c}); x${c} = x${c}.yzwx;`);
    } else if (form === 'fma') body.push(`    a${c} = fma(a${c}, m${c}, k${c});`);
    else if (form === 'muladd') body.push(`    a${c} = a${c} * m${c} + k${c};`);
    else body.push(`    a${c} = a${c}.yzwx * k${c} + ${V}(dot(a${c}, m${c}));`);
    sum.push(`a${c}`);
  }
  return /* wgsl */ `${kind === 'f16' ? 'enable f16;\n' : ''}
struct Params {
  iters: u32, _p0: u32, _p1: u32, _p2: u32,
  seed: vec4<f32>, m: vec4<f32>, k: vec4<f32>,
  r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, r3: vec4<f32>,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> sink: array<f32>;

@compute @workgroup_size(${wgSize})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
${decl.join('\n')}
  for (var i: u32 = 0u; i < P.iters; i++) {
${body.join('\n')}
  }
  let s = ${sum.join(' + ')};
  sink[gid.x] = f32(s.x + s.y + s.z + s.w);
}
`;
}

const MAC_PER_OP: Record<AluForm, number> = { fma: 4, muladd: 4, matvec: 16, dot: 8, accmat: 16, accmat2: 32, accfma: 4 };

export async function probeAluPeak(
  device: GPUDevice,
  timer: GpuTimer,
  opts: { kind: 'f32' | 'f16'; form: AluForm; chains: number; wgSize: number; threads: number; iters: number; reps?: number; warmIters?: number },
): Promise<ProbeResult> {
  const { kind, form, chains, wgSize, threads, iters } = opts;
  const module = device.createShaderModule({ code: aluShader(kind, form, chains, wgSize) });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const mkParams = (n: number): GPUBuffer => {
    const ubo = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const params = new ArrayBuffer(128);
    new Uint32Array(params, 0, 1)[0] = n;
    const f = new Float32Array(params, 16, 28);
    f.set([0.11, 0.23, 0.37, 0.41], 0); // seed
    if (form === 'dot') {
      f.set([0.21, -0.17, 0.13, 0.19], 4); // m (dot weights)
      f.set([0.52, 0.49, 0.47, 0.51], 8); // k (scale)
    } else {
      f.set([0.9990234375, 0.998046875, 0.9970703125, 0.99609375], 4); // m
      f.set([0.000244140625, 0.0003662109375, 0.00048828125, 0.0006103515625], 8); // k
    }
    // Contractive 4x4 matrix columns (spectral radius < 1) so iterated matvec stays finite & non-trivial.
    f.set([0.5, 0.11, -0.07, 0.05], 12);
    f.set([-0.09, 0.48, 0.12, -0.06], 16);
    f.set([0.08, -0.1, 0.51, 0.09], 20);
    f.set([-0.05, 0.07, -0.11, 0.49], 24);
    device.queue.writeBuffer(ubo, 0, params);
    return ubo;
  };
  const ubo = mkParams(iters);
  const uboWarm = mkParams(opts.warmIters ?? Math.max(1, Math.floor(iters / 2)));
  const sink = device.createBuffer({ size: threads * 4, usage: GPUBufferUsage.STORAGE });
  const mkBG = (u: GPUBuffer) =>
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: u } },
        { binding: 1, resource: { buffer: sink } },
      ],
    });
  const bg = mkBG(ubo);
  const bgWarm = mkBG(uboWarm);
  const ms = await timePass(
    device,
    timer,
    (pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(threads / wgSize));
    },
    opts.reps ?? 7,
    2,
    (pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bgWarm);
      pass.dispatchWorkgroups(Math.ceil(threads / wgSize));
    },
  );
  const macs = threads * iters * chains * MAC_PER_OP[form];
  ubo.destroy();
  uboWarm.destroy();
  sink.destroy();
  const msMin = Math.min(...ms);
  const msMedian = med(ms);
  return {
    name: `alu_${kind}_${form}_c${chains}_wg${wgSize}_t${threads}_i${iters}`,
    work: macs,
    unit: 'mac',
    msMin,
    msMedian,
    ratePeak: macs / (msMin * 1e-3) / 1e9,
    rateMedian: macs / (msMedian * 1e-3) / 1e9,
    detail: { kind, form, chains, wgSize, threads, iters, macPerOp: MAC_PER_OP[form] },
  };
}

function bandwidthShader(mode: 'read' | 'copy' | 'write', wgSize: number, chunk: number): string {
  const access = mode === 'read' ? 'read' : 'read';
  return /* wgsl */ `
struct Params { n_vec4: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, ${access}> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(${wgSize})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let base = gid.x * ${chunk}u;
  if (base >= P.n_vec4) { return; }
  ${
    mode === 'read'
      ? `var acc = vec4<f32>(0.0);
  for (var i: u32 = 0u; i < ${chunk}u; i++) { acc += src[base + i]; }
  dst[gid.x] = acc;`
      : mode === 'copy'
        ? `for (var i: u32 = 0u; i < ${chunk}u; i++) { dst[base + i] = src[base + i]; }`
        : `let v = vec4<f32>(f32(gid.x));
  for (var i: u32 = 0u; i < ${chunk}u; i++) { dst[base + i] = v; }`
  }
}
`;
}

export async function probeBandwidth(
  device: GPUDevice,
  timer: GpuTimer,
  opts: { mode: 'read' | 'copy' | 'write'; megabytes: number; wgSize: number; chunk: number; reps?: number },
): Promise<ProbeResult> {
  const { mode, megabytes, wgSize, chunk } = opts;
  const nVec4 = Math.floor((megabytes * 1024 * 1024) / 16);
  const bytes = nVec4 * 16;
  const module = device.createShaderModule({ code: bandwidthShader(mode, wgSize, chunk) });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const ubo = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(ubo, 0, new Uint32Array([nVec4, 0, 0, 0]));
  const src = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const dstBytes = mode === 'read' ? Math.max(16, Math.ceil(nVec4 / chunk) * 16) : bytes;
  const dst = device.createBuffer({ size: dstBytes, usage: GPUBufferUsage.STORAGE });
  // Touch every source page with non-trivial data so nothing is served from a zero page.
  const fill = new Float32Array(4 * 1024 * 1024);
  for (let i = 0; i < fill.length; i++) fill[i] = (i % 251) * 0.001;
  for (let off = 0; off < bytes; off += fill.byteLength) {
    const len = Math.min(fill.byteLength, bytes - off);
    device.queue.writeBuffer(src, off, fill.buffer, 0, len);
  }
  const entries: GPUBindGroupEntry[] = [
    { binding: 0, resource: { buffer: ubo } },
    { binding: 2, resource: { buffer: dst } },
  ];
  if (mode !== 'write') entries.push({ binding: 1, resource: { buffer: src } });
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const ms = await timePass(
    device,
    timer,
    (pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(nVec4 / chunk / wgSize));
    },
    opts.reps ?? 7,
  );
  src.destroy();
  dst.destroy();
  ubo.destroy();
  const moved = mode === 'copy' ? bytes * 2 : bytes;
  const msMin = Math.min(...ms);
  const msMedian = med(ms);
  return {
    name: `bw_${mode}_${megabytes}MB_wg${wgSize}_chunk${chunk}`,
    work: moved,
    unit: 'byte',
    msMin,
    msMedian,
    ratePeak: moved / (msMin * 1e-3) / 1e9,
    rateMedian: moved / (msMedian * 1e-3) / 1e9,
    detail: { mode, megabytes, wgSize, chunk },
  };
}

/** Fixed cost of an (almost) empty dispatch and of an empty compute pass. */
export async function probeDispatchOverhead(device: GPUDevice, timer: GpuTimer, nDispatches: number): Promise<ProbeResult> {
  const module = device.createShaderModule({
    code: /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> sink: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) { sink[gid.x] = 1.0; }
`,
  });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const sink = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
  const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: sink } }] });
  const ms = await timePass(
    device,
    timer,
    (pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      for (let i = 0; i < nDispatches; i++) pass.dispatchWorkgroups(1);
    },
    15,
  );
  sink.destroy();
  const msMin = Math.min(...ms);
  const msMedian = med(ms);
  return {
    name: `dispatch_overhead_x${nDispatches}`,
    work: nDispatches,
    unit: 'dispatch',
    msMin,
    msMedian,
    ratePeak: (msMin / nDispatches) * 1000, // microseconds per dispatch (min)
    rateMedian: (msMedian / nDispatches) * 1000,
    detail: { nDispatches, note: 'ratePeak/rateMedian are microseconds per trivial dispatch' },
  };
}
