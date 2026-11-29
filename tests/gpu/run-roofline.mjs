/**
 * Hardware roofline probes (measured half of the roofline argument; see ROOFLINE.md).
 *
 * Measures, through the same WGSL -> Tint -> Metal stack the engine uses and with GPU timestamps:
 *   - peak sustained multiply-accumulate throughput of register-only kernels (no memory traffic),
 *   - memory bandwidth of storage-buffer reads / copies / writes,
 *   - fixed cost of a dispatch,
 *   - throughput of the production GEMM formulation in isolation on the real layer shapes.
 *
 *   node tests/gpu/run-roofline.mjs [--out artifacts/verification/roofline_probes.json] [--quick]
 */
import { resolve } from 'node:path';
import { REPO_ROOT, launchHarness } from './harness.mjs';
import { round, writeLog } from '../lib/report.ts';

const args = process.argv.slice(2);
const argVal = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const outRel = argVal('--out', 'artifacts/verification/roofline_probes.json');
const quick = args.includes('--quick');

const h = await launchHarness({ port: Number(argVal('--port', '4196')) });
let report;
try {
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__), null, { timeout: 30000 });
  const adapter = await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  const run = (fn, opts) => h.page.evaluate(([f, o]) => window.__RADIANT_BENCH__[f](o), [fn, opts]);
  console.log(`[roofline] adapter ${adapter.vendor} ${adapter.architecture} (${adapter.description})`);

  // 1. ALU roof: register-only MAC kernels. Total work is held near 70 G MAC per run so each probe
  //    runs for tens of milliseconds at sustained load (a warm pass precedes every timed pass).
  const alu = [];
  const forms = quick ? ['matvec', 'fma'] : ['matvec', 'accmat', 'accmat2', 'dot', 'fma'];
  const chainsList = quick ? [4, 8] : [2, 4, 8, 12, 16];
  const macPerOp = { fma: 4, muladd: 4, matvec: 16, dot: 8, accmat: 16, accmat2: 32, accfma: 4 };
  for (const kind of ['f16', 'f32']) {
    for (const form of forms) {
      for (const chains of chainsList) {
        const threads = 262144;
        const iters = Math.max(32, Math.round(8e9 / (threads * chains * macPerOp[form])) * 2);
        const r = await run('aluProbe', { kind, form, chains, wgSize: 64, threads, iters, reps: quick ? 3 : 5 });
        alu.push({ kind, form, chains, g_mac_per_s_peak: round(r.ratePeak, 1), g_mac_per_s_median: round(r.rateMedian, 1), ms_min: round(r.msMin, 3) });
        console.log(`[roofline] alu ${kind} ${form.padEnd(8)} chains ${String(chains).padStart(2)}: peak ${r.ratePeak.toFixed(0)} G MAC/s (median ${r.rateMedian.toFixed(0)})`);
      }
    }
  }
  const bestOf = (kind) => alu.filter((a) => a.kind === kind).reduce((b, a) => (a.g_mac_per_s_peak > b.g_mac_per_s_peak ? a : b));
  const bestF16 = bestOf('f16');
  const bestF32 = bestOf('f32');
  const peak = Math.max(bestF16.g_mac_per_s_peak, bestF32.g_mac_per_s_peak);

  // 2. Bandwidth roof.
  const bw = [];
  for (const mode of ['read', 'copy', 'write']) {
    for (const [megabytes, chunk] of quick ? [[8, 64], [64, 256]] : [[0.5, 4], [2, 16], [8, 64], [16, 64], [64, 256], [256, 256]]) {
      const r = await run('bandwidthProbe', { mode, megabytes, wgSize: 64, chunk, reps: 5 });
      bw.push({ mode, megabytes, gb_per_s_peak: round(r.ratePeak, 2), gb_per_s_median: round(r.rateMedian, 2), ms_min: round(r.msMin, 4) });
      console.log(`[roofline] bandwidth ${mode.padEnd(5)} ${String(megabytes).padStart(5)} MB: peak ${r.ratePeak.toFixed(1)} GB/s (median ${r.rateMedian.toFixed(1)})`);
    }
  }
  const readPeak = Math.max(...bw.filter((b) => b.mode === 'read').map((b) => b.gb_per_s_peak));
  const read16 = bw.find((b) => b.mode === 'read' && b.megabytes === (quick ? 8 : 16));

  // 3. Dispatch overhead.
  const dispatch = [];
  for (const n of [1, 16, 128, 1024]) {
    const r = await run('dispatchProbe', n);
    dispatch.push({ dispatches: n, us_per_dispatch_min: round(r.ratePeak, 3), us_per_dispatch_median: round(r.rateMedian, 3) });
  }

  // 4. Production GEMM formulation in isolation (matrix form, half-float, direct loads).
  const gemm = [];
  for (const [K, O, C, wgY] of [[256, 1024, 8, 8], [1024, 256, 4, 8], [256, 640, 2, 8], [256, 256, 2, 8]]) {
    const r = await h.page.evaluate((o) => window.__RADIANT_BENCH__.gemmLab(o), { variant: 'mat_direct', N: 256, K, O, C, R4: 1, wgX: 8, wgY, reps: 7, inner: 24, warm: 24 });
    gemm.push({ shape: `${K}->${O}`, tokens: 256, tokens_per_thread: C, g_mac_per_s_peak: round(r.gflopsPeak / 2, 1), g_mac_per_s_median: round(r.gflopsMedian / 2, 1), us_per_dispatch_min: round(r.msMin * 1000, 2), max_abs_err: r.maxAbsErr });
    console.log(`[roofline] gemm ${String(K).padStart(4)}->${String(O).padEnd(4)}: ${(r.gflopsPeak / 2).toFixed(0)} G MAC/s  (${(100 * r.gflopsPeak / 2 / peak).toFixed(0)}% of the register-only peak)`);
  }

  report = {
    kind: 'RADIANT_ROOFLINE_PROBES',
    generated_at: new Date().toISOString(),
    timing_source: 'WebGPU timestamp-query; each timed pass is preceded by an untimed warm pass in the same submission',
    adapter: { vendor: adapter.vendor, architecture: adapter.architecture, description: adapter.description, user_agent: adapter.userAgent },
    summary: {
      peak_g_mac_per_s: peak,
      peak_f16: bestF16,
      peak_f32: bestF32,
      read_bandwidth_gb_per_s_peak: readPeak,
      read_bandwidth_gb_per_s_at_weight_buffer_size: read16 ? read16.gb_per_s_peak : null,
      dispatch_overhead_us: dispatch[dispatch.length - 1].us_per_dispatch_min,
      best_gemm_g_mac_per_s: Math.max(...gemm.map((g) => g.g_mac_per_s_peak)),
    },
    alu_register_only: alu,
    bandwidth: bw,
    dispatch,
    gemm_isolated: gemm,
    console_errors: h.consoleErrors,
  };
} finally {
  await h.close();
}
writeLog(outRel, report);
console.log(`[roofline] peak ${report.summary.peak_g_mac_per_s} G MAC/s, read bandwidth ${report.summary.read_bandwidth_gb_per_s_peak} GB/s -> ${resolve(REPO_ROOT, outRel)}`);
