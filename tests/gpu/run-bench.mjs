/**
 * GPU timestamp benchmark of the RADIANT forward pass (headless Chromium, real GPU).
 *
 * Every number is true GPU execution time from WebGPU `timestamp-query` (begin/end of the compute
 * pass on the GPU clock), never a wall clock. Sections:
 *   single_pass   previous (v3) vs current (v4) kernels for every demo scene x LOD mode and every
 *                 parity probe, with exact MAC counts, achieved throughput and the roofline floor;
 *   per_stage     per-kernel breakdown of the v4 pass (one timed pass per dispatch);
 *   frame_budget  frame-budgeted mode at 1 ms: per-slice GPU time distribution;
 *   in_app        the real viewer (Three.js WebGPURenderer rendering concurrently).
 *
 *   node tests/gpu/run-bench.mjs [--out artifacts/verification/gpu_benchmark.json] [--iters 60]
 */
import { execSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { REPO_ROOT, launchHarness } from './harness.mjs';
import { round, writeLog } from '../lib/report.ts';

const args = process.argv.slice(2);
const argVal = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const outRel = argVal('--out', 'artifacts/verification/gpu_benchmark.json');
const iters = Number(argVal('--iters', '60'));
const TARGET_MS = 1.0;
const VENDOR_PEAK_MAC_PER_S = 1.3e12; // Apple M1 8-core GPU: 2.6 TFLOPS, 1 MAC = 2 FLOP

const probesPath = resolve(REPO_ROOT, 'artifacts/verification/roofline_probes.json');
const probes = existsSync(probesPath) ? JSON.parse(readFileSync(probesPath, 'utf8')) : null;
const measuredPeakMacPerS = probes ? probes.summary.peak_g_mac_per_s * 1e9 : null;

const st = (s) => ({ min: round(s.min, 4), p25: round(s.p25, 4), median: round(s.median, 4), p75: round(s.p75, 4), p95: round(s.p95, 4), max: round(s.max, 4), n: s.n });

let adapter;
const singlePass = [];
const perStage = [];
const frameBudget = [];
{
  const h = await launchHarness({ port: Number(argVal('--port', '4197')) });
  try {
    await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__), null, { timeout: 30000 });
    adapter = await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
    const scenes = await h.page.evaluate(() => window.__RADIANT_BENCH__.buildScenes());
    const B = (fn, ...a) => h.page.evaluate(([f, x]) => window.__RADIANT_BENCH__[f](...x), [fn, a]);
    console.log(`[bench] adapter ${adapter.vendor} ${adapter.architecture} (${adapter.description}); kernels ${adapter.activeKernels}`);

    for (const s of scenes) {
      await B('setKernelMode', 'v3');
      const v3 = await B('timeScene', s.id, { iters, warmup: 10 });
      await B('setKernelMode', 'v4');
      await B('setStemCache', true);
      const v4 = await B('timeScene', s.id, { iters, warmup: 10 });
      await B('setStemCache', false);
      const v4cold = await B('timeScene', s.id, { iters: Math.max(20, Math.floor(iters / 2)), warmup: 6 });
      await B('setStemCache', true);
      const N = s.nTokens;
      const macsTotal = N * 6889728 + 4608 * N * N;
      const floorVendor = (macsTotal / VENDOR_PEAK_MAC_PER_S) * 1000;
      const floorMeasured = measuredPeakMacPerS ? (macsTotal / measuredPeakMacPerS) * 1000 : null;
      const row = {
        scene: s.room,
        lod: s.lodMode,
        n_tokens: N,
        total_macs: macsTotal,
        v3_gpu_ms: st(v3.gpuMs),
        v4_gpu_ms: st(v4.gpuMs),
        v4_cold_gpu_ms: st(v4cold.gpuMs),
        v4_dispatches: v4.forwardInfo?.dispatches ?? null,
        speedup_min_over_min: round(v3.gpuMs.min / v4.gpuMs.min, 3),
        speedup_median_over_median: round(v3.gpuMs.median / v4.gpuMs.median, 3),
        v4_achieved_g_mac_per_s: round(macsTotal / (v4cold.gpuMs.min * 1e-3) / 1e9, 1),
        floor_ms_at_vendor_peak: round(floorVendor, 4),
        floor_ms_at_measured_peak: floorMeasured === null ? null : round(floorMeasured, 4),
        v4_over_floor_at_measured_peak: floorMeasured === null ? null : round(v4cold.gpuMs.min / floorMeasured, 2),
        meets_1ms_single_pass: v4.gpuMs.median <= TARGET_MS,
      };
      singlePass.push(row);
      console.log(
        `[bench] ${s.id.padEnd(28)} N=${String(N).padStart(3)}  v3 ${v3.gpuMs.min.toFixed(2)}/${v3.gpuMs.median.toFixed(2)}  v4 ${v4.gpuMs.min.toFixed(2)}/${v4.gpuMs.median.toFixed(2)} ms (min/median)  x${row.speedup_min_over_min.toFixed(2)}  floor ${floorMeasured?.toFixed(2) ?? floorVendor.toFixed(2)} ms`,
      );
    }

    for (const s of scenes.filter((x) => x.lodMode === 'auto')) {
      const r = await B('timeScene', s.id, { iters: 24, warmup: 6, perStage: true });
      const stages = Object.fromEntries(Object.entries(r.stages).map(([k, v]) => [k, { min_ms: round(v.min, 4), median_ms: round(v.median, 4) }]));
      perStage.push({ scene: s.room, lod: s.lodMode, n_tokens: s.nTokens, timed_passes: r.nPasses, stages });
    }

    for (const s of scenes.filter((x) => x.lodMode === 'auto' || x.lodMode === 'eco')) {
      for (const yieldMode of ['raf', 'immediate']) {
        const r = await B('timeSliced', s.id, { budgetMs: TARGET_MS, iters: 16, warmup: 8, yieldMode });
        frameBudget.push({
          scene: s.room,
          lod: s.lodMode,
          n_tokens: s.nTokens,
          budget_ms: TARGET_MS,
          gpu_between_slices: yieldMode === 'raf' ? 'idle (one display frame between slices, nothing else on the GPU)' : 'busy (slices submitted back to back)',
          slices_per_update: st(r.slicesPerPass),
          slice_gpu_ms: st(r.sliceGpuMs),
          worst_slice_per_update_ms: st(r.maxSlicePerPassMs),
          total_gpu_ms_per_update: st(r.totalGpuMsPerPass),
          slices_measured: r.slicesMeasured,
          fraction_of_slices_within_budget: round(r.fractionWithinBudget, 4),
        });
        console.log(
          `[bench] budget 1 ms ${s.id.padEnd(24)} [${yieldMode.padEnd(9)}] ${r.slicesPerPass.median} slices  slice GPU median ${r.sliceGpuMs.median.toFixed(3)} p95 ${r.sliceGpuMs.p95.toFixed(3)} max ${r.sliceGpuMs.max.toFixed(3)} ms  within budget ${(100 * r.fractionWithinBudget).toFixed(1)}%`,
        );
      }
    }
    if (h.consoleErrors.length || h.pageErrors.length) throw new Error(`bench page reported errors: ${[...h.consoleErrors, ...h.pageErrors].slice(0, 3).join(' | ')}`);
  } finally {
    await h.close();
  }
}

// The real viewer: WebGPURenderer rendering every frame while GI updates run.
const inApp = [];
{
  const h = await launchHarness({ port: Number(argVal('--port', '4197')), pagePath: '/' });
  try {
    await h.page.waitForFunction(() => Boolean(window.__RADIANT_APP__), null, { timeout: 30000 });
    await h.page.evaluate(() => window.__RADIANT_APP__.ready);
    await h.page.waitForTimeout(400);
    for (const [room, name] of [[0, 'cornell'], [1, 'vaulted_gallery'], [2, 'l_corridor'], [3, 'studio_showcase']]) {
      await h.page.evaluate((r) => window.__RADIANT_APP__.loadRoom(r), room);
      const r = await h.page.evaluate(async (budget) => {
        const app = window.__RADIANT_APP__;
        const q = (xs, p) => {
          const s = xs.slice().sort((a, b) => a - b);
          return s.length ? s[Math.min(s.length - 1, Math.round(p * (s.length - 1)))] : null;
        };
        const gpu = [];
        for (let i = 0; i < 40; i++) {
          await app.recomputeGI(false);
          if (i >= 8) gpu.push(app.getComputeStats().lastGpuMs);
        }
        app.setFrameBudget(budget);
        const slices = [];
        const counts = [];
        for (let i = 0; i < 20; i++) {
          await app.recomputeGI(false);
          const s = app.getComputeStats();
          if (i >= 8) {
            slices.push(...s.lastSliceGpuMs);
            counts.push(s.lastSliceCount);
          }
        }
        app.setFrameBudget(0);
        const perf = await app.measurePerformance(45, 36);
        const stats = app.getComputeStats();
        return {
          kernels: stats.kernels,
          timestamp: stats.gpuTimestampTiming,
          n: stats.nTokens,
          single: { min: q(gpu, 0), median: q(gpu, 0.5), p95: q(gpu, 0.95) },
          slice: { min: q(slices, 0), median: q(slices, 0.5), p95: q(slices, 0.95), max: q(slices, 1), n: slices.length, within: slices.filter((v) => v <= budget).length / Math.max(slices.length, 1) },
          slicesPerUpdate: q(counts, 0.5),
          perf,
        };
      }, TARGET_MS);
      inApp.push({
        scene: name,
        n_tokens: r.n,
        kernels: r.kernels,
        gpu_timestamp_timing: r.timestamp,
        single_pass_gpu_ms: { min: round(r.single.min, 4), median: round(r.single.median, 4), p95: round(r.single.p95, 4) },
        frame_budget_1ms: {
          slices_per_update_median: r.slicesPerUpdate,
          slice_gpu_ms: { min: round(r.slice.min, 4), median: round(r.slice.median, 4), p95: round(r.slice.p95, 4), max: round(r.slice.max, 4) },
          slices_measured: r.slice.n,
          fraction_of_slices_within_budget: round(r.slice.within, 4),
        },
        steady_fps: r.perf.steady_fps,
        live_drag_fps: r.perf.live_drag_fps,
      });
      console.log(
        `[bench] in-app ${name.padEnd(16)} N=${r.n} single pass GPU ${r.single.min.toFixed(2)}/${r.single.median.toFixed(2)} ms (min/median); budget 1 ms: ${r.slicesPerUpdate} slices, slice median ${r.slice.median.toFixed(3)} p95 ${r.slice.p95.toFixed(3)} ms, within ${(100 * r.slice.within).toFixed(1)}%; fps ${r.perf.steady_fps}/${r.perf.live_drag_fps}`,
      );
    }
    if (h.consoleErrors.length || h.pageErrors.length) throw new Error(`viewer reported errors: ${[...h.consoleErrors, ...h.pageErrors].slice(0, 3).join(' | ')}`);
  } finally {
    await h.close();
  }
}

let gitRev = 'unknown';
try {
  gitRev = execSync('git rev-parse --short HEAD', { cwd: REPO_ROOT }).toString().trim();
} catch {}
const auto = singlePass.filter((r) => r.lod === 'auto');
const report = {
  kind: 'RADIANT_GPU_TIMESTAMP_BENCHMARK',
  generated_at: new Date().toISOString(),
  git_rev_base: gitRev,
  timing_source: 'WebGPU timestamp-query (GPU clock, begin/end of compute pass)',
  adapter: { vendor: adapter.vendor, architecture: adapter.architecture, description: adapter.description, user_agent: adapter.userAgent },
  iterations_per_configuration: iters,
  target_ms: TARGET_MS,
  roofline: {
    vendor_peak_mac_per_s: VENDOR_PEAK_MAC_PER_S,
    measured_peak_mac_per_s: measuredPeakMacPerS,
    note: 'floor_ms = total MACs / peak MAC throughput (see roofline_model.json and roofline_probes.json)',
  },
  summary_default_lod: auto.map((r) => ({
    scene: r.scene,
    n_tokens: r.n_tokens,
    v3_gpu_ms_median: r.v3_gpu_ms.median,
    v4_gpu_ms_median: r.v4_gpu_ms.median,
    speedup_median: r.speedup_median_over_median,
    floor_ms_at_measured_peak: r.floor_ms_at_measured_peak,
    floor_ms_at_vendor_peak: r.floor_ms_at_vendor_peak,
    single_pass_1ms_possible_on_this_gpu: r.floor_ms_at_vendor_peak <= TARGET_MS,
  })),
  single_pass: singlePass,
  per_stage_v4: perStage,
  frame_budget: frameBudget,
  in_app: inApp,
};
writeLog(outRel, report);
console.log(`[bench] wrote ${resolve(REPO_ROOT, outRel)}`);
