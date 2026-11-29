/**
 * WebGPU-side verification (headless Chromium, real GPU): proves the shipped compute kernels compute
 * the same function as the exact FP32 CPU reference the accuracy / stability suite certifies, and
 * re-checks accuracy and bounce stability on the full held-out sets directly on the GPU.
 *
 *   node tests/gpu/run-verify.mjs [--out artifacts/verification/gpu_verification.json]
 *
 * Exit code 1 if any gate fails.
 */
import { execSync } from 'node:child_process';
import { resolve } from 'node:path';
import { REPO_ROOT, launchHarness } from './harness.mjs';
import { combineBounces, inferBouncesCpu } from '../lib/cpuModel.ts';
import { heldoutScene, heldoutSceneCount } from '../lib/heldout.ts';
import { pearson, psnrTonemapped, rmse, tonemapArray } from '../lib/metrics.ts';
import { ORACLE_INPUTS, checkOracle } from '../lib/oracle.ts';
import { cachedPrediction, i0Of, loadPatchReference, sumBounces } from '../lib/references.ts';
import { round, writeLog } from '../lib/report.ts';
import { inputProvenance, modelQ8 } from '../lib/suite.ts';
import { areaEnergy, reflectedFlux, tokenAreas } from '../lib/transport.ts';
import { REFERENCE_SCENES } from '../reference/sceneExport.ts';

const args = process.argv.slice(2);
const argVal = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const outRel = argVal('--out', 'artifacts/verification/gpu_verification.json');

const GATE_PARITY_RMSE = 0.005; // same bound as the O4 PyTorch <-> WGSL gate
const GATE_STRESS_REL = 0.02;
const GATE_HELDOUT_PSNR = 28.0;
const GATE_BOUNCE_RATIO = 0.95;
const GATE_SE3_DRIFT = 0.005;

const oracle = checkOracle(ORACLE_INPUTS);
if (!oracle.ok) {
  console.error(`[verify:gpu] ORACLE.sha256 integrity check failed:\n  ${oracle.errors.join('\n  ')}`);
  process.exit(1);
}

const failures = [];
const gate = (ok, msg) => {
  if (!ok) {
    failures.push(msg);
    console.log(`  GATE FAILED: ${msg}`);
  }
};
const model = modelQ8();
const isFiniteAll = (a) => a.every((v) => Number.isFinite(v));

/** [N, 36] per-bounce blocks from the three combined GPU results. */
function splitBounces(r) {
  const n = r.sh3.length / 12;
  const out = new Float32Array(n * 36);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 12; k++) {
      out[i * 36 + k] = r.sh1[i * 12 + k];
      out[i * 36 + 12 + k] = r.sh2[i * 12 + k] - r.sh1[i * 12 + k];
      out[i * 36 + 24 + k] = r.sh3[i * 12 + k] - r.sh2[i * 12 + k];
    }
  }
  return out;
}

function bounceStats(tokens, sh36) {
  const areas = tokenAreas(tokens);
  const phi = [0, 1, 2].map((k) => areaEnergy(sh36, 36, k * 12, areas));
  const refl = [0, 1].map((k) => reflectedFlux(tokens, sh36, 36, k * 12));
  let ratio = 0;
  let flux = 0;
  for (let k = 0; k < 2; k++) {
    for (let c = 0; c < 3; c++) {
      ratio = Math.max(ratio, phi[k + 1][c] / Math.max(phi[k][c], 1e-30));
      flux = Math.max(flux, phi[k + 1][c] / Math.max(refl[k][c], 1e-30));
    }
  }
  return { ratio, flux };
}

const h = await launchHarness({ port: Number(argVal('--port', '4192')) });
let report;
try {
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__), null, { timeout: 30000 });
  const adapter = await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  const B = (fn, ...a) => h.page.evaluate(([f, x]) => window.__RADIANT_BENCH__[f](...x), [fn, a]);
  const gpu = async (tokens) => B('inferBounceSet', Array.from(tokens));
  console.log(`[verify:gpu] adapter ${adapter.vendor} ${adapter.architecture} (${adapter.description}); kernels ${adapter.activeKernels}`);
  gate(adapter.activeKernels === 'v4', 'v4 kernels are not active on this device');

  // 1. O4 parity vs the locked PyTorch FP16 reference, for both kernel generations.
  const o4 = {};
  for (const mode of ['v3', 'v4']) {
    await B('setKernelMode', mode);
    const r = await B('parityVsPyTorch');
    o4[mode] = { worst_rmse: round(r.worst_rmse, 6), per_probe_rmse: r.probes.map((p) => round(p.rmse, 6)) };
    gate(r.worst_rmse <= GATE_PARITY_RMSE, `O4 parity [${mode}] worst RMSE ${r.worst_rmse} > ${GATE_PARITY_RMSE}`);
  }
  console.log(`[verify:gpu] O4 parity vs PyTorch FP16: v3 ${o4.v3.worst_rmse}  v4 ${o4.v4.worst_rmse}  (gate ${GATE_PARITY_RMSE})`);

  // 2. Every demo reference scene / LOD: GPU (v4) vs exact FP32 CPU reference, and vs path tracing.
  await B('setKernelMode', 'v4');
  const demo = [];
  let worstParity = 0;
  let worstV3V4 = 0;
  for (const def of REFERENCE_SCENES) {
    for (const lod of def.lods) {
      const ref = loadPatchReference(def.key, lod);
      const cpu36 = await cachedPrediction(model, ref.tokens, `${def.key}_${lod}`);
      const g = await gpu(ref.tokens);
      gate(isFiniteAll(g.sh3), `${def.key}:${lod} non-finite GPU output`);
      const g36 = splitBounces(g);
      const cpu12 = sumBounces(cpu36, 3);
      const par = rmse(g.sh3, cpu12);
      const parBounce = rmse(g36, cpu36);
      worstParity = Math.max(worstParity, par, parBounce);
      gate(par <= GATE_PARITY_RMSE, `${def.key}:${lod} GPU-vs-CPU RMSE ${par} > ${GATE_PARITY_RMSE}`);
      gate(parBounce <= GATE_PARITY_RMSE, `${def.key}:${lod} per-bounce GPU-vs-CPU RMSE ${parBounce} > ${GATE_PARITY_RMSE}`);
      await B('setKernelMode', 'v3');
      const g3 = await gpu(ref.tokens);
      await B('setKernelMode', 'v4');
      const v3v4 = rmse(g.sh3, g3.sh3);
      worstV3V4 = Math.max(worstV3V4, v3v4);
      const ref12 = sumBounces(ref.refSh36, 3);
      demo.push({
        scene: def.key,
        lod,
        n_tokens: ref.nPatches,
        gpu_vs_cpu_sh_rmse: round(par, 6),
        gpu_vs_cpu_per_bounce_rmse: round(parBounce, 6),
        gpu_v4_vs_v3_sh_rmse: round(v3v4, 6),
        gpu_patch_psnr_3b_db: round(psnrTonemapped(i0Of(Float32Array.from(g.sh3)), i0Of(ref12)), 2),
        cpu_patch_psnr_3b_db: round(psnrTonemapped(i0Of(cpu12), i0Of(ref12)), 2),
      });
    }
  }
  console.log(`[verify:gpu] demo scenes: ${demo.length} token sets, worst GPU-vs-CPU RMSE ${worstParity.toExponential(3)}, worst v4-vs-v3 RMSE ${worstV3V4.toExponential(3)}`);

  // 3. Full held-out sets on the GPU kernels: accuracy + bounce-series contraction on every scene.
  const heldout = {};
  for (const set of ['uniform32', 'distance_lod']) {
    const n = heldoutSceneCount(set);
    const preds = [];
    const gts = [];
    let worstRatio = 0;
    let worstFlux = 0;
    let nonFinite = 0;
    for (let i = 0; i < n; i++) {
      const sc = heldoutScene(set, i);
      const g = await gpu(sc.tokens);
      if (!isFiniteAll(g.sh3)) nonFinite++;
      preds.push(i0Of(Float32Array.from(g.sh3)));
      gts.push(i0Of(sc.target));
      const st = bounceStats(sc.tokens, splitBounces(g));
      worstRatio = Math.max(worstRatio, st.ratio);
      worstFlux = Math.max(worstFlux, st.flux);
    }
    const cat = (parts) => {
      const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
      let off = 0;
      for (const p of parts) {
        out.set(p, off);
        off += p.length;
      }
      return out;
    };
    const p = cat(preds);
    const g = cat(gts);
    const psnr = psnrTonemapped(p, g);
    heldout[set] = {
      scenes: n,
      psnr_db: round(psnr, 2),
      color_bleed_r: round(pearson(tonemapArray(p), tonemapArray(g)), 4),
      non_finite_scenes: nonFinite,
      worst_bounce_ratio: round(worstRatio, 4),
      worst_next_bounce_over_reflected_flux: round(worstFlux, 4),
    };
    gate(nonFinite === 0, `${set}: ${nonFinite} held-out scenes produced non-finite output`);
    gate(psnr >= GATE_HELDOUT_PSNR, `${set}: held-out PSNR ${psnr} < ${GATE_HELDOUT_PSNR}`);
    gate(worstRatio < GATE_BOUNCE_RATIO, `${set}: worst bounce ratio ${worstRatio} >= ${GATE_BOUNCE_RATIO}`);
    console.log(`[verify:gpu] held-out ${set}: ${n} scenes  PSNR ${heldout[set].psnr_db} dB  r ${heldout[set].color_bleed_r}  worst bounce ratio ${heldout[set].worst_bounce_ratio}  worst flux use ${heldout[set].worst_next_bounce_over_reflected_flux}`);
  }

  // 4. Stress inputs: finite, bounded, and still matching the CPU reference.
  const base = loadPatchReference('cornell', 'eco').tokens;
  const nBase = base.length / 21;
  const edit = (fn) => {
    const t = base.slice();
    for (let i = 0; i < nBase; i++) fn(t, i * 21, i);
    return t;
  };
  const rot = (t) => {
    // Rigid rotation about a tilted axis plus a 100 m-scale translation.
    const ax = [0.36, 0.48, 0.8];
    const a = 1.1;
    const c = Math.cos(a), s = Math.sin(a), k = 1 - c;
    const R = [
      [c + ax[0] * ax[0] * k, ax[0] * ax[1] * k - ax[2] * s, ax[0] * ax[2] * k + ax[1] * s],
      [ax[1] * ax[0] * k + ax[2] * s, c + ax[1] * ax[1] * k, ax[1] * ax[2] * k - ax[0] * s],
      [ax[2] * ax[0] * k - ax[1] * s, ax[2] * ax[1] * k + ax[0] * s, c + ax[2] * ax[2] * k],
    ];
    const out = t.slice();
    for (let i = 0; i < nBase; i++) {
      for (const off of [0, 3, 6, 9]) {
        const v = [t[i * 21 + off], t[i * 21 + off + 1], t[i * 21 + off + 2]];
        for (let r = 0; r < 3; r++) out[i * 21 + off + r] = R[r][0] * v[0] + R[r][1] * v[1] + R[r][2] * v[2];
      }
      out[i * 21] += 100;
      out[i * 21 + 1] -= 50;
      out[i * 21 + 2] += 75;
    }
    return out;
  };
  const big = new Float32Array(2048 * 21);
  {
    const sc = heldoutScene('uniform32', 0);
    const n = sc.tokens.length / 21;
    for (let i = 0; i < 2048; i++) {
      big.set(sc.tokens.subarray((i % n) * 21, (i % n) * 21 + 21), i * 21);
      big[i * 21] += Math.floor(i / n) * 0.011;
    }
  }
  const stressCases = [
    ['emission_x1000', edit((t, b) => { t[b + 18] *= 1000; t[b + 19] *= 1000; t[b + 20] *= 1000; })],
    ['no_emitters', edit((t, b) => { t[b + 18] = 0; t[b + 19] = 0; t[b + 20] = 0; })],
    ['all_white_albedo', edit((t, b) => { t[b + 13] = 1; t[b + 14] = 1; t[b + 15] = 1; })],
    ['zero_area_every_5th_patch', edit((t, b, i) => { if (i % 5 === 0) t[b + 12] = 0; })],
    ['huge_area_every_7th_patch', edit((t, b, i) => { if (i % 7 === 0) t[b + 12] = 1e6; })],
    ['all_patches_coincident', edit((t, b) => { t[b] = 0.5; t[b + 1] = 1.0; t[b + 2] = -0.25; })],
    ['single_token', base.slice(0, 21)],
    ['two_tokens', base.slice(0, 42)],
    ['five_tokens', base.slice(0, 105)],
    ['max_capacity_2048_tokens', big],
  ];
  const stress = [];
  for (const [name, tokens] of stressCases) {
    const g = await gpu(tokens);
    const cpu12 = combineBounces(model, await inferBouncesCpu(model, tokens), 3);
    const finite = isFiniteAll(g.sh3) && isFiniteAll(g.sh1) && isFiniteAll(g.sh2);
    let maxV = 0;
    let minI0 = Infinity;
    for (let i = 0; i < g.sh3.length; i++) {
      maxV = Math.max(maxV, Math.abs(g.sh3[i]));
      if (i % 12 < 3) minI0 = Math.min(minI0, g.sh3[i]);
    }
    let refSq = 0;
    for (const v of cpu12) refSq += v * v;
    const refRms = Math.sqrt(refSq / cpu12.length);
    const err = rmse(g.sh3, cpu12);
    const rel = err / Math.max(refRms, 0.05);
    stress.push({ case: name, n_tokens: tokens.length / 21, finite, max_abs_sh: round(maxV, 4), min_i0: round(minI0, 6), gpu_vs_cpu_rmse: round(err, 6), gpu_vs_cpu_relative: round(rel, 5), gpu_ms: round(g.gpuMs, 3) });
    gate(finite, `stress ${name}: non-finite GPU output`);
    gate(maxV <= 3 * 64 + 1e-3, `stress ${name}: output ${maxV} exceeds the structural bound 192`);
    gate(minI0 >= 0, `stress ${name}: negative irradiance ${minI0}`);
    gate(rel <= GATE_STRESS_REL, `stress ${name}: GPU-vs-CPU relative error ${rel} > ${GATE_STRESS_REL}`);
  }
  // SE(3) invariance on the GPU kernels: rigidly moved scene must give the same local SH.
  const gBase = await gpu(base);
  const gMoved = await gpu(rot(base));
  const se3Drift = rmse(gBase.sh3, gMoved.sh3);
  gate(se3Drift <= GATE_SE3_DRIFT, `SE(3) drift ${se3Drift} > ${GATE_SE3_DRIFT}`);
  console.log(`[verify:gpu] stress: ${stress.length} cases, all finite: ${stress.every((s) => s.finite)}; SE(3) drift RMSE ${se3Drift.toExponential(3)}`);

  // 5. Stem cache must not change results.
  await B('setStemCache', false);
  const noCache = await gpu(base);
  await B('setStemCache', true);
  await gpu(base);
  const cached = await gpu(base);
  const cacheDiff = rmse(noCache.sh3, cached.sh3);
  gate(cacheDiff === 0, `stem cache changed the output (RMSE ${cacheDiff})`);

  let gitRev = 'unknown';
  try {
    gitRev = execSync('git rev-parse --short HEAD', { cwd: REPO_ROOT }).toString().trim();
  } catch {}
  report = {
    kind: 'RADIANT_GPU_VERIFICATION',
    generated_at: new Date().toISOString(),
    git_rev_base: gitRev,
    adapter: { vendor: adapter.vendor, architecture: adapter.architecture, description: adapter.description, user_agent: adapter.userAgent, kernels: adapter.activeKernels },
    provenance: inputProvenance(),
    gates: {
      parity_rmse_max: GATE_PARITY_RMSE,
      stress_relative_error_max: GATE_STRESS_REL,
      heldout_psnr_db_min: GATE_HELDOUT_PSNR,
      bounce_ratio_max: GATE_BOUNCE_RATIO,
      se3_drift_rmse_max: GATE_SE3_DRIFT,
    },
    passed: failures.length === 0,
    failures,
    o4_parity_vs_pytorch_fp16: o4,
    demo_scenes: { worst_gpu_vs_cpu_rmse: round(worstParity, 6), worst_v4_vs_v3_rmse: round(worstV3V4, 6), token_sets: demo },
    heldout_full_on_gpu: heldout,
    stress,
    se3_invariance_drift_rmse: round(se3Drift, 6),
    stem_cache_output_rmse: cacheDiff,
    console_errors: h.consoleErrors,
    page_errors: h.pageErrors,
    external_requests: h.externalRequests,
  };
  gate(h.consoleErrors.length === 0 && h.pageErrors.length === 0, `browser reported ${h.consoleErrors.length} console / ${h.pageErrors.length} page errors`);
  report.passed = failures.length === 0;
  report.failures = failures;
} finally {
  await h.close();
}
writeLog(outRel, report);
console.log(`[verify:gpu] ${report.passed ? 'PASSED' : 'FAILED'} -> ${resolve(REPO_ROOT, outRel)}`);
if (!report.passed) process.exit(1);
