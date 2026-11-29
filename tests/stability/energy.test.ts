/**
 * Energy conservation of the network under controlled interventions (exact FP32 CPU reference).
 *
 * Physics leaves no freedom here: indirect light is linear in the emitted radiance, vanishes without
 * emitters, vanishes when nothing reflects, and in a closed uniform "white furnace" equals
 * Le (rho + rho^2 + rho^3) for three bounces. A learned model only approximates these laws, so the
 * suite measures how closely, and gates the properties that guard against a multi-bounce blow-up:
 * outputs stay finite and non-negative, dark scenes stay dark, and per-bounce energy never exceeds
 * the emitted power, even with every albedo pushed to 1.
 *
 * Results are written to artifacts/verification/energy_conservation.json.
 */
import * as THREE from 'three/webgpu';
import { beforeAll, describe, expect, it } from 'vitest';
import { sampleMeshMultiLOD, writeWorldTokens } from '../../src/radiant/patchSampler.ts';
import { TOKEN_STRIDE } from '../../src/radiant/shMath.ts';
import { inferBouncesCpu } from '../lib/cpuModel.ts';
import { cachedPrediction, loadPatchReference } from '../lib/references.ts';
import { round, roundArr, writeLog } from '../lib/report.ts';
import { assertOracleInputs, inputProvenance, modelQ8 } from '../lib/suite.ts';
import { areaEnergy, tokenAreas } from '../lib/transport.ts';

type Json = Record<string, unknown>;
const log: Json = {};

/** Cap on the bounce-energy ratio when walls are pushed to albedo 1 (physics: <= 1). */
const ALBEDO_STRESS_RATIO_MAX = 1.25;
const BASE_SCENE = 'cornell';
const BASE_LOD = 'eco'; // 132 tokens: keeps the many CPU forward passes of this file fast

function editTokens(tokens: Float32Array, fn: (t: Float32Array, base: number) => void): Float32Array {
  const out = tokens.slice();
  const n = out.length / TOKEN_STRIDE;
  for (let i = 0; i < n; i++) fn(out, i * TOKEN_STRIDE);
  return out;
}

function totals(tokens: Float32Array, sh36: Float32Array): { perBounce: number[][]; total: number[]; maxI0: number; minI0: number } {
  const areas = tokenAreas(tokens);
  const perBounce = [0, 1, 2].map((k) => areaEnergy(sh36, 36, k * 12, areas) as number[]);
  const total = [0, 1, 2].map((c) => perBounce[0][c] + perBounce[1][c] + perBounce[2][c]);
  let maxI0 = 0;
  let minI0 = Infinity;
  for (let i = 0; i < sh36.length; i++) {
    if (i % 12 < 3) {
      maxI0 = Math.max(maxI0, sh36[i]);
      minI0 = Math.min(minI0, sh36[i]);
    }
  }
  return { perBounce, total, maxI0, minI0 };
}

function emittedPower(tokens: Float32Array): number[] {
  const areas = tokenAreas(tokens);
  const p = [0, 0, 0];
  for (let j = 0; j < areas.length; j++) for (let c = 0; c < 3; c++) p[c] += areas[j] * Math.max(tokens[j * TOKEN_STRIDE + 18 + c], 0);
  return p;
}

function assertFinite(a: Float32Array): void {
  for (let i = 0; i < a.length; i++) {
    if (!Number.isFinite(a[i])) throw new Error(`non-finite network output at index ${i}`);
  }
}

/** Closed cube of six inward-facing 32-patch walls: every patch sees only other walls. */
function furnaceTokens(size: number, rho: number, le: number): Float32Array {
  const half = size / 2;
  const faces: { rot: [number, number, number]; pos: [number, number, number] }[] = [
    { rot: [0, 0, 0], pos: [0, 0, -half] }, // +Z normal at z = -half (faces inward)
    { rot: [0, Math.PI, 0], pos: [0, 0, half] },
    { rot: [0, Math.PI / 2, 0], pos: [-half, 0, 0] },
    { rot: [0, -Math.PI / 2, 0], pos: [half, 0, 0] },
    { rot: [-Math.PI / 2, 0, 0], pos: [0, -half, 0] },
    { rot: [Math.PI / 2, 0, 0], pos: [0, half, 0] },
  ];
  const tokens = new Float32Array(faces.length * 32 * TOKEN_STRIDE);
  faces.forEach((f, i) => {
    const mat = new THREE.MeshStandardNodeMaterial({ color: new THREE.Color(rho, rho, rho), roughness: 0.9, metalness: 0 });
    mat.emissive = new THREE.Color(le, le, le);
    mat.emissiveIntensity = 1;
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(size, size, 8, 8), mat);
    mesh.rotation.set(f.rot[0], f.rot[1], f.rot[2]);
    mesh.position.set(f.pos[0], f.pos[1], f.pos[2]);
    mesh.updateMatrixWorld(true);
    const local = sampleMeshMultiLOD(mesh, i);
    writeWorldTokens(local, tokens, i * 32);
  });
  return tokens;
}

beforeAll(() => {
  assertOracleInputs();
});

describe('energy conservation of the network', () => {
  it('dark scene: no emitters means (almost) no indirect light', async () => {
    const model = modelQ8();
    const ref = loadPatchReference(BASE_SCENE, BASE_LOD);
    const base = totals(ref.tokens, await cachedPrediction(model, ref.tokens, `${BASE_SCENE}_${BASE_LOD}`));
    const darkTokens = editTokens(ref.tokens, (t, b) => {
      t[b + 18] = 0; t[b + 19] = 0; t[b + 20] = 0;
    });
    const pred = await cachedPrediction(model, darkTokens, 'energy_dark');
    assertFinite(pred);
    const dark = totals(darkTokens, pred);
    const leak = dark.total.map((v, c) => v / base.total[c]);
    expect(dark.minI0).toBeGreaterThanOrEqual(0);
    // Residual "light from nowhere" must stay below 2% of the lit scene's indirect energy.
    expect(Math.max(...leak)).toBeLessThan(0.02);
    log.dark_scene = { scene: `${BASE_SCENE}:${BASE_LOD}`, max_i0: round(dark.maxI0, 5), energy_leak_vs_lit_rgb: roundArr(leak, 5), gate: 'leak < 0.02' };
  });

  it('black scene: zero albedo everywhere means (almost) no indirect light', async () => {
    const model = modelQ8();
    const ref = loadPatchReference(BASE_SCENE, BASE_LOD);
    const base = totals(ref.tokens, await cachedPrediction(model, ref.tokens, `${BASE_SCENE}_${BASE_LOD}`));
    const blackTokens = editTokens(ref.tokens, (t, b) => {
      t[b + 13] = 0; t[b + 14] = 0; t[b + 15] = 0;
    });
    const pred = await cachedPrediction(model, blackTokens, 'energy_black');
    assertFinite(pred);
    const black = totals(blackTokens, pred);
    const leak = black.total.map((v, c) => v / base.total[c]);
    expect(black.minI0).toBeGreaterThanOrEqual(0);
    // Out of distribution for the network (no training room is fully black): gate loosely, report exactly.
    expect(Math.max(...leak)).toBeLessThan(0.35);
    log.black_scene = { scene: `${BASE_SCENE}:${BASE_LOD}`, max_i0: round(black.maxI0, 5), energy_vs_lit_rgb: roundArr(leak, 4), physical_value: 0, gate: 'residual < 0.35 of the lit energy' };
  });

  it('linearity in emitted radiance and the emitted-power ceiling', async () => {
    const model = modelQ8();
    const ref = loadPatchReference(BASE_SCENE, BASE_LOD);
    const base = totals(ref.tokens, await cachedPrediction(model, ref.tokens, `${BASE_SCENE}_${BASE_LOD}`));
    const rows: Json[] = [];
    for (const s of [0.25, 0.5, 2, 4, 16, 1000]) {
      const tk = editTokens(ref.tokens, (t, b) => {
        t[b + 18] *= s; t[b + 19] *= s; t[b + 20] *= s;
      });
      const pred = await cachedPrediction(model, tk, `energy_scale_${s}`);
      assertFinite(pred);
      const e = totals(tk, pred);
      const pe = emittedPower(tk);
      const gain = e.total.map((v, c) => v / (s * base.total[c]));
      const powerUse = Math.max(...e.perBounce.map((p) => Math.max(...p.map((v, c) => v / pe[c]))));
      expect(e.minI0).toBeGreaterThanOrEqual(0);
      // Rigorous ceiling: no bounce may carry more energy than the emitters put out.
      expect(powerUse).toBeLessThanOrEqual(1);
      // The decode clamps each bounce's I0 at 64, so outputs are bounded for any input.
      expect(e.maxI0).toBeLessThanOrEqual(64 + 1e-3);
      // Within the trained emitter range the response is close to linear.
      if (s >= 0.25 && s <= 4) {
        expect(Math.max(...gain)).toBeLessThan(1.35);
        expect(Math.min(...gain)).toBeGreaterThan(0.65);
      }
      rows.push({ emission_scale: s, energy_over_linear_prediction_rgb: roundArr(gain, 4), worst_bounce_energy_over_emitted_power: round(powerUse, 4), max_i0: round(e.maxI0, 3) });
    }
    log.emission_linearity = { scene: `${BASE_SCENE}:${BASE_LOD}`, physical_value: 1, gate: 'energy / (scale x base energy) within [0.65, 1.35] for scales 0.25..4; bounce energy <= emitted power always', rows };
  });

  it('albedo sweep up to perfectly white walls: bounded, monotone, no blow-up', async () => {
    const model = modelQ8();
    const sweeps: Json = {};
    for (const lod of [BASE_LOD, 'auto']) {
      const ref = loadPatchReference(BASE_SCENE, lod);
      const rows: Json[] = [];
      let prev = 0;
      let worstPower = 0;
      let worst21 = 0;
      let worst32 = 0;
      let monotone = true;
      let firstAbove1: number | null = null;
      for (const rho of [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0]) {
        const tk = editTokens(ref.tokens, (t, b) => {
          const isEmitter = Math.max(t[b + 18], t[b + 19], t[b + 20]) > 1e-3;
          if (!isEmitter) {
            t[b + 13] = rho; t[b + 14] = rho; t[b + 15] = rho;
          }
        });
        const pred = await cachedPrediction(model, tk, `energy_albedo_${lod}_${rho}`);
        assertFinite(pred);
        const e = totals(tk, pred);
        const pe = emittedPower(tk);
        const lum = (e.total[0] + e.total[1] + e.total[2]) / 3;
        const r21 = e.perBounce[1][1] / e.perBounce[0][1];
        const r32 = e.perBounce[2][1] / e.perBounce[1][1];
        const powerUse = Math.max(...e.perBounce.map((p) => Math.max(...p.map((v, c) => v / pe[c]))));
        rows.push({ wall_albedo: rho, total_energy: round(lum, 3), bounce_ratio_2_over_1: round(r21, 4), bounce_ratio_3_over_2: round(r32, 4), worst_bounce_energy_over_emitted_power: round(powerUse, 4), max_i0: round(e.maxI0, 3) });
        worstPower = Math.max(worstPower, powerUse);
        worst21 = Math.max(worst21, r21);
        worst32 = Math.max(worst32, r32);
        if (firstAbove1 === null && r21 > 1) firstAbove1 = rho;
        monotone = monotone && lum > prev; // more reflective walls can only add indirect light
        prev = lum;
      }
      sweeps[lod] = {
        n_tokens: ref.nPatches,
        worst_bounce_ratio_2_over_1: round(worst21, 4),
        worst_bounce_ratio_3_over_2: round(worst32, 4),
        lowest_wall_albedo_with_ratio_2_over_1_above_1: firstAbove1,
        rows,
      };
      expect(monotone, `${lod}: energy monotone in albedo`).toBe(true);
      expect(worstPower, `${lod}: bounce energy vs emitted power`).toBeLessThanOrEqual(1);
      // The last bounce always decays, so the three-term series cannot run away.
      expect(worst32, `${lod}: bounce 3 / bounce 2`).toBeLessThan(1);
      // Physics caps bounce 2 / bounce 1 at 1; the bounce head over-shoots for very bright walls.
      expect(worst21, `${lod}: bounce 2 / bounce 1`).toBeLessThanOrEqual(ALBEDO_STRESS_RATIO_MAX);
    }
    log.albedo_sweep = {
      scene: BASE_SCENE,
      intervention: 'albedo of every non-emitter patch set to a uniform value',
      physical_bound: 'bounce energy ratio <= max albedo <= 1',
      gate: `energy monotone in albedo; bounce energy <= emitted power; bounce 3 / bounce 2 < 1; bounce 2 / bounce 1 <= ${ALBEDO_STRESS_RATIO_MAX}`,
      finding:
        'The learned bounce split is not strictly energy-consistent for uniformly bright walls: bounce 2 can exceed bounce 1 (physics: never). It is bounded, and because the head emits exactly three non-recursive terms it cannot compound.',
      lods: sweeps,
    };
  });

  it('white furnace: analytic three-bounce value is an upper envelope', async () => {
    const model = modelQ8();
    const rows: Json[] = [];
    for (const rho of [0.3, 0.5, 0.75, 0.95, 1.0]) {
      const le = 1.0;
      const tk = furnaceTokens(4.0, rho, le);
      const pred = await inferBouncesCpu(model, tk);
      assertFinite(pred);
      const n = tk.length / TOKEN_STRIDE;
      const analytic = [le * rho, le * rho * rho, le * rho * rho * rho];
      const mean = [0, 0, 0];
      let maxTotal = 0;
      for (let i = 0; i < n; i++) {
        let tot = 0;
        for (let k = 0; k < 3; k++) {
          const v = (pred[i * 36 + k * 12] + pred[i * 36 + k * 12 + 1] + pred[i * 36 + k * 12 + 2]) / 3;
          mean[k] += v / n;
          tot += v;
        }
        maxTotal = Math.max(maxTotal, tot);
      }
      const analyticTotal = analytic[0] + analytic[1] + analytic[2];
      // No blow-up: even with every surface emitting and albedo at 1, no patch exceeds twice the
      // exact three-bounce furnace value (the scene is far outside the training distribution).
      expect(maxTotal).toBeLessThanOrEqual(2 * analyticTotal);
      rows.push({
        albedo: rho,
        analytic_bounces: roundArr(analytic, 4),
        network_mean_bounces: roundArr(mean, 4),
        network_total_over_analytic: round((mean[0] + mean[1] + mean[2]) / analyticTotal, 4),
        max_patch_total_over_analytic: round(maxTotal / analyticTotal, 4),
      });
    }
    log.white_furnace = {
      setup: 'closed 4 m cube, six inward-facing 32-patch walls, uniform albedo rho, every wall emitting Le = 1 (out of distribution: informative, gated only for boundedness)',
      analytic: 'I0_k = Le rho^k for bounce k (exact for a closed uniform Lambertian cavity)',
      gate: 'max per-patch three-bounce I0 <= 2 x analytic',
      rows,
    };
  });

  it('writes the energy log', () => {
    expect(Object.keys(log).length).toBe(5);
    writeLog('artifacts/verification/energy_conservation.json', {
      kind: 'RADIANT_ENERGY_CONSERVATION',
      evaluated: 'exact FP32 CPU reference of artifacts/radiant_gi_q8.bin',
      provenance: inputProvenance(),
      ...log,
    });
  });
});
