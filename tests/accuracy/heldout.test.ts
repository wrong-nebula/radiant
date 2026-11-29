/**
 * Held-out accuracy on the sealed bundle of strictly unseen scenes (1024-spp Warp ground truth).
 *
 * The exact FP32 CPU reference is evaluated on a deterministic stratified subset (the WebGPU harness
 * evaluates all 256 + 128 scenes on the GPU kernels; see gpu_verification.json). Metric definitions
 * are the ones of the Python O3 gate (radiant/sh_math.py).
 *
 * Results are written to artifacts/verification/accuracy_heldout.json.
 */
import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { type HeldoutScene, heldoutScene, heldoutSceneCount, heldoutSubset } from '../lib/heldout.ts';
import { pearson, psnrTonemapped, rmse, tonemapArray } from '../lib/metrics.ts';
import { repoPath } from '../lib/paths.ts';
import { cachedPrediction, i0Of, sumBounces } from '../lib/references.ts';
import { round, writeLog } from '../lib/report.ts';
import { assertOracleInputs, inputProvenance, modelFP16, modelQ8 } from '../lib/suite.ts';

const gates = JSON.parse(readFileSync(repoPath('tests', 'accuracy', 'gates.json'), 'utf8')) as {
  heldout_patch_psnr_db_min: number;
  heldout_color_bleed_r_min: number;
};

type Json = Record<string, unknown>;
const log: Json = {};

function concat(parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((a, p) => a + p.length, 0));
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

async function evaluate(set: HeldoutScene['set'], perTopology: number): Promise<Json> {
  const q8 = modelQ8();
  const fp16 = modelFP16();
  const picks = heldoutSubset(set, perTopology);
  const predQ: Float32Array[] = [];
  const predF: Float32Array[] = [];
  const gt: Float32Array[] = [];
  const perTopo = new Map<string, { p: Float32Array[]; g: Float32Array[] }>();
  let tokens = 0;
  for (const idx of picks) {
    const sc = heldoutScene(set, idx);
    const pq = sumBounces(await cachedPrediction(q8, sc.tokens, `heldout_${set}_${idx}`), 3);
    predQ.push(pq);
    gt.push(sc.target);
    tokens += sc.tokens.length / 21;
    const t = perTopo.get(sc.topology) ?? { p: [], g: [] };
    t.p.push(pq);
    t.g.push(sc.target);
    perTopo.set(sc.topology, t);
    // FP16 export on the first scene of each topology: quantisation must not move the result.
    if (t.p.length === 1) predF.push(sumBounces(await cachedPrediction(fp16, sc.tokens, `heldout_fp16_${set}_${idx}`), 3), pq);
  }
  const p = concat(predQ);
  const g = concat(gt);
  for (let i = 0; i < p.length; i++) expect(Number.isFinite(p[i])).toBe(true);
  const psnr = psnrTonemapped(i0Of(p), i0Of(g));
  const r = pearson(tonemapArray(i0Of(p)), tonemapArray(i0Of(g)));
  expect(psnr, `${set} held-out PSNR`).toBeGreaterThanOrEqual(gates.heldout_patch_psnr_db_min);
  expect(r, `${set} held-out colour-bleed correlation`).toBeGreaterThanOrEqual(gates.heldout_color_bleed_r_min);

  // INT8 runtime weights vs FP16 export on identical inputs.
  const fpParts = predF.filter((_, i) => i % 2 === 0);
  const q8Parts = predF.filter((_, i) => i % 2 === 1);
  const quantRmse = rmse(concat(fpParts), concat(q8Parts));
  expect(quantRmse).toBeLessThan(0.02);

  return {
    scenes_evaluated: picks.length,
    scenes_in_bundle: heldoutSceneCount(set),
    scene_indices: picks,
    tokens,
    psnr_db: round(psnr, 2),
    color_bleed_r: round(r, 4),
    sh_rmse: round(rmse(p, g), 4),
    int8_vs_fp16_weights_sh_rmse: round(quantRmse, 5),
    per_topology: [...perTopo.entries()].map(([name, t]) => ({
      topology: name,
      scenes: t.p.length,
      psnr_db: round(psnrTonemapped(i0Of(concat(t.p)), i0Of(concat(t.g))), 2),
    })),
  };
}

beforeAll(() => {
  assertOracleInputs();
});

describe('held-out accuracy (CPU reference, stratified subset)', () => {
  it('uniform-32 unseen rooms', async () => {
    log.uniform32 = await evaluate('uniform32', 3);
  });
  it('distance-LOD unseen rooms', async () => {
    log.distance_lod = await evaluate('distance_lod', 2);
  });
  it('writes the held-out log', () => {
    expect(log.uniform32).toBeDefined();
    expect(log.distance_lod).toBeDefined();
    writeLog('artifacts/verification/accuracy_heldout.json', {
      kind: 'RADIANT_ACCURACY_HELDOUT_SUBSET',
      evaluated: 'exact FP32 CPU reference of artifacts/radiant_gi_q8.bin',
      gates: { psnr_db_min: gates.heldout_patch_psnr_db_min, color_bleed_r_min: gates.heldout_color_bleed_r_min },
      provenance: inputProvenance(),
      ...log,
    });
  });
});
