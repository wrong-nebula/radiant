/**
 * Quantitative accuracy on every playable demo scene against path-traced references.
 *
 * For each scene and patch-LOD mode the exact FP32 CPU reference of the shipped INT8 network is
 * compared with NVIDIA Warp path tracing (same tracer and conventions as the training data):
 *
 *   patch space  tone-mapped PSNR of the predicted per-patch indirect irradiance I0 for 1 / 2 / 3
 *                bounces, colour-bleed correlation, SH direction cosine, full-SH RMSE;
 *   image space  the engine's indirect-irradiance image (network SH -> bilateral patch interpolation,
 *                exactly as the TSL node shades) vs a per-pixel path-traced image: PSNR + SSIM, plus
 *                the split into representation error (reference SH through the same interpolation)
 *                and network error.
 *
 * Results are written to artifacts/verification/accuracy_demo_scenes.json.
 */
import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildDemoRoom } from '../../src/viewer/sceneTokens.ts';
import { REFERENCE_SCENES } from '../reference/sceneExport.ts';
import { shadeDiffuseIrradiance } from '../lib/giShading.ts';
import { pearson, psnrMasked, psnrTonemapped, relEnergyError, rmse, scatterTonemapped, ssimMasked, tonemapArray } from '../lib/metrics.ts';
import { repoPath } from '../lib/paths.ts';
import {
  cachedPrediction,
  i0Of,
  loadGBuffer,
  loadPatchReference,
  loadPixelReference,
  referenceReport,
  sumBounces,
  sumPixelBounces,
} from '../lib/references.ts';
import { round, writeLog } from '../lib/report.ts';
import { assertOracleInputs, inputProvenance, modelQ8 } from '../lib/suite.ts';

interface DemoGate {
  patch_psnr_3b_min: number;
  image_psnr_min: number;
  image_ssim_min: number;
}
const gates = JSON.parse(readFileSync(repoPath('tests', 'accuracy', 'gates.json'), 'utf8')) as {
  heldout_patch_psnr_db_min: number;
  demo: Record<string, DemoGate>;
};

function shDirCosine(pred12: Float32Array, ref12: Float32Array, minLuma = 0.02): number {
  const w = [0.2126, 0.7152, 0.0722];
  const n = pred12.length / 12;
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    const b = i * 12;
    const luma = w[0] * ref12[b] + w[1] * ref12[b + 1] + w[2] * ref12[b + 2];
    if (luma <= minLuma) continue;
    const pv = [0, 0, 0];
    const gv = [0, 0, 0];
    for (let d = 0; d < 3; d++) {
      for (let c = 0; c < 3; c++) {
        pv[d] += pred12[b + 3 + d * 3 + c] * w[c];
        gv[d] += ref12[b + 3 + d * 3 + c] * w[c];
      }
    }
    const np = Math.hypot(pv[0], pv[1], pv[2]);
    const ng = Math.hypot(gv[0], gv[1], gv[2]);
    if (np < 1e-8 || ng < 1e-8) continue;
    sum += (pv[0] * gv[0] + pv[1] * gv[1] + pv[2] * gv[2]) / (np * ng);
    cnt++;
  }
  return cnt > 0 ? sum / cnt : 0;
}

type Json = Record<string, unknown>;
const log: Json = { scenes: {} };
const summaryRows: string[] = [];

beforeAll(() => {
  assertOracleInputs();
});

describe('demo-scene accuracy vs path-traced references', () => {
  for (const def of REFERENCE_SCENES) {
    it(`${def.key}: patch + image accuracy for LODs ${def.lods.join(', ')}`, async () => {
      const model = modelQ8();
      const objects = buildDemoRoom(def.room).objects;
      const gb = loadGBuffer(def.key);
      const px = loadPixelReference(def.key);
      expect(px.index.length).toBe(gb.nPixels);
      const ptIrr = sumPixelBounces(px.i0Bounces, 3);
      const ptImage = scatterTonemapped(px.width, px.height, px.index, ptIrr);
      // Diffuse bounce radiance actually added to the frame: albedo x indirect irradiance.
      const timesAlbedo = (irr: Float32Array): Float32Array => irr.map((v, i) => v * gb.pixAlbedo[i]);
      const ptRadImage = scatterTonemapped(px.width, px.height, px.index, timesAlbedo(ptIrr));
      const sceneLog: Json = { description: def.description, lods: {} };

      for (const lod of def.lods) {
        const ref = loadPatchReference(def.key, lod);
        const pred36 = await cachedPrediction(model, ref.tokens, `${def.key}_${lod}`);
        for (let i = 0; i < pred36.length; i++) expect(Number.isFinite(pred36[i])).toBe(true);

        const patch: Json = {};
        for (const b of [1, 2, 3]) {
          const p12 = sumBounces(pred36, b);
          const r12 = sumBounces(ref.refSh36, b);
          patch[`psnr_${b}b_db`] = round(psnrTonemapped(i0Of(p12), i0Of(r12)), 2);
        }
        const pred12 = sumBounces(pred36, 3);
        const ref12 = sumBounces(ref.refSh36, 3);
        patch.color_bleed_r = round(pearson(tonemapArray(i0Of(pred12)), tonemapArray(i0Of(ref12))), 4);
        patch.sh_dir_cosine = round(shDirCosine(pred12, ref12), 4);
        patch.sh_rmse = round(rmse(pred12, ref12), 4);
        patch.i0_rel_energy_error = round(relEnergyError(i0Of(pred12), i0Of(ref12)), 4);

        // Image space: shade the G-buffer with predicted SH and with path-traced patch SH.
        const irrPred = shadeDiffuseIrradiance(ref.tokens, pred12, ref.ranges, gb.pixPos, gb.pixNormal, gb.pixObject);
        const irrRefSH = shadeDiffuseIrradiance(ref.tokens, ref12, ref.ranges, gb.pixPos, gb.pixNormal, gb.pixObject);
        const imgPred = scatterTonemapped(px.width, px.height, gb.pixIndex, irrPred);
        const imgRefSH = scatterTonemapped(px.width, px.height, gb.pixIndex, irrRefSH);
        const radPred = scatterTonemapped(px.width, px.height, gb.pixIndex, timesAlbedo(irrPred));
        const radSsim = ssimMasked(radPred, ptRadImage);
        const e2e = ssimMasked(imgPred, ptImage);
        const rep = ssimMasked(imgRefSH, ptImage);
        const net = ssimMasked(imgPred, imgRefSH);
        const image: Json = {
          end_to_end_psnr_db: round(psnrMasked(imgPred, ptImage), 2),
          end_to_end_ssim: round(e2e.ssim, 4),
          representation_psnr_db: round(psnrMasked(imgRefSH, ptImage), 2),
          representation_ssim: round(rep.ssim, 4),
          network_only_psnr_db: round(psnrMasked(imgPred, imgRefSH), 2),
          network_only_ssim: round(net.ssim, 4),
          bounce_radiance_end_to_end_psnr_db: round(psnrMasked(radPred, ptRadImage), 2),
          bounce_radiance_end_to_end_ssim: round(radSsim.ssim, 4),
          irradiance_energy_ratio_engine_over_path_traced: round(irrPred.reduce((a, b) => a + b, 0) / Math.max(ptIrr.reduce((a, b) => a + b, 0), 1e-12), 4),
          ssim_window_coverage: round(e2e.windowCoverage, 4),
          pixels: gb.nPixels,
        };

        const perObject = ref.ranges.map((r, o) => {
          const sl = (a: Float32Array): Float32Array => a.subarray(r.patchStart * 12, (r.patchStart + r.patchCount) * 12);
          return {
            name: objects[o]?.name ?? `object ${o}`,
            emitter: Boolean(objects[o]?.isEmitter),
            patches: r.patchCount,
            psnr_3b_db: round(psnrTonemapped(i0Of(sl(pred12)), i0Of(sl(ref12))), 2),
          };
        });

        (sceneLog.lods as Json)[lod] = { n_tokens: ref.nPatches, patch, image, per_object: perObject };
        summaryRows.push(
          `${def.key.padEnd(20)} ${lod.padEnd(8)} N=${String(ref.nPatches).padStart(3)}  patch PSNR 1b/2b/3b ${patch.psnr_1b_db}/${patch.psnr_2b_db}/${patch.psnr_3b_db} dB  r=${patch.color_bleed_r}` +
            `  | image e2e ${image.end_to_end_psnr_db} dB SSIM ${image.end_to_end_ssim}  repr ${image.representation_psnr_db} dB SSIM ${image.representation_ssim}  net ${image.network_only_psnr_db} dB SSIM ${image.network_only_ssim}`,
        );

        const gate = gates.demo[`${def.key}:${lod}`];
        if (gate) {
          expect(patch.psnr_3b_db as number, `${def.key}:${lod} patch PSNR`).toBeGreaterThanOrEqual(gate.patch_psnr_3b_min);
          expect(image.end_to_end_psnr_db as number, `${def.key}:${lod} image PSNR`).toBeGreaterThanOrEqual(gate.image_psnr_min);
          expect(image.end_to_end_ssim as number, `${def.key}:${lod} image SSIM`).toBeGreaterThanOrEqual(gate.image_ssim_min);
        }
        (((sceneLog.lods as Json)[lod] as Json).gate as unknown) = gate ?? null;
        (((sceneLog.lods as Json)[lod] as Json).meets_heldout_28db_bar as unknown) = (patch.psnr_3b_db as number) >= gates.heldout_patch_psnr_db_min;
      }
      (log.scenes as Json)[def.key] = sceneLog;
    });
  }

  it('writes the accuracy log', () => {
    const rep = referenceReport();
    const scenes = log.scenes as Record<string, { lods: Record<string, { patch: Record<string, number>; image: Record<string, number>; meets_heldout_28db_bar: boolean }> }>;
    expect(Object.keys(scenes).length).toBe(REFERENCE_SCENES.length);
    const auto = Object.entries(scenes).map(([k, s]) => ({ key: k, ...s.lods.auto }));
    const body = {
      kind: 'RADIANT_ACCURACY_DEMO_SCENES',
      evaluated: 'exact FP32 CPU reference of artifacts/radiant_gi_q8.bin (the WebGPU kernels are checked against this reference in gpu_verification.json)',
      reference: {
        tracer: 'NVIDIA Warp 3-bounce patch path tracer (radiant/datagen/warp_tracer.py), bounce 0 excluded',
        device: rep.device,
        rays_per_patch: rep.rays_per_patch_total,
        rays_per_pixel: rep.rays_per_pixel_total,
        o1_physics_gate_passed_in_trace_session: Boolean(rep.o1_physics_gate_rerun.passed),
      },
      metrics: {
        tone_mapping: 'Reinhard x/(1+x) then gamma 1/2.2, peak 1.0 (same as the O3 held-out gate)',
        patch_psnr: 'tone-mapped PSNR of per-patch indirect irradiance I0 (RGB) over all patches',
        image: 'indirect-irradiance image at the scene camera, 320x190; SSIM = Wang et al. 2004 (11x11 Gaussian, sigma 1.5), windows touching emitter/background pixels excluded',
        end_to_end: 'network SH + bilateral patch interpolation (as shaded by radiantGINode) vs per-pixel path tracing',
        representation: 'path-traced patch SH through the same interpolation vs per-pixel path tracing (error floor of the patch representation)',
        network_only: 'network SH vs path-traced patch SH, both through the same interpolation',
        bounce_radiance: 'end-to-end comparison of albedo x indirect irradiance, the diffuse bounce radiance the node adds to the frame',
      },
      provenance: inputProvenance(),
      gates: gates,
      summary_auto_lod: auto.map((a) => ({
        scene: a.key,
        patch_psnr_3b_db: a.patch.psnr_3b_db,
        image_end_to_end_psnr_db: a.image.end_to_end_psnr_db,
        image_end_to_end_ssim: a.image.end_to_end_ssim,
        meets_heldout_28db_bar: a.meets_heldout_28db_bar,
      })),
      scenes: log.scenes,
    };
    writeLog('artifacts/verification/accuracy_demo_scenes.json', body);
    console.log('\n' + summaryRows.join('\n') + '\n');
  });
});
