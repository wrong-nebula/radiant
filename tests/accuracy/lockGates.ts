/**
 * Lock the demo-scene regression gates slightly below the currently measured accuracy.
 *
 *   node tests/accuracy/lockGates.ts
 *
 * Reads artifacts/verification/accuracy_demo_scenes.json and rewrites tests/accuracy/gates.json.
 * Run only after an intentional change to the weights, the tokenizer, the references or the shader's
 * patch interpolation (src/radiant/radiantGINode.ts + tests/lib/giShading.ts).
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { repoPath } from '../lib/paths.ts';

const PSNR_MARGIN_DB = 0.3;
const SSIM_MARGIN = 0.01;
const floor1 = (x: number): number => Math.floor(x * 10) / 10;
const floor3 = (x: number): number => Math.floor(x * 1000) / 1000;

const log = JSON.parse(readFileSync(repoPath('artifacts', 'verification', 'accuracy_demo_scenes.json'), 'utf8')) as {
  scenes: Record<string, { lods: Record<string, { patch: { psnr_3b_db: number }; image: { end_to_end_psnr_db: number; end_to_end_ssim: number } }> }>;
};
const gatesPath = repoPath('tests', 'accuracy', 'gates.json');
const gates = JSON.parse(readFileSync(gatesPath, 'utf8')) as Record<string, unknown>;
const demo: Record<string, { patch_psnr_3b_min: number; image_psnr_min: number; image_ssim_min: number }> = {};
for (const [key, scene] of Object.entries(log.scenes)) {
  for (const [lod, m] of Object.entries(scene.lods)) {
    demo[`${key}:${lod}`] = {
      patch_psnr_3b_min: floor1(m.patch.psnr_3b_db - PSNR_MARGIN_DB),
      image_psnr_min: floor1(m.image.end_to_end_psnr_db - PSNR_MARGIN_DB),
      image_ssim_min: floor3(m.image.end_to_end_ssim - SSIM_MARGIN),
    };
  }
}
gates.demo = demo;
writeFileSync(gatesPath, JSON.stringify(gates, null, 2) + '\n');
console.log(`[gates] locked ${Object.keys(demo).length} demo-scene gates (${PSNR_MARGIN_DB} dB / ${SSIM_MARGIN} SSIM below measured)`);
