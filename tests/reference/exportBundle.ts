/**
 * Export the reference-scene bundle consumed by the Colab path-tracing job.
 *
 *   node tests/reference/exportBundle.ts [--out .cache/reference] [--width 320] [--height 190]
 *
 * Output: `<out>/scene_bundle.json` (manifest: array name -> dtype/shape/offset) + `<out>/scene_bundle.bin`.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  REFERENCE_SCENES,
  buildReferenceScene,
  exportPatchTables,
  exportSceneGeometry,
  renderGBuffer,
  tokenizeReferenceScene,
} from './sceneExport.ts';

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const args = process.argv.slice(2);
const argVal = (name: string, dflt: string): string => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const outDir = resolve(REPO_ROOT, argVal('--out', '.cache/reference'));
const width = Number(argVal('--width', '320'));
const height = Number(argVal('--height', '190'));

type Arr = Float32Array | Int32Array;
const chunks: Uint8Array[] = [];
let cursor = 0;
const arrays: Record<string, { dtype: string; shape: number[]; offset: number; bytes: number }> = {};
function put(name: string, data: Arr, shape: number[]): void {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const expected = shape.reduce((a, b) => a * b, 1);
  if (expected !== data.length) throw new Error(`Shape mismatch for ${name}: ${shape} vs ${data.length}`);
  arrays[name] = { dtype: data instanceof Float32Array ? 'float32' : 'int32', shape, offset: cursor, bytes: bytes.byteLength };
  chunks.push(bytes.slice());
  cursor += bytes.byteLength;
}

const scenesMeta: Record<string, unknown> = {};
for (const def of REFERENCE_SCENES) {
  const t0 = performance.now();
  const scene = buildReferenceScene(def);
  const geo = exportSceneGeometry(scene);
  const F = geo.nFaces;
  put(`${def.key}/verts`, geo.verts, [F * 3, 3]);
  put(`${def.key}/face_normals`, geo.faceNormals, [F, 3]);
  put(`${def.key}/face_albedo`, geo.faceAlbedo, [F, 3]);
  put(`${def.key}/face_roughness`, geo.faceRoughness, [F]);
  put(`${def.key}/face_metallic`, geo.faceMetallic, [F]);
  put(`${def.key}/face_emission`, geo.faceEmission, [F, 3]);
  put(`${def.key}/face_object`, geo.faceObject, [F]);
  put(`${def.key}/face_area`, geo.faceArea, [F]);

  const lodMeta: Record<string, unknown> = {};
  for (const lod of def.lods) {
    const set = tokenizeReferenceScene(scene, lod);
    const tab = exportPatchTables(scene, set, geo);
    const P = tab.nPatches;
    const pre = `${def.key}/lod/${lod}`;
    put(`${pre}/tokens`, tab.tokens, [P, 21]);
    put(`${pre}/patch_object`, tab.patchObject, [P]);
    put(`${pre}/patch_tri_offsets`, tab.triOffsets, [P]);
    put(`${pre}/patch_tri_counts`, tab.triCounts, [P]);
    put(`${pre}/patch_tri_indices`, tab.triIndices, [tab.triIndices.length]);
    put(`${pre}/patch_tri_cdf`, tab.triCdf, [tab.triCdf.length]);
    put(`${pre}/face_patch`, tab.facePatch, [F]);
    let empty = 0;
    for (let p = 0; p < P; p++) if (tab.triCounts[p] === 0) empty++;
    lodMeta[lod] = { nPatches: P, emptyPatches: empty, objects: set.objects };
  }

  const gb = renderGBuffer(scene, width, height);
  const M = gb.nPixels;
  put(`${def.key}/pix/index`, gb.pixIndex, [M]);
  put(`${def.key}/pix/pos`, gb.pixPos, [M, 3]);
  put(`${def.key}/pix/normal`, gb.pixNormal, [M, 3]);
  put(`${def.key}/pix/geo_normal`, gb.pixGeoNormal, [M, 3]);
  put(`${def.key}/pix/object`, gb.pixObject, [M]);
  put(`${def.key}/pix/albedo`, gb.pixAlbedo, [M, 3]);

  scenesMeta[def.key] = {
    room: def.room,
    description: def.description,
    lods: lodMeta,
    nFaces: F,
    camera: {
      pos: [scene.built.cameraPos.x, scene.built.cameraPos.y, scene.built.cameraPos.z],
      target: [scene.built.cameraTarget.x, scene.built.cameraTarget.y, scene.built.cameraTarget.z],
      fovDeg: 48,
      width,
      height,
    },
    gbuffer: gb.coverage,
    objects: scene.built.objects.map((o) => ({ name: o.name, isEmitter: o.isEmitter })),
  };
  console.log(
    `[export] ${def.key.padEnd(22)} faces ${String(F).padStart(6)}  lods ${def.lods.map((l) => `${l}:${(lodMeta[l] as { nPatches: number }).nPatches}`).join(' ')}  pixels ${M}/${width * height} (emitter ${gb.coverage.emitter}, miss ${gb.coverage.miss})  ${(performance.now() - t0).toFixed(0)} ms`,
  );
}

const blob = new Uint8Array(cursor);
let off = 0;
for (const c of chunks) {
  blob.set(c, off);
  off += c.byteLength;
}
mkdirSync(outDir, { recursive: true });
writeFileSync(resolve(outDir, 'scene_bundle.bin'), blob);
writeFileSync(
  resolve(outDir, 'scene_bundle.json'),
  JSON.stringify({ format: 'RADIANT_REFERENCE_SCENE_BUNDLE_V1', byteLength: cursor, scenes: scenesMeta, arrays }, null, 1) + '\n',
);
console.log(`[export] wrote ${outDir}/scene_bundle.{json,bin} (${(cursor / 1e6).toFixed(2)} MB)`);
