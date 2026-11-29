/**
 * Access to the path-traced demo-scene references (data/demo_references.npz, traced on Colab with the
 * training tracer) plus the locally re-rendered camera G-buffers they are indexed against.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { type GBuffer, REFERENCE_SCENES, buildReferenceScene, renderGBuffer } from '../reference/sceneExport.ts';
import { inferBouncesCpu, type CpuModel } from './cpuModel.ts';
import type { PatchRange } from './giShading.ts';
import { NpzFile } from './npz.ts';
import { sha256File } from './oracle.ts';
import { CACHE_DIR, DEMO_REFERENCES_NPZ, repoPath } from './paths.ts';

export interface PatchReference {
  key: string;
  lod: string;
  nPatches: number;
  tokens: Float32Array; // [P, 21]
  patchObject: Int32Array; // [P]
  refSh36: Float32Array; // [P, 36] per-bounce Order-1 SH (b1 | b2 | b3)
  ranges: PatchRange[]; // per object
  formFactors: Float32Array | null; // [P, P]
  ffLost: Float32Array | null; // [P, 2] (escaped, back-face absorbed)
}

export interface PixelReference {
  key: string;
  width: number;
  height: number;
  index: Int32Array; // [M]
  i0Bounces: Float32Array; // [M, 9] per-bounce indirect irradiance RGB
  gbufferSha256: string;
}

interface ReferenceReport {
  bundle_sha256: string;
  device: string;
  rays_per_patch_total: number;
  rays_per_pixel_total: number;
  rays_per_patch_form_factor: number;
  o1_physics_gate_rerun: { passed: boolean } & Record<string, unknown>;
  scenes: Record<
    string,
    {
      description: string;
      lods: Record<string, Record<string, number>>;
      pixels: { n_pixels: number; width: number; height: number; gbuffer_sha256: string; half_vs_half_i0_psnr_db: number };
    }
  >;
}

let npz: NpzFile | null = null;
let report: ReferenceReport | null = null;

export function referenceNpz(): NpzFile {
  if (!npz) npz = new NpzFile(DEMO_REFERENCES_NPZ);
  return npz;
}

export function referenceReport(): ReferenceReport {
  if (!report) report = JSON.parse(readFileSync(repoPath('artifacts', 'demo_reference_report.json'), 'utf8')) as ReferenceReport;
  return report;
}

export function referenceSceneKeys(): string[] {
  return REFERENCE_SCENES.map((s) => s.key);
}

export function referenceLods(key: string): string[] {
  const def = REFERENCE_SCENES.find((s) => s.key === key);
  if (!def) throw new Error(`Unknown reference scene ${key}`);
  return def.lods.slice();
}

export function rangesFromPatchObject(patchObject: Int32Array): PatchRange[] {
  const ranges: PatchRange[] = [];
  for (let p = 0; p < patchObject.length; p++) {
    const o = patchObject[p];
    while (ranges.length <= o) ranges.push({ patchStart: p, patchCount: 0 });
    if (ranges[o].patchCount === 0) ranges[o].patchStart = p;
    ranges[o].patchCount++;
  }
  return ranges;
}

export function loadPatchReference(key: string, lod: string): PatchReference {
  const z = referenceNpz();
  const pre = `${key}/lod/${lod}`;
  const tokens = z.f32(`${pre}/tokens`);
  const patchObject = z.i32(`${pre}/patch_object`);
  return {
    key,
    lod,
    nPatches: patchObject.length,
    tokens,
    patchObject,
    refSh36: z.f32(`${pre}/ref_sh36`),
    ranges: rangesFromPatchObject(patchObject),
    formFactors: z.has(`${pre}/form_factors`) ? z.f32(`${pre}/form_factors`) : null,
    ffLost: z.has(`${pre}/ff_lost`) ? z.f32(`${pre}/ff_lost`) : null,
  };
}

export function loadPixelReference(key: string): PixelReference {
  const z = referenceNpz();
  const meta = referenceReport().scenes[key].pixels;
  return {
    key,
    width: meta.width,
    height: meta.height,
    index: z.i32(`${key}/pix/index`),
    i0Bounces: z.f32(`${key}/pix/i0_bounces`),
    gbufferSha256: meta.gbuffer_sha256,
  };
}

function gbufferHash(gb: GBuffer): string {
  const h = createHash('sha256');
  for (const a of [gb.pixIndex, gb.pixPos, gb.pixNormal, gb.pixObject]) {
    h.update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
  }
  return h.digest('hex');
}

/**
 * Camera G-buffer for a reference scene (re-rendered locally; cached under .cache/). The hash of
 * (pixel index, position, shading normal, object id) must equal the one recorded when the per-pixel
 * references were traced, which guarantees both sides describe exactly the same surface points.
 */
export function loadGBuffer(key: string): GBuffer {
  const px = referenceReport().scenes[key].pixels;
  const dir = `${CACHE_DIR}/gbuffer`;
  const file = `${dir}/${key}_${px.width}x${px.height}_${px.gbuffer_sha256.slice(0, 16)}.json`;
  if (existsSync(file)) {
    const j = JSON.parse(readFileSync(file, 'utf8')) as { w: number; h: number; index: number[]; pos: string; normal: string; geo: string; object: number[]; albedo: string };
    const f32 = (b64: string): Float32Array => {
      const buf = Buffer.from(b64, 'base64');
      return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    };
    const gb: GBuffer = {
      width: j.w,
      height: j.h,
      nPixels: j.index.length,
      pixIndex: Int32Array.from(j.index),
      pixPos: f32(j.pos),
      pixNormal: f32(j.normal),
      pixGeoNormal: f32(j.geo),
      pixObject: Int32Array.from(j.object),
      pixAlbedo: f32(j.albedo),
      coverage: { hit: j.index.length, emitter: 0, miss: 0 },
    };
    if (gbufferHash(gb) === px.gbuffer_sha256) return gb;
  }
  const def = REFERENCE_SCENES.find((s) => s.key === key);
  if (!def) throw new Error(`Unknown reference scene ${key}`);
  const gb = renderGBuffer(buildReferenceScene(def), px.width, px.height);
  const hash = gbufferHash(gb);
  if (hash !== px.gbuffer_sha256) {
    throw new Error(`G-buffer for "${key}" does not match the one the references were traced against (${hash} != ${px.gbuffer_sha256})`);
  }
  mkdirSync(dir, { recursive: true });
  const b64 = (a: Float32Array): string => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
  writeFileSync(
    file,
    JSON.stringify({ w: gb.width, h: gb.height, index: Array.from(gb.pixIndex), pos: b64(gb.pixPos), normal: b64(gb.pixNormal), geo: b64(gb.pixGeoNormal), object: Array.from(gb.pixObject), albedo: b64(gb.pixAlbedo) }),
  );
  return gb;
}

/** Sum the first `bounces` per-bounce blocks of a [N, 36] array into [N, 12]. */
export function sumBounces(sh36: Float32Array, bounces: number): Float32Array {
  const n = Math.floor(sh36.length / 36);
  const out = new Float32Array(n * 12);
  for (let i = 0; i < n; i++) {
    for (let b = 0; b < bounces; b++) {
      for (let k = 0; k < 12; k++) out[i * 12 + k] += sh36[i * 36 + b * 12 + k];
    }
  }
  return out;
}

/** Extract I0 RGB ([N, 3]) from a [N, 12] SH array. */
export function i0Of(sh12: Float32Array): Float32Array {
  const n = Math.floor(sh12.length / 12);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[i * 3 + c] = sh12[i * 12 + c];
  return out;
}

/** Sum the first `bounces` RGB triples of a [M, 9] per-bounce pixel array into [M, 3]. */
export function sumPixelBounces(i0b: Float32Array, bounces: number): Float32Array {
  const m = Math.floor(i0b.length / 9);
  const out = new Float32Array(m * 3);
  for (let i = 0; i < m; i++) for (let b = 0; b < bounces; b++) for (let c = 0; c < 3; c++) out[i * 3 + c] += i0b[i * 9 + b * 3 + c];
  return out;
}

/**
 * CPU-reference network prediction ([N, 36]) with an on-disk cache keyed by weights + tokens, so the
 * suite only pays the ~2 s/scene FP32 forward pass once per weight file.
 */
export async function cachedPrediction(model: CpuModel, tokens: Float32Array, tag: string): Promise<Float32Array> {
  const weightsSha = sha256File(model.path);
  const h = createHash('sha256');
  h.update(weightsSha);
  h.update(new Uint8Array(tokens.buffer, tokens.byteOffset, tokens.byteLength));
  const key = h.digest('hex').slice(0, 24);
  const dir = `${CACHE_DIR}/predictions`;
  const file = `${dir}/${tag.replace(/[^a-z0-9_]+/gi, '_')}_${key}.f32`;
  const expected = (tokens.length / 21) * (model.header.isMultiBounce ? 36 : 12) * 4;
  if (existsSync(file)) {
    const buf = readFileSync(file);
    if (buf.byteLength === expected) return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  }
  const pred = await inferBouncesCpu(model, tokens);
  mkdirSync(dir, { recursive: true });
  writeFileSync(file, new Uint8Array(pred.buffer, pred.byteOffset, pred.byteLength));
  return pred;
}
