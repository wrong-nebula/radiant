/**
 * Node-side loader for the exact FP32 CPU reference of the RADIANT transformer (`runRadiantCPU`).
 * Reads either weight binary straight from disk: `RDG8` (INT8 runtime) or `RDGI` (FP16 export).
 */
import { readFileSync } from 'node:fs';
import {
  type CPULayerOffsets,
  type CPUWeightLayout,
  combineBounceSH,
  runRadiantCPU,
  unpackRDG8ToCanonicalF32,
  unpackRDGIWeightsF32,
} from '../../src/radiant/cpuFallback.ts';
import type { RDGIHeader } from '../../src/radiant/RadiantComputeEngine.ts';
import { TOKEN_STRIDE } from '../../src/radiant/shMath.ts';

export interface CpuModel {
  path: string;
  magic: 'RDG8' | 'RDGI';
  header: RDGIHeader;
  weights: Float32Array;
  layout: CPUWeightLayout;
}

function toArrayBuffer(buf: Buffer): ArrayBuffer {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

export function loadCpuModel(path: string): CpuModel {
  const buffer = toArrayBuffer(readFileSync(path));
  const dv = new DataView(buffer);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic === 'RDG8') {
    const q8U32Len = dv.getUint32(24, true);
    const f32Len = dv.getUint32(28, true);
    const featFlags = dv.getUint32(36, true);
    const header: RDGIHeader = {
      version: dv.getUint32(4, true),
      dModel: dv.getUint32(8, true),
      nHeads: dv.getUint32(12, true),
      nLayers: dv.getUint32(16, true),
      dFF: dv.getUint32(20, true),
      nTensors: q8U32Len,
      flags: 8 | (featFlags << 8),
      posScale: dv.getFloat32(32, true),
      hasAreaPrior: (featFlags & 1) !== 0,
      isMultiBounce: (featFlags & 2) !== 0,
    };
    const { weights, layout } = unpackRDG8ToCanonicalF32(buffer, header, q8U32Len, f32Len);
    return { path, magic, header, weights, layout };
  }
  if (magic !== 'RDGI') throw new Error(`${path}: unknown weight magic "${magic}"`);
  const flags = dv.getUint32(28, true);
  const header: RDGIHeader = {
    version: dv.getUint32(4, true),
    dModel: dv.getUint32(8, true),
    nHeads: dv.getUint32(12, true),
    nLayers: dv.getUint32(16, true),
    dFF: dv.getUint32(20, true),
    nTensors: dv.getUint32(24, true),
    flags,
    posScale: dv.getFloat32(32, true),
    hasAreaPrior: (flags & 2) !== 0,
    isMultiBounce: (flags & 4) !== 0,
  };
  // Same tensor order as RadiantComputeEngine.loadWeightsFromBuffer (offsets in u32 = 2 x f16 units).
  const { dModel, nHeads, nLayers, dFF } = header;
  let elemOff = 0;
  const alloc = (count: number): number => {
    const off = elemOff >> 1;
    elemOff += count;
    return off;
  };
  const stem1W = alloc(dModel * 13), stem1B = alloc(dModel), stem2W = alloc(dModel * dModel), stem2B = alloc(dModel);
  const layers: CPULayerOffsets[] = [];
  for (let l = 0; l < nLayers; l++) {
    layers.push({
      norm1W: alloc(dModel),
      qSemW: alloc(nHeads * 19 * dModel), qSemB: alloc(nHeads * 19),
      kSemW: alloc(nHeads * 19 * dModel), kSemB: alloc(nHeads * 19),
      vInvW: alloc(nHeads * 26 * dModel), vInvB: alloc(nHeads * 26),
      geoQW: alloc(nHeads * 7 * dModel), geoQB: alloc(nHeads * 7),
      geoKW: alloc(nHeads * 7 * dModel), geoKB: alloc(nHeads * 7),
      wOW: alloc(dModel * dModel), wOB: alloc(dModel),
      norm2W: alloc(dModel),
      fc1W: alloc(dFF * dModel), fc1B: alloc(dFF),
      fc2W: alloc(dModel * dFF), fc2B: alloc(dModel),
    });
  }
  const head2OutDim = header.isMultiBounce ? 36 : 12;
  const finalNormW = alloc(dModel), head1W = alloc(dModel * dModel), head1B = alloc(dModel);
  const head2W = alloc(head2OutDim * dModel), head2B = alloc(head2OutDim);
  if (buffer.byteLength !== 64 + elemOff * 2) throw new Error(`${path}: RDGI size mismatch`);
  return {
    path,
    magic,
    header,
    weights: unpackRDGIWeightsF32(buffer),
    layout: { stem1W, stem1B, stem2W, stem2B, layers, finalNormW, head1W, head1B, head2W, head2B },
  };
}

/** Decoded per-bounce SH [N, 36] (or [N, 12] for single-head models) from the exact FP32 CPU path. */
export async function inferBouncesCpu(model: CpuModel, tokens: Float32Array): Promise<Float32Array> {
  const n = Math.floor(tokens.length / TOKEN_STRIDE);
  return runRadiantCPU(tokens, n, model.header, model.weights, model.layout);
}

/** Combined [N, 12] SH for a bounce count in [1, 3]. */
export function combineBounces(model: CpuModel, bounces36: Float32Array, bounceCount: number): Float32Array {
  const n = Math.floor(bounces36.length / (model.header.isMultiBounce ? 36 : 12));
  return combineBounceSH(bounces36, n, bounceCount, Boolean(model.header.isMultiBounce));
}
