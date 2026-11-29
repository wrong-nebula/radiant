/**
 * Reference (CPU, float64) evaluation of the diffuse part of the `radiantGINode.ts` TSL node:
 * bilateral normal-gated patch-to-surface interpolation of the Order-1 SH indirect irradiance.
 *
 * This is a line-by-line port of `evalBilateralSH()` (the `diffIrr` output), used to turn per-patch
 * SH into per-pixel irradiance images for image-space accuracy tests. Any change to the weights or
 * to the blend must be made in both files.
 */
import { SH_STRIDE, TOKEN_STRIDE } from '../../src/radiant/shMath.ts';

export interface PatchRange {
  patchStart: number;
  patchCount: number;
}

/** Rec. 709 luminance weights (same vector as `lumaW` in the node). */
const LUMA = [0.2126, 0.7152, 0.0722];
/** Weighted mean normal alignment below / above which the outlier-safe blend is off / fully on. */
const BLEND_FACING_LO = 0.7;
const BLEND_FACING_HI = 0.95;

function smoothstep(e0: number, e1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * @param tokens   [N, 21] world tokens
 * @param shLocal  [N, 12] local Order-1 SH (I0, I1_T, I1_B, I1_N) x RGB
 * @param ranges   per-object patch ranges (index = object id)
 * @param pixPos   [M, 3] world positions, @param pixNormal [M, 3] shading normals, @param pixObject [M]
 * @returns        [M, 3] diffuse indirect irradiance (same units as I0)
 */
export function shadeDiffuseIrradiance(
  tokens: Float32Array,
  shLocal: Float32Array,
  ranges: PatchRange[],
  pixPos: Float32Array,
  pixNormal: Float32Array,
  pixObject: Int32Array,
): Float32Array {
  const nTokens = Math.floor(tokens.length / TOKEN_STRIDE);
  // World-space packing identical to RadiantComputeEngine.uploadWorldSHToTSL / WGSL_PACK_WORLD_SH.
  const world = new Float64Array(nTokens * 9);
  for (let i = 0; i < nTokens; i++) {
    const tb = i * TOKEN_STRIDE;
    const sb = i * SH_STRIDE;
    for (let c = 0; c < 3; c++) {
      const it = shLocal[sb + 3 + c], ib = shLocal[sb + 6 + c], inn = shLocal[sb + 9 + c];
      world[i * 9 + c * 3 + 0] = it * tokens[tb + 3] + ib * tokens[tb + 6] + inn * tokens[tb + 9];
      world[i * 9 + c * 3 + 1] = it * tokens[tb + 4] + ib * tokens[tb + 7] + inn * tokens[tb + 10];
      world[i * 9 + c * 3 + 2] = it * tokens[tb + 5] + ib * tokens[tb + 8] + inn * tokens[tb + 11];
    }
  }

  const M = pixObject.length;
  const out = new Float32Array(M * 3);
  for (let k = 0; k < M; k++) {
    const r = ranges[pixObject[k]];
    const wx = pixPos[k * 3], wy = pixPos[k * 3 + 1], wz = pixPos[k * 3 + 2];
    let nx = pixNormal[k * 3], ny = pixNormal[k * 3 + 1], nz = pixNormal[k * 3 + 2];
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    let ar = 0, ag = 0, ab = 0, aw = 0, aRootY = 0, aFacing = 0;
    for (let j = 0; j < r.patchCount; j++) {
      const p = r.patchStart + j;
      const tb = p * TOKEN_STRIDE;
      const sb = p * SH_STRIDE;
      const area = Math.max(tokens[tb + 12], 1e-4);
      const pRad = Math.max(Math.sqrt(area / Math.PI), 0.16);
      const pnx = tokens[tb + 9], pny = tokens[tb + 10], pnz = tokens[tb + 11];
      const dx = wx - tokens[tb], dy = wy - tokens[tb + 1], dz = wz - tokens[tb + 2];
      const dist2 = dx * dx + dy * dy + dz * dz;
      const sigma2 = pRad * pRad * 3.0 + 0.06;
      const planeDist = dx * pnx + dy * pny + dz * pnz;
      const wSpatial = Math.exp(-(dist2 / sigma2 + (planeDist * planeDist) / 0.14));
      const ndot = Math.max(nx * pnx + ny * pny + nz * pnz, 0);
      const wNorm = ndot * ndot * Math.sqrt(ndot) + smoothstep(0.02, 0.35, ndot) * 0.025;
      const w = wSpatial * wNorm + 1e-7;
      const twoMinusC = 2.0 - Math.min(1, Math.max(0, ndot));
      let irrY = 0;
      for (let c = 0; c < 3; c++) {
        const i0 = shLocal[sb + c];
        const inC = shLocal[sb + 9 + c];
        const proj = world[p * 9 + c * 3] * nx + world[p * 9 + c * 3 + 1] * ny + world[p * 9 + c * 3 + 2] * nz;
        const irr = Math.max(i0 * twoMinusC + (proj - inC) * 1.5, 0);
        if (c === 0) ar += irr * w;
        else if (c === 1) ag += irr * w;
        else ab += irr * w;
        irrY += irr * LUMA[c];
      }
      // Outlier-safe blend, part 1: fourth-root of the patch luminance and the normal alignment.
      aRootY += Math.sqrt(Math.sqrt(irrY)) * w;
      aFacing += ndot * w;
      aw += w;
    }
    const inv = 1 / Math.max(aw, 1e-6);
    // Outlier-safe blend, part 2: scale the weighted mean so that its luminance equals the weighted
    // fourth-root mean of the patch luminances (never above the plain mean). Applied in full where
    // the contributing patches face the same way as the pixel, not at all where none does.
    const rootY = aRootY * inv;
    const rootY2 = rootY * rootY;
    const meanY = (ar * LUMA[0] + ag * LUMA[1] + ab * LUMA[2]) * inv;
    const facing = smoothstep(BLEND_FACING_LO, BLEND_FACING_HI, aFacing * inv);
    const gain = 1 + (Math.min((rootY2 * rootY2) / Math.max(meanY, 1e-8), 1) - 1) * facing;
    out[k * 3] = ar * inv * gain;
    out[k * 3 + 1] = ag * inv * gain;
    out[k * 3 + 2] = ab * inv * gain;
  }
  return out;
}
