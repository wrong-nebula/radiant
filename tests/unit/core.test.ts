/**
 * Fast unit tests of the building blocks the verification suite and the v4 kernels rely on.
 */
import { describe, expect, it } from 'vitest';
import { chooseGemmShape } from '../../src/radiant/forwardV4.ts';
import { f16BitsToF32, f32ToF16Bits, roundToF16 } from '../../src/radiant/half.ts';
import { QKV_ROWS_PER_HEAD_V4, WGSL_BUILD_QKV_V4, WGSL_PREP_V4, WGSL_RMS_NORM_V4, buildAttentionV4WGSL, buildGemmV4WGSL, gemmKernelKey } from '../../src/radiant/kernelsV4.ts';
import { buildFrisvadBasis, computeTonemappedPSNR, tonemapReinhardSRGB } from '../../src/radiant/shMath.ts';
import { DEMO_ROOM_KEYS, tokenizeDemoRoom } from '../../src/viewer/sceneTokens.ts';
import { REFERENCE_SCENES, buildReferenceScene, tokenizeReferenceScene } from '../reference/sceneExport.ts';
import { shadeDiffuseIrradiance } from '../lib/giShading.ts';
import { type MaskedImage, psnrMasked, psnrTonemapped, ssimMasked } from '../lib/metrics.ts';
import { ORACLE_INPUTS, checkOracle } from '../lib/oracle.ts';
import { loadPatchReference } from '../lib/references.ts';

describe('half-float conversion', () => {
  it('round-trips every finite binary16 bit pattern', () => {
    for (let h = 0; h < 65536; h++) {
      const e = (h >> 10) & 0x1f;
      if (e === 31) continue; // inf / NaN
      const back = f32ToF16Bits(f16BitsToF32(h));
      if (h === 0x8000) expect(back === 0x8000 || back === 0).toBe(true);
      else expect(back).toBe(h);
    }
  });

  it('rounds to nearest-even and saturates', () => {
    expect(roundToF16(1.0)).toBe(1.0);
    expect(roundToF16(65504)).toBe(65504);
    expect(roundToF16(1e9)).toBe(Infinity);
    expect(roundToF16(-1e9)).toBe(-Infinity);
    expect(roundToF16(1e-12)).toBe(0);
    // Halfway between 1 and 1 + 2^-10 rounds to the even mantissa (1.0); just above rounds up.
    expect(roundToF16(1 + 2 ** -11)).toBe(1.0);
    expect(roundToF16(1 + 2 ** -11 + 2 ** -20)).toBe(1 + 2 ** -10);
    expect(roundToF16(1 + 3 * 2 ** -11)).toBe(1 + 2 ** -9);
    let maxRel = 0;
    let seed = 12345;
    for (let i = 0; i < 20000; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const v = (seed / 4294967296 - 0.5) * 200;
      if (Math.abs(v) < 1e-3) continue;
      maxRel = Math.max(maxRel, Math.abs(roundToF16(v) - Math.fround(v)) / Math.abs(v));
    }
    expect(maxRel).toBeLessThanOrEqual(2 ** -11 + 1e-9);
  });
});

describe('metrics', () => {
  const img = (w: number, h: number, f: (x: number, y: number, c: number) => number): MaskedImage => {
    const rgb = new Float32Array(w * h * 3);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) rgb[(y * w + x) * 3 + c] = f(x, y, c);
    return { width: w, height: h, rgb, mask: new Uint8Array(w * h).fill(1) };
  };

  it('SSIM is 1 for identical images and matches the closed form for constant images', () => {
    const a = img(48, 40, (x, y, c) => 0.5 + 0.3 * Math.sin(0.3 * x + 0.2 * y + c));
    expect(ssimMasked(a, a).ssim).toBeCloseTo(1, 12);
    const c1 = 0.01 * 0.01;
    const p = img(32, 32, () => 0.4);
    const q = img(32, 32, () => 0.6);
    // Zero variance: SSIM reduces to the luminance term (2 mu_a mu_b + C1) / (mu_a^2 + mu_b^2 + C1).
    expect(ssimMasked(p, q).ssim).toBeCloseTo((2 * 0.4 * 0.6 + c1) / (0.16 + 0.36 + c1), 6);
  });

  it('SSIM drops with structural noise and ignores masked-out regions', () => {
    const a = img(64, 48, (x, y) => 0.5 + 0.25 * Math.sin(0.25 * x) * Math.cos(0.2 * y));
    let s = 7;
    const noisy = img(64, 48, (x, y) => {
      s = (s * 1103515245 + 12345) >>> 0;
      return Math.min(1, Math.max(0, 0.5 + 0.25 * Math.sin(0.25 * x) * Math.cos(0.2 * y) + ((s / 4294967296) - 0.5) * 0.2));
    });
    const r = ssimMasked(a, noisy);
    expect(r.ssim).toBeLessThan(0.95);
    expect(r.ssim).toBeGreaterThan(0.2);
    // Corrupt a block in one image but mask it out in both: the score must be unaffected.
    const b = img(64, 48, (x, y) => (x >= 40 && y >= 30 ? 1 : 0.5 + 0.25 * Math.sin(0.25 * x) * Math.cos(0.2 * y)));
    for (let y = 30; y < 48; y++) for (let x = 40; x < 64; x++) {
      a.mask[y * 64 + x] = 0;
      b.mask[y * 64 + x] = 0;
    }
    const m = ssimMasked(a, b);
    expect(m.ssim).toBeCloseTo(1, 9);
    expect(m.windowCoverage).toBeLessThan(1);
    expect(psnrMasked(a, b)).toBe(99);
  });

  it('tone-mapped PSNR agrees with the runtime helper', () => {
    const p = new Float32Array(120);
    const g = new Float32Array(120);
    for (let i = 0; i < 120; i++) {
      p[i] = 0.02 * i;
      g[i] = 0.02 * i + 0.05 * Math.sin(i);
    }
    const i0 = (a: Float32Array): number[] => {
      const out: number[] = [];
      for (let t = 0; t < 10; t++) out.push(a[t * 12], a[t * 12 + 1], a[t * 12 + 2]);
      return out;
    };
    expect(psnrTonemapped(i0(p), i0(g))).toBeCloseTo(computeTonemappedPSNR(p, g), 9);
    expect(tonemapReinhardSRGB(0)).toBe(0);
    expect(tonemapReinhardSRGB(1)).toBeCloseTo(0.5 ** (1 / 2.2), 12);
  });
});

describe('shading port (radiantGINode diffuse irradiance)', () => {
  it('returns I0 for any shading normal under uniform (white-furnace) illumination', () => {
    // 8 coplanar patches with identical SH: I0 = c, I1 = (0, 0, 2/3 c) in the local frame.
    const n = 8;
    const tokens = new Float32Array(n * 21);
    const sh = new Float32Array(n * 12);
    const c = [0.7, 0.4, 0.2];
    for (let i = 0; i < n; i++) {
      const b = buildFrisvadBasis(0, 1, 0);
      tokens.set([i * 0.5, 0, 0, b.tx, b.ty, b.tz, b.bx, b.by, b.bz, b.nx, b.ny, b.nz, 0.25, 0.5, 0.5, 0.5, 0.8, 0, 0, 0, 0], i * 21);
      for (let k = 0; k < 3; k++) {
        sh[i * 12 + k] = c[k];
        sh[i * 12 + 9 + k] = (2 / 3) * c[k];
      }
    }
    const pos = new Float32Array([1.3, 0, 0.1, 2.0, 0.05, -0.2]);
    const nrm = new Float32Array([0, 1, 0, 0.5, 0.8, 0.33]);
    const out = shadeDiffuseIrradiance(tokens, sh, [{ patchStart: 0, patchCount: n }], pos, nrm, new Int32Array([0, 0]));
    for (let p = 0; p < 2; p++) for (let k = 0; k < 3; k++) expect(out[p * 3 + k]).toBeCloseTo(c[k], 5);
  });

  it('blends two unequal patches with the fourth-root mean where they face the pixel, the plain mean where they do not', () => {
    // Two coplanar patches with uniform-hemisphere SH of 1 and 16; the pixel sits exactly between them.
    const tokens = new Float32Array(2 * 21);
    const sh = new Float32Array(2 * 12);
    const b = buildFrisvadBasis(0, 1, 0);
    [1, 16].forEach((v, i) => {
      tokens.set([i === 0 ? -0.5 : 0.5, 0, 0, b.tx, b.ty, b.tz, b.bx, b.by, b.bz, b.nx, b.ny, b.nz, 0.25, 0.5, 0.5, 0.5, 0.8, 0, 0, 0, 0], i * 21);
      for (let k = 0; k < 3; k++) {
        sh[i * 12 + k] = v;
        sh[i * 12 + 9 + k] = (2 / 3) * v;
      }
    });
    const pos = new Float32Array([0, 0, 0, 0, 0, 0]);
    const nrm = new Float32Array([0, 1, 0, 0, 0.5, Math.sqrt(0.75)]); // facing the patches; 60 degrees off
    const out = shadeDiffuseIrradiance(tokens, sh, [{ patchStart: 0, patchCount: 2 }], pos, nrm, new Int32Array([0, 0]));
    for (let k = 0; k < 3; k++) {
      expect(out[k]).toBeCloseTo(((1 + 2) / 2) ** 4, 4); // ((1^(1/4) + 16^(1/4)) / 2)^4 = 5.0625
      expect(out[3 + k]).toBeCloseTo((1 + 16) / 2, 4);
    }
  });
});

describe('demo-scene tokenization', () => {
  it('produces the documented token counts', () => {
    expect(tokenizeDemoRoom('cornell', 'auto').nTokens).toBe(240);
    expect(tokenizeDemoRoom('cornell', 'fixed32').nTokens).toBe(352);
    for (const key of DEMO_ROOM_KEYS) {
      const set = tokenizeDemoRoom(key, 'auto');
      expect(set.tokens.length).toBe(set.nTokens * 21);
      for (let i = 0; i < set.tokens.length; i++) expect(Number.isFinite(set.tokens[i])).toBe(true);
    }
  });

  it('is deterministic and identical to the tokens the references were traced for', () => {
    expect(checkOracle(ORACLE_INPUTS).errors).toEqual([]);
    for (const def of REFERENCE_SCENES) {
      const scene = buildReferenceScene(def);
      for (const lod of def.lods) {
        const fresh = tokenizeReferenceScene(scene, lod).tokens;
        const stored = loadPatchReference(def.key, lod).tokens;
        expect(fresh.length, `${def.key}:${lod}`).toBe(stored.length);
        let maxDiff = 0;
        for (let i = 0; i < fresh.length; i++) maxDiff = Math.max(maxDiff, Math.abs(fresh[i] - stored[i]));
        expect(maxDiff, `${def.key}:${lod} token drift vs references`).toBe(0);
      }
    }
  });
});

describe('v4 kernel generators', () => {
  it('emit one WGSL module per thread shape', () => {
    for (const C of [1, 2, 4, 8] as const) {
      for (const outF16 of [false, true]) {
        const code = buildGemmV4WGSL({ C, wgX: 8, wgY: 8, outF16 });
        expect(code).toContain('enable f16;');
        expect(code).toContain(`@workgroup_size(8, 8)`);
        expect((code.match(/\+= m \* X\[/g) ?? []).length).toBe(C);
        expect(code).toContain(outF16 ? 'array<vec4<f16>>;' : 'var<storage, read_write> Y: array<vec4<f32>>;');
      }
    }
    expect(gemmKernelKey({ C: 4, wgX: 8, wgY: 4, outF16: true })).toBe('c4_wg8x4_f16');
    for (const s of [1, 2, 4] as const) {
      const attn = buildAttentionV4WGSL(1, 32, s);
      expect(attn).toContain('@workgroup_size(32, 1)');
      expect(attn.includes('workgroupBarrier')).toBe(s > 1);
    }
    expect(() => buildAttentionV4WGSL(1, 30, 4)).toThrow();
    for (const src of [WGSL_BUILD_QKV_V4, WGSL_PREP_V4, WGSL_RMS_NORM_V4]) expect(src).toContain('enable f16;');
    expect(QKV_ROWS_PER_HEAD_V4 % 4).toBe(0);
  });

  it('chooses thread shapes within the supported set', () => {
    for (const n of [1, 16, 64, 132, 240, 320, 592, 2048]) {
      for (const [K, O] of [[32, 256], [256, 256], [256, 640], [256, 1024], [1024, 256], [256, 36]]) {
        const s = chooseGemmShape(K, O, n);
        expect([1, 2, 4, 8]).toContain(s.C);
        expect([4, 8]).toContain(s.wgY);
      }
    }
  });
});
