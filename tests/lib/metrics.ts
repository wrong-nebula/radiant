/**
 * Image / irradiance accuracy metrics used by the verification suite.
 *
 * Tone mapping matches `computeTonemappedPSNR` in src/radiant/shMath.ts (and the Python O3 gate):
 * Reinhard x/(1+x) followed by gamma 1/2.2, so PSNR is display-referred with peak 1.0.
 */
import { tonemapReinhardSRGB } from '../../src/radiant/shMath.ts';

export function tonemapArray(x: ArrayLike<number>): Float32Array {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) out[i] = tonemapReinhardSRGB(x[i]);
  return out;
}

/** Tone-mapped PSNR (dB, peak 1) over all elements of two linear arrays; capped at 99 dB. */
export function psnrTonemapped(pred: ArrayLike<number>, ref: ArrayLike<number>): number {
  const n = Math.min(pred.length, ref.length);
  if (n === 0) return 0;
  let mse = 0;
  for (let i = 0; i < n; i++) {
    const d = tonemapReinhardSRGB(pred[i]) - tonemapReinhardSRGB(ref[i]);
    mse += d * d;
  }
  mse /= n;
  return mse <= 1e-12 ? 99 : 10 * Math.log10(1 / mse);
}

export function rmse(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s / Math.max(n, 1));
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let m = 0;
  for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

export function pearson(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.min(a.length, b.length);
  let sa = 0, sb = 0;
  for (let i = 0; i < n; i++) { sa += a[i]; sb += b[i]; }
  const ma = sa / n, mb = sb / n;
  let cov = 0, va = 0, vb = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - ma, db = b[i] - mb;
    cov += da * db; va += da * da; vb += db * db;
  }
  return cov / Math.sqrt(Math.max(va * vb, 1e-30));
}

/** Relative error of total linear energy: |sum(pred) - sum(ref)| / sum(ref). */
export function relEnergyError(pred: ArrayLike<number>, ref: ArrayLike<number>): number {
  let sp = 0, sr = 0;
  const n = Math.min(pred.length, ref.length);
  for (let i = 0; i < n; i++) { sp += pred[i]; sr += ref[i]; }
  return Math.abs(sp - sr) / Math.max(Math.abs(sr), 1e-12);
}

export interface MaskedImage {
  width: number;
  height: number;
  /** [H*W*3] display-referred values in [0, 1] (zero where invalid). */
  rgb: Float32Array;
  /** [H*W] 1 where the pixel carries a valid sample. */
  mask: Uint8Array;
}

/** Scatter sparse per-pixel linear RGB samples into a tone-mapped full-frame image + validity mask. */
export function scatterTonemapped(
  width: number,
  height: number,
  pixIndex: ArrayLike<number>,
  linearRGB: ArrayLike<number>,
): MaskedImage {
  const rgb = new Float32Array(width * height * 3);
  const mask = new Uint8Array(width * height);
  for (let k = 0; k < pixIndex.length; k++) {
    const p = pixIndex[k];
    mask[p] = 1;
    for (let c = 0; c < 3; c++) rgb[p * 3 + c] = tonemapReinhardSRGB(linearRGB[k * 3 + c]);
  }
  return { width, height, rgb, mask };
}

const SSIM_WINDOW = 11;
const SSIM_SIGMA = 1.5;
const SSIM_K1 = 0.01;
const SSIM_K2 = 0.03;

let gaussKernel: Float64Array | null = null;
function gauss1d(): Float64Array {
  if (gaussKernel) return gaussKernel;
  const k = new Float64Array(SSIM_WINDOW);
  const r = (SSIM_WINDOW - 1) / 2;
  let s = 0;
  for (let i = 0; i < SSIM_WINDOW; i++) {
    k[i] = Math.exp(-((i - r) * (i - r)) / (2 * SSIM_SIGMA * SSIM_SIGMA));
    s += k[i];
  }
  for (let i = 0; i < SSIM_WINDOW; i++) k[i] /= s;
  gaussKernel = k;
  return k;
}

/** Separable 11x11 Gaussian (sigma 1.5) filter, 'valid' region only; returns [(H-10)*(W-10)]. */
function gaussValid(src: Float64Array, width: number, height: number): Float64Array {
  const k = gauss1d();
  const ow = width - SSIM_WINDOW + 1;
  const oh = height - SSIM_WINDOW + 1;
  const tmp = new Float64Array(ow * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < ow; x++) {
      let s = 0;
      for (let i = 0; i < SSIM_WINDOW; i++) s += k[i] * src[y * width + x + i];
      tmp[y * ow + x] = s;
    }
  }
  const out = new Float64Array(ow * oh);
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      let s = 0;
      for (let i = 0; i < SSIM_WINDOW; i++) s += k[i] * tmp[(y + i) * ow + x];
      out[y * ow + x] = s;
    }
  }
  return out;
}

export interface SsimResult {
  /** Mean SSIM over RGB channels and over every window that lies entirely on valid pixels. */
  ssim: number;
  /** Fraction of windows that were fully valid (and therefore counted). */
  windowCoverage: number;
}

/**
 * Standard SSIM (Wang et al. 2004: 11x11 Gaussian window, sigma 1.5, K1 = 0.01, K2 = 0.03, L = 1),
 * averaged over the three colour channels. Windows touching masked-out pixels are excluded rather
 * than padded, so missing regions can never inflate the score.
 */
export function ssimMasked(a: MaskedImage, b: MaskedImage): SsimResult {
  if (a.width !== b.width || a.height !== b.height) throw new Error('SSIM image size mismatch');
  const { width, height } = a;
  const n = width * height;
  const ow = width - SSIM_WINDOW + 1;
  const oh = height - SSIM_WINDOW + 1;
  if (ow <= 0 || oh <= 0) throw new Error('Image smaller than the SSIM window');
  const c1 = SSIM_K1 * SSIM_K1;
  const c2 = SSIM_K2 * SSIM_K2;

  const m = new Float64Array(n);
  for (let i = 0; i < n; i++) m[i] = a.mask[i] && b.mask[i] ? 1 : 0;
  const mCov = gaussValid(m, width, height);

  let total = 0;
  let count = 0;
  const xa = new Float64Array(n), xb = new Float64Array(n), xaa = new Float64Array(n), xbb = new Float64Array(n), xab = new Float64Array(n);
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < n; i++) {
      const va = a.rgb[i * 3 + c];
      const vb = b.rgb[i * 3 + c];
      xa[i] = va; xb[i] = vb; xaa[i] = va * va; xbb[i] = vb * vb; xab[i] = va * vb;
    }
    const mua = gaussValid(xa, width, height);
    const mub = gaussValid(xb, width, height);
    const eaa = gaussValid(xaa, width, height);
    const ebb = gaussValid(xbb, width, height);
    const eab = gaussValid(xab, width, height);
    for (let i = 0; i < ow * oh; i++) {
      if (mCov[i] < 0.999999) continue;
      const va = Math.max(eaa[i] - mua[i] * mua[i], 0);
      const vb = Math.max(ebb[i] - mub[i] * mub[i], 0);
      const cov = eab[i] - mua[i] * mub[i];
      total += ((2 * mua[i] * mub[i] + c1) * (2 * cov + c2)) / ((mua[i] * mua[i] + mub[i] * mub[i] + c1) * (va + vb + c2));
      count++;
    }
  }
  return { ssim: count > 0 ? total / count : 0, windowCoverage: count / (3 * ow * oh) };
}

/** Tone-mapped PSNR over the pixels valid in both images. */
export function psnrMasked(a: MaskedImage, b: MaskedImage): number {
  let mse = 0;
  let cnt = 0;
  const n = a.width * a.height;
  for (let i = 0; i < n; i++) {
    if (!a.mask[i] || !b.mask[i]) continue;
    for (let c = 0; c < 3; c++) {
      const d = a.rgb[i * 3 + c] - b.rgb[i * 3 + c];
      mse += d * d;
      cnt++;
    }
  }
  if (cnt === 0) return 0;
  mse /= cnt;
  return mse <= 1e-12 ? 99 : 10 * Math.log10(1 / mse);
}
