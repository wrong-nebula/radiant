/**
 * Discrete light-transport operator analysis for a patch-tokenized scene.
 *
 * With F[i][j] the (path-traced) probability that a cosine-weighted ray leaving patch i lands on
 * patch j and rho_j the albedo, one bounce maps a patch radiance field b to  T b,  T = F diag(rho).
 * Multi-bounce indirect light is the Neumann series  sum_k T^k (F rho D);  it converges iff the
 * spectral radius rho(T) < 1. For non-negative T and any positive vector v the Collatz-Wielandt
 * quotients bracket it rigorously:  min_i (Tv)_i / v_i  <=  rho(T)  <=  max_i (Tv)_i / v_i.
 */
import { TOKEN_STRIDE } from '../../src/radiant/shMath.ts';

export interface ChannelSpectrum {
  /** max_i sum_j F_ij rho_j : induced infinity norm of T (a rigorous upper bound on rho(T)). */
  infNorm: number;
  /** Collatz-Wielandt upper bound after power iteration (rigorous, tight). */
  spectralRadiusUpper: number;
  /** Rayleigh-type estimate ||T v|| / ||v|| at the final iterate. */
  spectralRadiusEstimate: number;
  /** Area-weighted energies of the radiosity-model bounces b_1.. (flux / pi). */
  bounceEnergy: number[];
  /** Energy of the infinite Neumann sum (all bounces >= 1). */
  infiniteEnergy: number;
  /** Fraction of the infinite-bounce energy captured by bounces 1..3. */
  threeBounceCapture: number;
}

export interface TransportAnalysis {
  nPatches: number;
  rowSumMin: number;
  rowSumMax: number;
  meanEscape: number;
  meanBackface: number;
  emitterPower: number[]; // sum_e A_e Le_e per channel (flux / pi)
  maxAlbedo: number[];
  channels: ChannelSpectrum[];
  /** Radiosity-model per-bounce I0 fields [3 bounces][P][3], for cross-checks against path tracing. */
  radiosityBounces: Float64Array[];
}

export function tokenAreas(tokens: Float32Array): Float64Array {
  const n = Math.floor(tokens.length / TOKEN_STRIDE);
  const a = new Float64Array(n);
  for (let i = 0; i < n; i++) a[i] = Math.max(tokens[i * TOKEN_STRIDE + 12], 0);
  return a;
}

/** Area-weighted energy sum_i A_i x_i[c] of a [P, stride] field (channel c at offset `off + c`). */
export function areaEnergy(field: ArrayLike<number>, stride: number, off: number, areas: Float64Array): [number, number, number] {
  const e: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < areas.length; i++) {
    for (let c = 0; c < 3; c++) e[c] += areas[i] * field[i * stride + off + c];
  }
  return e;
}

export function analyzeTransport(tokens: Float32Array, F: Float32Array, lost: Float32Array, powerIters = 400, seriesTerms = 200): TransportAnalysis {
  const P = Math.floor(tokens.length / TOKEN_STRIDE);
  if (F.length !== P * P) throw new Error(`form-factor matrix is ${F.length}, expected ${P}x${P}`);
  const areas = tokenAreas(tokens);
  let rowSumMin = Infinity, rowSumMax = -Infinity, esc = 0, back = 0;
  for (let i = 0; i < P; i++) {
    let s = lost[i * 2] + lost[i * 2 + 1];
    for (let j = 0; j < P; j++) s += F[i * P + j];
    rowSumMin = Math.min(rowSumMin, s);
    rowSumMax = Math.max(rowSumMax, s);
    esc += lost[i * 2];
    back += lost[i * 2 + 1];
  }

  const channels: ChannelSpectrum[] = [];
  const emitterPower: number[] = [];
  const maxAlbedo: number[] = [];
  const radiosityBounces = [new Float64Array(P * 3), new Float64Array(P * 3), new Float64Array(P * 3)];
  const mulF = (x: Float64Array, out: Float64Array): void => {
    for (let i = 0; i < P; i++) {
      let s = 0;
      const row = i * P;
      for (let j = 0; j < P; j++) s += F[row + j] * x[j];
      out[i] = s;
    }
  };

  for (let c = 0; c < 3; c++) {
    const rho = new Float64Array(P);
    const le = new Float64Array(P);
    let pe = 0, rmax = 0;
    for (let j = 0; j < P; j++) {
      rho[j] = Math.min(1, Math.max(0, tokens[j * TOKEN_STRIDE + 13 + c]));
      le[j] = Math.max(0, tokens[j * TOKEN_STRIDE + 18 + c]);
      pe += areas[j] * le[j];
      rmax = Math.max(rmax, rho[j]);
    }
    emitterPower.push(pe);
    maxAlbedo.push(rmax);

    let infNorm = 0;
    for (let i = 0; i < P; i++) {
      let s = 0;
      for (let j = 0; j < P; j++) s += F[i * P + j] * rho[j];
      infNorm = Math.max(infNorm, s);
    }

    // Power iteration on T = F diag(rho) from the all-ones vector.
    let v = new Float64Array(P).fill(1);
    let tv = new Float64Array(P);
    const tmp = new Float64Array(P);
    let est = 0;
    for (let it = 0; it < powerIters; it++) {
      for (let j = 0; j < P; j++) tmp[j] = rho[j] * v[j];
      mulF(tmp, tv);
      let nv = 0, ntv = 0;
      for (let i = 0; i < P; i++) { nv += v[i] * v[i]; ntv += tv[i] * tv[i]; }
      est = Math.sqrt(ntv / Math.max(nv, 1e-300));
      const inv = 1 / Math.max(Math.sqrt(ntv), 1e-300);
      for (let i = 0; i < P; i++) v[i] = tv[i] * inv;
    }
    // Collatz-Wielandt upper bound needs a strictly positive vector: blend in a small uniform floor.
    let vmax = 0;
    for (let i = 0; i < P; i++) vmax = Math.max(vmax, v[i]);
    const w = new Float64Array(P);
    for (let i = 0; i < P; i++) w[i] = v[i] + 1e-3 * vmax;
    for (let j = 0; j < P; j++) tmp[j] = rho[j] * w[j];
    mulF(tmp, tv);
    let upper = 0;
    for (let i = 0; i < P; i++) upper = Math.max(upper, tv[i] / w[i]);

    // Radiosity-model Neumann series: D = F Le (direct, excluded), b_1 = F (rho D), b_{k+1} = F (rho b_k).
    const d = new Float64Array(P);
    mulF(le, d);
    let cur = new Float64Array(P);
    for (let j = 0; j < P; j++) tmp[j] = rho[j] * d[j];
    mulF(tmp, cur);
    const bounceEnergy: number[] = [];
    let infinite = 0;
    for (let k = 0; k < seriesTerms; k++) {
      let e = 0;
      for (let i = 0; i < P; i++) e += areas[i] * cur[i];
      if (k < 8) bounceEnergy.push(e);
      infinite += e;
      if (k < 3) for (let i = 0; i < P; i++) radiosityBounces[k][i * 3 + c] = cur[i];
      const next = new Float64Array(P);
      for (let j = 0; j < P; j++) tmp[j] = rho[j] * cur[j];
      mulF(tmp, next);
      cur = next;
    }
    channels.push({
      infNorm,
      spectralRadiusUpper: upper,
      spectralRadiusEstimate: est,
      bounceEnergy,
      infiniteEnergy: infinite,
      threeBounceCapture: (bounceEnergy[0] + bounceEnergy[1] + bounceEnergy[2]) / Math.max(infinite, 1e-300),
    });
  }
  return {
    nPatches: P,
    rowSumMin,
    rowSumMax,
    meanEscape: esc / P,
    meanBackface: back / P,
    emitterPower,
    maxAlbedo,
    channels,
    radiosityBounces,
  };
}

/** Reflected flux bound R_k[c] = sum_j rho_j,c A_j I0_j^{(k)}[c]: energy available to the next bounce. */
export function reflectedFlux(tokens: Float32Array, field: ArrayLike<number>, stride: number, off: number): [number, number, number] {
  const n = Math.floor(tokens.length / TOKEN_STRIDE);
  const r: [number, number, number] = [0, 0, 0];
  for (let j = 0; j < n; j++) {
    const a = Math.max(tokens[j * TOKEN_STRIDE + 12], 0);
    for (let c = 0; c < 3; c++) {
      const rho = Math.min(1, Math.max(0, tokens[j * TOKEN_STRIDE + 13 + c]));
      r[c] += rho * a * field[j * stride + off + c];
    }
  }
  return r;
}
