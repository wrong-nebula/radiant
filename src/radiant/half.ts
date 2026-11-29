/**
 * IEEE-754 binary32 <-> binary16 helpers (round-to-nearest-even), used to pack half-float GPU buffers.
 */

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/** Convert a JS number (rounded to float32 first) to its binary16 bit pattern. */
export function f32ToF16Bits(value: number): number {
  f32Scratch[0] = value;
  const x = u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  const absx = x & 0x7fffffff;
  if (absx >= 0x47800000) {
    // |v| >= 65536, infinity or NaN
    return absx > 0x7f800000 ? sign | 0x7e00 : sign | 0x7c00;
  }
  if (absx < 0x38800000) {
    // Result is a half subnormal (or zero): |v| < 2^-14
    if (absx < 0x33000000) return sign; // |v| < 2^-25 rounds to zero
    const e = absx >>> 23;
    const mant = (absx & 0x7fffff) | 0x800000;
    const shift = 126 - e;
    const lsb = (mant >>> shift) & 1;
    return sign | ((mant + ((1 << (shift - 1)) - 1) + lsb) >>> shift);
  }
  // Normal range: re-bias the exponent and round the 13 discarded mantissa bits to nearest-even.
  return sign | ((absx - 0x38000000 + 0xfff + ((absx >>> 13) & 1)) >>> 13);
}

export function f16BitsToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + m / 1024);
}

/** Round a number to the nearest representable binary16 value. */
export function roundToF16(value: number): number {
  return f16BitsToF32(f32ToF16Bits(value));
}
