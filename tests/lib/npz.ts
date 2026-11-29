/**
 * Minimal NumPy `.npz` reader (zip container with stored/deflated `.npy` members) for Node.
 * Supports little-endian f2 / f4 / f8 / i1 / i2 / i4 / i8 / u1 / b1 and fixed-width unicode (<U) arrays.
 */
import { readFileSync } from 'node:fs';
import { inflateRawSync } from 'node:zlib';
import { f16BitsToF32 } from '../../src/radiant/half.ts';

export interface NpyArray {
  dtype: string;
  shape: number[];
  /** Numeric data widened to Float32Array / Int32Array / Float64Array; strings for <U arrays. */
  data: Float32Array | Float64Array | Int32Array | Uint8Array | string[];
}

let f16Lut: Float32Array | null = null;
function halfLut(): Float32Array {
  if (!f16Lut) {
    f16Lut = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) f16Lut[i] = f16BitsToF32(i);
  }
  return f16Lut;
}

function parseNpy(buf: Buffer): NpyArray {
  if (buf.readUInt8(0) !== 0x93 || buf.toString('latin1', 1, 6) !== 'NUMPY') throw new Error('Not an .npy payload');
  const major = buf.readUInt8(6);
  const headerLen = major >= 2 ? buf.readUInt32LE(8) : buf.readUInt16LE(8);
  const headerStart = major >= 2 ? 12 : 10;
  const header = buf.toString('latin1', headerStart, headerStart + headerLen);
  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  const fortran = /'fortran_order':\s*(True|False)/.exec(header)?.[1] === 'True';
  const shapeStr = /'shape':\s*\(([^)]*)\)/.exec(header)?.[1] ?? '';
  if (!descr) throw new Error(`Unparseable .npy header: ${header}`);
  if (fortran) throw new Error('Fortran-ordered arrays are not supported');
  const shape = shapeStr.split(',').map((s) => s.trim()).filter((s) => s.length > 0).map(Number);
  const count = shape.reduce((a, b) => a * b, 1);
  const off = headerStart + headerLen;
  const body = buf.subarray(off);
  const view = new DataView(body.buffer, body.byteOffset, body.byteLength);
  const kind = descr.replace(/^[<|=]/, '');
  switch (kind) {
    case 'f2': {
      const lut = halfLut();
      const out = new Float32Array(count);
      for (let i = 0; i < count; i++) out[i] = lut[view.getUint16(i * 2, true)];
      return { dtype: descr, shape, data: out };
    }
    case 'f4': {
      const out = new Float32Array(count);
      for (let i = 0; i < count; i++) out[i] = view.getFloat32(i * 4, true);
      return { dtype: descr, shape, data: out };
    }
    case 'f8': {
      const out = new Float64Array(count);
      for (let i = 0; i < count; i++) out[i] = view.getFloat64(i * 8, true);
      return { dtype: descr, shape, data: out };
    }
    case 'i1': {
      const out = new Int32Array(count);
      for (let i = 0; i < count; i++) out[i] = view.getInt8(i);
      return { dtype: descr, shape, data: out };
    }
    case 'u1':
    case 'b1': {
      return { dtype: descr, shape, data: new Uint8Array(body.subarray(0, count)) };
    }
    case 'i2': {
      const out = new Int32Array(count);
      for (let i = 0; i < count; i++) out[i] = view.getInt16(i * 2, true);
      return { dtype: descr, shape, data: out };
    }
    case 'i4': {
      const out = new Int32Array(count);
      for (let i = 0; i < count; i++) out[i] = view.getInt32(i * 4, true);
      return { dtype: descr, shape, data: out };
    }
    case 'i8': {
      const out = new Int32Array(count);
      for (let i = 0; i < count; i++) out[i] = Number(view.getBigInt64(i * 8, true));
      return { dtype: descr, shape, data: out };
    }
    default: {
      const u = /^U(\d+)$/.exec(kind);
      if (u) {
        const width = Number(u[1]);
        const out: string[] = [];
        for (let i = 0; i < count; i++) {
          let s = '';
          for (let c = 0; c < width; c++) {
            const cp = view.getUint32((i * width + c) * 4, true);
            if (cp === 0) break;
            s += String.fromCodePoint(cp);
          }
          out.push(s);
        }
        return { dtype: descr, shape, data: out };
      }
      throw new Error(`Unsupported .npy dtype ${descr}`);
    }
  }
}

export class NpzFile {
  private readonly buf: Buffer;
  private readonly entries = new Map<string, { method: number; compSize: number; localOffset: number }>();

  constructor(path: string) {
    this.buf = readFileSync(path);
    const b = this.buf;
    // End-of-central-directory record (search backwards for PK\x05\x06).
    let eocd = -1;
    for (let i = b.length - 22; i >= Math.max(0, b.length - 22 - 65535); i--) {
      if (b.readUInt32LE(i) === 0x06054b50) {
        eocd = i;
        break;
      }
    }
    if (eocd < 0) throw new Error(`${path}: zip end-of-central-directory not found`);
    let nEntries = b.readUInt16LE(eocd + 10);
    let cdOffset = b.readUInt32LE(eocd + 16);
    if (nEntries === 0xffff || cdOffset === 0xffffffff) {
      // ZIP64: locator sits right before the EOCD record.
      const loc = eocd - 20;
      if (b.readUInt32LE(loc) !== 0x07064b50) throw new Error('zip64 locator missing');
      const z64 = Number(b.readBigUInt64LE(loc + 8));
      nEntries = Number(b.readBigUInt64LE(z64 + 32));
      cdOffset = Number(b.readBigUInt64LE(z64 + 48));
    }
    let p = cdOffset;
    for (let e = 0; e < nEntries; e++) {
      if (b.readUInt32LE(p) !== 0x02014b50) throw new Error('bad central directory entry');
      const method = b.readUInt16LE(p + 10);
      let compSize = b.readUInt32LE(p + 20);
      let uncompSize = b.readUInt32LE(p + 24);
      const nameLen = b.readUInt16LE(p + 28);
      const extraLen = b.readUInt16LE(p + 30);
      const commentLen = b.readUInt16LE(p + 32);
      let localOffset = b.readUInt32LE(p + 42);
      const name = b.toString('utf8', p + 46, p + 46 + nameLen);
      // ZIP64 extended information extra field
      let x = p + 46 + nameLen;
      const xEnd = x + extraLen;
      while (x + 4 <= xEnd) {
        const id = b.readUInt16LE(x);
        const sz = b.readUInt16LE(x + 2);
        if (id === 0x0001) {
          let q = x + 4;
          if (uncompSize === 0xffffffff) { uncompSize = Number(b.readBigUInt64LE(q)); q += 8; }
          if (compSize === 0xffffffff) { compSize = Number(b.readBigUInt64LE(q)); q += 8; }
          if (localOffset === 0xffffffff) { localOffset = Number(b.readBigUInt64LE(q)); q += 8; }
        }
        x += 4 + sz;
      }
      this.entries.set(name.replace(/\.npy$/, ''), { method, compSize, localOffset });
      p += 46 + nameLen + extraLen + commentLen;
    }
  }

  public keys(): string[] {
    return [...this.entries.keys()];
  }

  public has(name: string): boolean {
    return this.entries.has(name);
  }

  public get(name: string): NpyArray {
    const e = this.entries.get(name);
    if (!e) throw new Error(`npz member "${name}" not found`);
    const b = this.buf;
    if (b.readUInt32LE(e.localOffset) !== 0x04034b50) throw new Error('bad local file header');
    const nameLen = b.readUInt16LE(e.localOffset + 26);
    const extraLen = b.readUInt16LE(e.localOffset + 28);
    const start = e.localOffset + 30 + nameLen + extraLen;
    const raw = b.subarray(start, start + e.compSize);
    const payload = e.method === 0 ? raw : e.method === 8 ? inflateRawSync(raw) : null;
    if (!payload) throw new Error(`Unsupported zip compression method ${e.method}`);
    return parseNpy(payload);
  }

  public f32(name: string): Float32Array {
    const a = this.get(name).data;
    if (a instanceof Float32Array) return a;
    if (a instanceof Float64Array || a instanceof Int32Array || a instanceof Uint8Array) return Float32Array.from(a);
    throw new Error(`npz member "${name}" is not numeric`);
  }

  public i32(name: string): Int32Array {
    const a = this.get(name).data;
    if (a instanceof Int32Array) return a;
    if (a instanceof Float32Array || a instanceof Float64Array || a instanceof Uint8Array) return Int32Array.from(a);
    throw new Error(`npz member "${name}" is not numeric`);
  }

  public strings(name: string): string[] {
    const a = this.get(name).data;
    if (Array.isArray(a)) return a;
    throw new Error(`npz member "${name}" is not a string array`);
  }

  public shape(name: string): number[] {
    return this.get(name).shape;
  }
}
