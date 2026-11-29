/**
 * Deterministic JSON verification logs. Values are rounded on the way in so the files are stable
 * across runs (and hashable in ORACLE.sha256); nothing time- or machine-dependent may be written here.
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import { repoPath } from './paths.ts';

export function round(x: number, digits = 4): number {
  if (!Number.isFinite(x)) return x;
  const f = 10 ** digits;
  const r = Math.round(x * f) / f;
  return Object.is(r, -0) ? 0 : r;
}

export function roundArr(xs: ArrayLike<number>, digits = 4): number[] {
  return Array.from(xs, (x) => round(x, digits));
}

export function writeLog(relPath: string, body: unknown): string {
  const abs = repoPath(relPath);
  mkdirSync(dirname(abs), { recursive: true });
  writeFileSync(abs, JSON.stringify(body, null, 2) + '\n');
  return abs;
}
