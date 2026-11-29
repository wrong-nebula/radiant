/**
 * ORACLE.sha256 integrity manifest (same `<sha256>  <relative path>` format as scripts/verify_radiant.py).
 *
 * Three classes of entries:
 *   - INPUTS:        weights, held-out bundles, path-traced references. The suite refuses to certify
 *                    anything unless every input hash matches (no silently swapped data).
 *   - REPRODUCIBLE:  deterministic CPU verification logs. Re-running the suite must reproduce these
 *                    byte-for-byte, which `checkOracle()` verifies after a run.
 *   - SEALED:        measurement records that depend on the machine (GPU timings, Playwright audit);
 *                    hashed when sealed so later edits are detectable.
 */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { repoPath } from './paths.ts';

export const ORACLE_INPUTS = [
  'artifacts/radiant_gi_fp16.bin',
  'artifacts/radiant_gi_q8.bin',
  'data/heldout_eval_bundle.npz',
  'data/parity_probes.json',
  'data/demo_references.npz',
] as const;

export const ORACLE_REPRODUCIBLE = [
  'artifacts/verification/accuracy_demo_scenes.json',
  'artifacts/verification/accuracy_heldout.json',
  'artifacts/verification/stability_neumann.json',
  'artifacts/verification/energy_conservation.json',
  'artifacts/verification/roofline_model.json',
] as const;

export const ORACLE_SEALED = [
  'artifacts/o1_physics_report.json',
  'artifacts/o2_slice0_report.json',
  'artifacts/o3_heldout_report.json',
  'artifacts/training_summary.json',
  'artifacts/playwright_audit/o4_wgsl_parity_report.json',
  'artifacts/playwright_audit/o5_playwright_report.json',
  'artifacts/demo_reference_report.json',
  'artifacts/verification/gpu_verification.json',
  'artifacts/verification/gpu_benchmark.json',
  'artifacts/verification/roofline_probes.json',
  'scripts/playwright_audit.py',
  'scripts/verify_radiant.py',
] as const;

export const ORACLE_ALL: string[] = [...ORACLE_INPUTS, ...ORACLE_REPRODUCIBLE, ...ORACLE_SEALED];

export function sha256File(absPath: string): string {
  return createHash('sha256').update(readFileSync(absPath)).digest('hex');
}

export function readOracle(): Map<string, string> {
  const out = new Map<string, string>();
  const p = repoPath('ORACLE.sha256');
  if (!existsSync(p)) return out;
  for (const line of readFileSync(p, 'utf8').split('\n')) {
    const t = line.trim();
    if (!t) continue;
    const m = /^([0-9a-f]{64})\s+(.+)$/.exec(t);
    if (m) out.set(m[2].trim(), m[1]);
  }
  return out;
}

export interface OracleCheck {
  ok: boolean;
  checked: number;
  errors: string[];
}

/** Verify that every listed path is present in ORACLE.sha256 and hashes to the recorded value. */
export function checkOracle(paths: readonly string[]): OracleCheck {
  const oracle = readOracle();
  const errors: string[] = [];
  for (const rel of paths) {
    const expected = oracle.get(rel);
    const abs = repoPath(rel);
    if (!expected) errors.push(`not sealed in ORACLE.sha256: ${rel}`);
    else if (!existsSync(abs)) errors.push(`missing file: ${rel}`);
    else if (sha256File(abs) !== expected) errors.push(`hash mismatch: ${rel}`);
  }
  return { ok: errors.length === 0, checked: paths.length, errors };
}

/** Rewrite ORACLE.sha256 from the files on disk. Returns the entries written. */
export function sealOracle(paths: readonly string[] = ORACLE_ALL): { rel: string; sha: string }[] {
  const entries: { rel: string; sha: string }[] = [];
  for (const rel of paths) {
    const abs = repoPath(rel);
    if (!existsSync(abs)) throw new Error(`Cannot seal ORACLE.sha256; missing ${rel}`);
    entries.push({ rel, sha: sha256File(abs) });
  }
  writeFileSync(repoPath('ORACLE.sha256'), entries.map((e) => `${e.sha}  ${e.rel}`).join('\n') + '\n');
  return entries;
}
