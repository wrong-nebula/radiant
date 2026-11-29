import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const repoPath = (...parts: string[]): string => resolve(REPO_ROOT, ...parts);

export const WEIGHTS_Q8 = repoPath('artifacts', 'radiant_gi_q8.bin');
export const WEIGHTS_FP16 = repoPath('artifacts', 'radiant_gi_fp16.bin');
export const HELDOUT_NPZ = repoPath('data', 'heldout_eval_bundle.npz');
export const DEMO_REFERENCES_NPZ = repoPath('data', 'demo_references.npz');
export const PARITY_PROBES_JSON = repoPath('data', 'parity_probes.json');
export const VERIFICATION_DIR = repoPath('artifacts', 'verification');
export const CACHE_DIR = repoPath('.cache');
