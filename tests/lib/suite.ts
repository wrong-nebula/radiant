/**
 * Shared suite setup: every accuracy / stability test first proves that the data it is about to use
 * is exactly the data sealed in ORACLE.sha256.
 */
import { ORACLE_INPUTS, checkOracle, sha256File } from './oracle.ts';
import { loadCpuModel, type CpuModel } from './cpuModel.ts';
import { DEMO_REFERENCES_NPZ, WEIGHTS_FP16, WEIGHTS_Q8 } from './paths.ts';

export function assertOracleInputs(): void {
  const res = checkOracle(ORACLE_INPUTS);
  if (!res.ok) {
    throw new Error(
      `ORACLE.sha256 integrity check failed; refusing to run verification on unsealed inputs:\n  ${res.errors.join('\n  ')}\n` +
        '(run `npm run oracle:seal` only after intentionally regenerating an input)',
    );
  }
}

let q8: CpuModel | null = null;
let fp16: CpuModel | null = null;

/** INT8 runtime weights (what the WebGPU engine ships), exact FP32 CPU evaluation. */
export function modelQ8(): CpuModel {
  if (!q8) q8 = loadCpuModel(WEIGHTS_Q8);
  return q8;
}

/** FP16 export (the PyTorch-parity reference weights). */
export function modelFP16(): CpuModel {
  if (!fp16) fp16 = loadCpuModel(WEIGHTS_FP16);
  return fp16;
}

export function inputProvenance(): Record<string, string> {
  return {
    weights_q8_sha256: sha256File(WEIGHTS_Q8),
    weights_fp16_sha256: sha256File(WEIGHTS_FP16),
    demo_references_sha256: sha256File(DEMO_REFERENCES_NPZ),
  };
}
