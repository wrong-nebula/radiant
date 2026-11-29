/**
 * ORACLE.sha256 manifest CLI.
 *
 *   node tests/oracle-cli.ts check            verify every sealed file
 *   node tests/oracle-cli.ts check-inputs     verify only the suite inputs (weights, references)
 *   node tests/oracle-cli.ts seal [--partial] rewrite the manifest from disk (use after intentionally
 *                                             regenerating an input or a verification log)
 */
import { existsSync } from 'node:fs';
import { ORACLE_ALL, ORACLE_INPUTS, ORACLE_REPRODUCIBLE, ORACLE_SEALED, checkOracle, readOracle, sealOracle } from './lib/oracle.ts';
import { repoPath } from './lib/paths.ts';

const cmd = process.argv[2] ?? 'check';
const partial = process.argv.includes('--partial');

if (cmd === 'seal') {
  const paths = partial ? ORACLE_ALL.filter((p) => existsSync(repoPath(p))) : ORACLE_ALL;
  const missing = ORACLE_ALL.filter((p) => !existsSync(repoPath(p)));
  const entries = sealOracle(paths);
  console.log(`[oracle] sealed ${entries.length} files into ORACLE.sha256`);
  if (missing.length > 0) console.log(`[oracle] not sealed (missing on disk): ${missing.join(', ')}`);
} else if (cmd === 'check' || cmd === 'check-inputs') {
  const paths = cmd === 'check-inputs' ? ORACLE_INPUTS : ORACLE_ALL;
  const res = checkOracle(paths);
  const sealed = readOracle();
  const extra = [...sealed.keys()].filter((k) => !ORACLE_ALL.includes(k));
  console.log(
    `[oracle] ${res.ok ? 'OK' : 'FAILED'}: ${res.checked - res.errors.length}/${res.checked} files match ORACLE.sha256` +
      ` (inputs ${ORACLE_INPUTS.length}, reproducible logs ${ORACLE_REPRODUCIBLE.length}, sealed records ${ORACLE_SEALED.length})`,
  );
  for (const e of res.errors) console.log(`  - ${e}`);
  if (extra.length > 0) console.log(`[oracle] note: manifest lists files unknown to the suite: ${extra.join(', ')}`);
  if (!res.ok) process.exit(1);
} else {
  console.error(`Unknown command "${cmd}" (expected check | check-inputs | seal)`);
  process.exit(2);
}
