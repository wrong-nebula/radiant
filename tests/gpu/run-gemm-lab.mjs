/** Exploratory GEMM kernel sweep. Usage: node tests/gpu/run-gemm-lab.mjs '<json array of opts>' */
import { launchHarness } from './harness.mjs';
const sweeps = JSON.parse(process.argv[2] ?? '[]');
const h = await launchHarness({ port: 4195 });
try {
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__), null, { timeout: 30000 });
  await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  for (const o of sweeps) {
    try {
      const r = await h.page.evaluate((opts) => window.__RADIANT_BENCH__.gemmLab(opts), o);
      console.log(
        `${String(r.variant).padEnd(12)} N${r.N} K${r.K} O${r.O} ${JSON.stringify(o).replace(/"|variant|:|N\d+|\{|\}/g, '').slice(0, 60)}`.padEnd(84) +
          ` min ${r.msMin.toFixed(4)} ms  ${r.gflopsPeak.toFixed(0)} GFLOP/s (med ${r.gflopsMedian.toFixed(0)})  maxErr ${r.maxAbsErr.toExponential(2)} rms ${r.rmsErr.toExponential(2)}`,
      );
    } catch (e) {
      console.log(`ERR ${JSON.stringify(o)} -> ${String(e).slice(0, 300)}`);
    }
  }
} finally {
  await h.close();
}
