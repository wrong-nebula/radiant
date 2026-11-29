/**
 * Per-kernel GPU profile + parity for selected scenes.
 *
 *   node tests/gpu/run-profile.mjs [--scenes cornell:auto,cornell:eco] [--modes v3,v4] [--attn-sweep]
 */
import { launchHarness } from './harness.mjs';

const args = process.argv.slice(2);
const argVal = (name, dflt) => {
  const i = args.indexOf(name);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : dflt;
};
const ids = argVal('--scenes', 'cornell:auto').split(',');
const modes = argVal('--modes', 'v3,v4').split(',');
const attnSweep = args.includes('--attn-sweep');

const h = await launchHarness({ port: Number(argVal('--port', '4193')) });
try {
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__), null, { timeout: 30000 });
  await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  await h.page.evaluate(() => window.__RADIANT_BENCH__.buildScenes(['auto', 'fixed32', 'eco', 'hero']));
  const B = (fn, ...a) => h.page.evaluate(([f, x]) => window.__RADIANT_BENCH__[f](...x), [fn, a]);

  if (attnSweep) {
    await B('setKernelMode', 'v4');
    for (const id of ids) {
      for (const [tb, wg, sp] of [[1, 32, 1], [1, 32, 2], [1, 64, 2], [1, 16, 2], [1, 64, 4], [1, 128, 2]]) {
        await B('setAttentionTuning', tb, wg, sp);
        const ts = await B('timeScene', id, { iters: 14, warmup: 5, perStage: true });
        const par = await B('parityVsCpu', id);
        console.log(
          `${id.padEnd(24)} N=${String(par.nTokens).padStart(3)} TB=${tb} wg=${wg} S=${sp}: attn ${ts.stages.attn.min.toFixed(3)} ms (med ${ts.stages.attn.median.toFixed(3)})  parity rmse ${par.rmse.toExponential(2)} max ${par.maxAbs.toExponential(2)}`,
        );
      }
    }
    await B('setAttentionTuning', 1, 0, 0);
  } else {
    for (const mode of modes) {
      await B('setKernelMode', mode);
      const o4 = await B('parityVsPyTorch');
      console.log(`O4 parity vs PyTorch FP16 [${mode}]: worst ${o4.worst_rmse.toExponential(3)}  per-probe ${o4.probes.map((p) => p.rmse.toExponential(2)).join(' ')}`);
    }
    for (const id of ids) {
      for (const mode of modes) {
        await B('setKernelMode', mode);
        const par = await B('parityVsCpu', id);
        const t = await B('timeScene', id, { iters: 40, warmup: 8 });
        const ts = await B('timeScene', id, { iters: 20, warmup: 6, perStage: true });
        console.log(
          `\n${id} [${mode}] N=${t.nTokens}: single-pass GPU min ${t.gpuMs.min.toFixed(3)} p25 ${t.gpuMs.p25.toFixed(3)} median ${t.gpuMs.median.toFixed(3)} ms | parity vs CPU rmse ${par.rmse.toExponential(2)} max ${par.maxAbs.toExponential(2)} | ${JSON.stringify(t.forwardInfo)}`,
        );
        const st = Object.entries(ts.stages).sort((a, b) => b[1].min - a[1].min);
        console.log('  ' + st.map(([k, v]) => `${k} ${v.min.toFixed(3)}`).join('  '));
      }
    }
  }
  console.log('console errors:', h.consoleErrors.length, h.consoleErrors.slice(0, 5));
} finally {
  await h.close();
}
