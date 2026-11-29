/**
 * Regenerate the measured tables inside ROOFLINE.md and VERIFICATION.md from the verification logs.
 *
 *   node tests/docs/renderTables.ts
 *
 * Only the text between `<!-- BEGIN:name -->` and `<!-- END:name -->` markers is rewritten, so the
 * documents can never disagree with the JSON logs sealed in ORACLE.sha256.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { repoPath } from '../lib/paths.ts';

type J = Record<string, any>;
const load = (rel: string): J | null => (existsSync(repoPath(rel)) ? (JSON.parse(readFileSync(repoPath(rel), 'utf8')) as J) : null);
const f = (x: number | null | undefined, d = 2): string => (x === null || x === undefined || !Number.isFinite(x) ? '–' : x.toFixed(d));
const rgb = (a: number[], d = 3): string => a.map((x) => f(x, d)).join(' / ');
const max2 = (m: number[][]): number => Math.max(...m.map((r) => Math.max(...r)));
const table = (head: string[], rows: string[][]): string =>
  [`| ${head.join(' | ')} |`, `| ${head.map(() => '---').join(' | ')} |`, ...rows.map((r) => `| ${r.join(' | ')} |`)].join('\n');

const sections: Record<string, string> = {};

// ---------------------------------------------------------------------------------- ROOFLINE.md
const probes = load('artifacts/verification/roofline_probes.json');
const model = load('artifacts/verification/roofline_model.json');
const bench = load('artifacts/verification/gpu_benchmark.json');

if (probes) {
  const s = probes.summary;
  const bwAt = (mode: string, mb: number): string => f(probes.bandwidth.find((b: J) => b.mode === mode && b.megabytes === mb)?.gb_per_s_peak, 1);
  sections.probes = [
    table(
      ['Probe (register-only unless noted)', 'Best configuration', 'Peak sustained rate'],
      [
        ['Multiply-accumulate, half float', `\`${s.peak_f16.form}\`, ${s.peak_f16.chains} independent accumulators`, `**${f(s.peak_f16.g_mac_per_s_peak, 0)} G MAC/s**`],
        ['Multiply-accumulate, 32-bit float', `\`${s.peak_f32.form}\`, ${s.peak_f32.chains} independent accumulators`, `${f(s.peak_f32.g_mac_per_s_peak, 0)} G MAC/s`],
        ['Storage-buffer read, 16 MB (size of the weight set)', 'vec4 loads, 64-thread workgroups', `${bwAt('read', 16)} GB/s`],
        ['Storage-buffer read, 256 MB', 'vec4 loads', `${bwAt('read', 256)} GB/s`],
        ['Storage-buffer copy, 256 MB (read + write)', 'vec4 load + store', `${bwAt('copy', 256)} GB/s`],
        ['Fixed cost of one dispatch', '1024 trivial dispatches in one pass', `${f(s.dispatch_overhead_us, 2)} µs`],
      ],
    ),
    '',
    `Adapter: ${probes.adapter.vendor} ${probes.adapter.architecture} (${probes.adapter.description}). Source: \`artifacts/verification/roofline_probes.json\`.`,
  ].join('\n');
  sections.gemm_isolated = table(
    ['Layer shape (256 tokens)', 'Tokens per thread', 'Time per dispatch', 'Throughput', 'Share of register-only peak'],
    probes.gemm_isolated.map((g: J) => [
      `\`${g.shape}\``,
      String(g.tokens_per_thread),
      `${f(g.us_per_dispatch_min, 1)} µs`,
      `${f(g.g_mac_per_s_peak, 0)} G MAC/s`,
      `${f((100 * g.g_mac_per_s_peak) / s.peak_g_mac_per_s, 0)}%`,
    ]),
  );
}

if (bench) {
  const sp: J[] = bench.single_pass;
  const demo = sp.filter((r) => !String(r.scene).startsWith('probe'));
  sections.floor_table = table(
    ['Scene', 'LOD', 'Tokens', 'MACs per pass', 'Floor at measured peak', 'Floor at vendor peak', 'v3 kernels, min / median', 'v4 kernels, min / median', 'Speed-up (min)', 'v4 min ÷ floor', '≤ 1 ms single pass'],
    demo.map((r) => [
      `\`${r.scene}\``,
      r.lod,
      String(r.n_tokens),
      `${f(r.total_macs / 1e9, 3)} G`,
      `${f(r.floor_ms_at_measured_peak, 2)} ms`,
      `${f(r.floor_ms_at_vendor_peak, 2)} ms`,
      `${f(r.v3_gpu_ms.min, 2)} / ${f(r.v3_gpu_ms.median, 2)} ms`,
      `**${f(r.v4_gpu_ms.min, 2)}** / ${f(r.v4_gpu_ms.median, 2)} ms`,
      `${f(r.speedup_min_over_min, 2)}×`,
      `${f(r.v4_gpu_ms.min / r.floor_ms_at_measured_peak, 1)}×`,
      r.floor_ms_at_vendor_peak > 1 ? 'impossible (floor > 1 ms)' : r.v4_gpu_ms.min <= 1 ? 'yes' : 'not reached',
    ]),
  );
  const probesRows = sp.filter((r) => String(r.scene).startsWith('probe'));
  sections.probe_scene_table = table(
    ['Held-out parity probe', 'Tokens', 'v3 kernels, min / median', 'v4 kernels, min / median', 'Speed-up (min)', 'Floor at measured peak'],
    probesRows.map((r) => [`\`${r.scene}\` (${r.lod})`, String(r.n_tokens), `${f(r.v3_gpu_ms.min, 2)} / ${f(r.v3_gpu_ms.median, 2)} ms`, `${f(r.v4_gpu_ms.min, 2)} / ${f(r.v4_gpu_ms.median, 2)} ms`, `${f(r.speedup_min_over_min, 2)}×`, `${f(r.floor_ms_at_measured_peak, 2)} ms`]),
  );
  const stage = (bench.per_stage_v4 as J[]).find((p) => p.scene === 'cornell');
  if (stage) {
    const entries = Object.entries(stage.stages as Record<string, J>).sort((a, b) => b[1].min_ms - a[1].min_ms);
    const total = entries.reduce((a, [, v]) => a + v.min_ms, 0);
    sections.stage_table = [
      table(
        ['Kernel (summed over all layers)', 'GPU time', 'Share'],
        entries.map(([k, v]) => [`\`${k}\``, `${f(v.min_ms, 3)} ms`, `${f((100 * v.min_ms) / total, 1)}%`]),
      ),
      '',
      `Cornell room, default LOD (${stage.n_tokens} tokens), one timed pass per dispatch (${stage.timed_passes} passes), minimum over runs.`,
    ].join('\n');
  }
  sections.budget_table = table(
    ['Scene', 'LOD', 'Tokens', 'GPU between slices', 'Frames per update', 'Slice GPU time median', 'p95', 'max', 'Slices ≤ 1 ms', 'Total GPU per update'],
    (bench.frame_budget as J[]).map((r) => [
      `\`${r.scene}\``,
      r.lod,
      String(r.n_tokens),
      String(r.gpu_between_slices).startsWith('idle') ? 'idle' : 'busy',
      String(r.slices_per_update.median),
      `${f(r.slice_gpu_ms.median, 3)} ms`,
      `${f(r.slice_gpu_ms.p95, 3)} ms`,
      `${f(r.slice_gpu_ms.max, 3)} ms`,
      `${f(100 * r.fraction_of_slices_within_budget, 1)}% of ${r.slices_measured}`,
      `${f(r.total_gpu_ms_per_update.median, 2)} ms`,
    ]),
  );
  sections.in_app_table = table(
    ['Scene (live viewer, renderer running)', 'Tokens', 'Single pass GPU min / median', 'Budget 1 ms: frames per update', 'Slice window median', 'p95', 'Windows ≤ 1 ms', 'Steady / drag fps'],
    (bench.in_app as J[]).map((r) => [
      `\`${r.scene}\``,
      String(r.n_tokens),
      `${f(r.single_pass_gpu_ms.min, 2)} / ${f(r.single_pass_gpu_ms.median, 2)} ms`,
      String(r.frame_budget_1ms.slices_per_update_median),
      `${f(r.frame_budget_1ms.slice_gpu_ms.median, 3)} ms`,
      `${f(r.frame_budget_1ms.slice_gpu_ms.p95, 3)} ms`,
      `${f(100 * r.frame_budget_1ms.fraction_of_slices_within_budget, 1)}%`,
      `${f(r.steady_fps, 1)} / ${f(r.live_drag_fps, 1)}`,
    ]),
  );
}

if (bench) {
  const auto = (bench.single_pass as J[]).filter((r) => r.lod === 'auto' && !String(r.scene).startsWith('probe'));
  sections.readme_perf = table(
    ['Demo room (default LOD)', 'Tokens', 'Previous kernels, min / median', 'v4 kernels, min / median', 'Speed-up (min)', 'Hardware floor'],
    auto.map((r) => [`\`${r.scene}\``, String(r.n_tokens), `${f(r.v3_gpu_ms.min, 2)} / ${f(r.v3_gpu_ms.median, 2)} ms`, `**${f(r.v4_gpu_ms.min, 2)}** / ${f(r.v4_gpu_ms.median, 2)} ms`, `${f(r.speedup_min_over_min, 2)}×`, `${f(r.floor_ms_at_measured_peak, 2)} ms`]),
  );
}

if (model) {
  sections.model_summary = [
    `- Dense layers: **${model.work.gemm_macs_per_token.toLocaleString('en-US')} MACs per token** (every weight meets every token once).`,
    `- Attention: **${model.work.attention_macs_per_token_pair.toLocaleString('en-US')} MACs per token pair** (${model.architecture.layers} layers × ${model.architecture.heads} heads × 64).`,
    `- \`${model.work.formula}\`.`,
    `- Cacheable while materials and patch areas are unchanged: ${model.work.cacheable_macs_per_token.toLocaleString('en-US')} MACs per token (stem + layer-0 projection).`,
    `- Largest token count whose floor is ≤ 1 ms at the vendor peak: **${model.max_tokens_with_floor_within_target_at_vendor_peak} tokens**.`,
  ].join('\n');
}

// ------------------------------------------------------------------------------ VERIFICATION.md
const acc = load('artifacts/verification/accuracy_demo_scenes.json');
const held = load('artifacts/verification/accuracy_heldout.json');
const stab = load('artifacts/verification/stability_neumann.json');
const energy = load('artifacts/verification/energy_conservation.json');
const gpu = load('artifacts/verification/gpu_verification.json');
const refRep = load('artifacts/demo_reference_report.json');

if (acc) {
  const rows: string[][] = [];
  for (const [key, scene] of Object.entries(acc.scenes as Record<string, J>)) {
    for (const [lod, e] of Object.entries(scene.lods as Record<string, J>)) {
      const p = e.patch;
      const i = e.image;
      rows.push([
        `\`${key}\``,
        lod,
        String(e.n_tokens),
        `${f(p.psnr_1b_db)} / ${f(p.psnr_2b_db)} / **${f(p.psnr_3b_db)}**`,
        f(p.color_bleed_r, 4),
        `**${f(i.end_to_end_psnr_db)}** / **${f(i.end_to_end_ssim, 3)}**`,
        `${f(i.representation_psnr_db)} / ${f(i.representation_ssim, 3)}`,
        `${f(i.network_only_psnr_db)} / ${f(i.network_only_ssim, 3)}`,
        `${f(i.bounce_radiance_end_to_end_psnr_db)} / ${f(i.bounce_radiance_end_to_end_ssim, 3)}`,
        e.meets_heldout_28db_bar ? 'yes' : 'no',
      ]);
    }
  }
  sections.accuracy_table = table(
    ['Scene', 'LOD', 'Tokens', 'Patch PSNR 1 / 2 / 3 bounces (dB)', 'Colour-bleed r', 'Image PSNR (dB) / SSIM, end to end', 'Representation ceiling PSNR / SSIM', 'Network-only PSNR / SSIM', 'Bounce-radiance PSNR / SSIM', 'Patch PSNR ≥ 28 dB'],
    rows,
  );
  const worst: string[][] = [];
  for (const [key, scene] of Object.entries(acc.scenes as Record<string, J>)) {
    const e = scene.lods.auto;
    const objs = (e.per_object as J[]).filter((o) => !o.emitter).sort((a, b) => a.psnr_3b_db - b.psnr_3b_db);
    worst.push([`\`${key}\``, objs.slice(0, 2).map((o) => `${o.name} (${f(o.psnr_3b_db, 1)} dB)`).join(', '), `${f(objs[objs.length - 1].psnr_3b_db, 1)} dB (${objs[objs.length - 1].name})`, f(e.image.irradiance_energy_ratio_engine_over_path_traced, 3)]);
  }
  sections.accuracy_objects = table(['Scene (default LOD)', 'Least accurate objects (patch PSNR)', 'Most accurate object', 'Visible irradiance energy, engine ÷ path traced'], worst);
}

if (acc) {
  const rows: string[][] = [];
  for (const [key, scene] of Object.entries(acc.scenes as Record<string, J>)) {
    const e = scene.lods.auto;
    rows.push([`\`${key}\``, String(e.n_tokens), `${f(e.patch.psnr_3b_db)} dB`, `${f(e.image.end_to_end_psnr_db)} dB / ${f(e.image.end_to_end_ssim, 3)}`, `${f(e.image.representation_psnr_db)} dB / ${f(e.image.representation_ssim, 3)}`]);
  }
  sections.readme_accuracy = table(['Scene (default LOD)', 'Tokens', 'Patch PSNR vs path tracing', 'Image PSNR / SSIM vs path tracing', 'Ceiling of the patch representation'], rows);
}

if (refRep) {
  const rows: string[][] = [];
  for (const [key, s] of Object.entries(refRep.scenes as Record<string, J>)) {
    const lods = Object.values(s.lods as Record<string, J>).map((l) => l.half_vs_half_i0_psnr_db as number);
    rows.push([`\`${key}\``, String(s.n_faces), Object.keys(s.lods).join(', '), `${f(Math.min(...lods), 1)} dB`, String(s.pixels.n_pixels), `${f(s.pixels.half_vs_half_i0_psnr_db, 1)} dB`]);
  }
  sections.reference_table = [
    table(['Reference scene', 'Triangles', 'LOD modes', 'Patch reference: half vs half PSNR (worst LOD)', 'Camera samples', 'Pixel reference: half vs half PSNR'], rows),
    '',
    `Traced on ${refRep.device} with ${refRep.rays_per_patch_total.toLocaleString('en-US')} rays per patch and ${refRep.rays_per_pixel_total.toLocaleString('en-US')} rays per pixel (two independent seeds, averaged; the averaged reference is about 3 dB cleaner than the half-vs-half figure). The tracer's O1 physics gate was re-run in the same session: ${refRep.o1_physics_gate_rerun.passed ? 'passed' : 'FAILED'} (white-furnace I0 error ${f(100 * refRep.o1_physics_gate_rerun.white_furnace.i0_max_rel_error, 4)}%).`,
  ].join('\n');
}

if (held) {
  sections.heldout_table = table(
    ['Held-out set', 'Evaluated on', 'Scenes', 'Patch PSNR', 'Colour-bleed r', 'Gate'],
    [
      ['Uniform-32 unseen rooms', 'CPU reference (stratified subset)', `${held.uniform32.scenes_evaluated} of ${held.uniform32.scenes_in_bundle}`, `${f(held.uniform32.psnr_db)} dB`, f(held.uniform32.color_bleed_r, 4), '≥ 28 dB, r ≥ 0.92'],
      ['Distance-LOD unseen rooms', 'CPU reference (stratified subset)', `${held.distance_lod.scenes_evaluated} of ${held.distance_lod.scenes_in_bundle}`, `${f(held.distance_lod.psnr_db)} dB`, f(held.distance_lod.color_bleed_r, 4), '≥ 28 dB, r ≥ 0.92'],
      ...(gpu
        ? [
            ['Uniform-32 unseen rooms', 'WebGPU v4 kernels (all scenes)', String(gpu.heldout_full_on_gpu.uniform32.scenes), `**${f(gpu.heldout_full_on_gpu.uniform32.psnr_db)} dB**`, f(gpu.heldout_full_on_gpu.uniform32.color_bleed_r, 4), '≥ 28 dB'],
            ['Distance-LOD unseen rooms', 'WebGPU v4 kernels (all scenes)', String(gpu.heldout_full_on_gpu.distance_lod.scenes), `**${f(gpu.heldout_full_on_gpu.distance_lod.psnr_db)} dB**`, f(gpu.heldout_full_on_gpu.distance_lod.color_bleed_r, 4), '≥ 28 dB'],
          ]
        : []),
    ],
  );
}

if (stab) {
  const rows: string[][] = [];
  for (const [key, scene] of Object.entries(stab.demo_scenes as Record<string, J>)) {
    for (const [lod, e] of Object.entries(scene as Record<string, J>)) {
      const t = e.transport_operator;
      const r = e.path_traced;
      const n = e.network;
      rows.push([
        `\`${key}\``,
        lod,
        t ? `**${rgb(t.spectral_radius_upper_bound_rgb)}**` : '–',
        t ? rgb(t.inf_norm_rgb) : '–',
        `${f(Math.max(...r.bounce_ratio_rgb[0]), 3)}, ${f(Math.max(...r.bounce_ratio_rgb[1]), 3)}`,
        f(max2(r.next_bounce_over_reflected_flux_rgb), 4),
        `${f(Math.max(...n.bounce_ratio_rgb[0]), 3)}, ${f(Math.max(...n.bounce_ratio_rgb[1]), 3)}`,
        f(max2(n.next_bounce_over_reflected_flux_rgb), 3),
        f(max2(n.bounce_energy_over_emitted_power_rgb), 3),
        rgb(n.total_energy_over_path_traced_rgb),
      ]);
    }
  }
  sections.stability_table = table(
    ['Scene', 'LOD', 'ρ(T) upper bound (R / G / B)', '‖T‖∞ (R / G / B)', 'Path-traced bounce ratios 2÷1, 3÷2', 'Path-traced next bounce ÷ reflected flux', 'Network bounce ratios 2÷1, 3÷2', 'Network next bounce ÷ reflected flux', 'Network bounce energy ÷ emitted power (max)', 'Network total energy ÷ path traced (R / G / B)'],
    rows,
  );
  sections.stability_heldout = `Held-out scenes (CPU subset, ${stab.heldout.scenes.length} scenes): worst bounce ratio **${f(stab.heldout.worst_bounce_ratio, 3)}**, worst next-bounce ÷ reflected-flux ${f(stab.heldout.worst_next_bounce_over_reflected_flux, 3)}.${
    gpu
      ? ` On the WebGPU kernels over all ${gpu.heldout_full_on_gpu.uniform32.scenes + gpu.heldout_full_on_gpu.distance_lod.scenes} held-out scenes: worst bounce ratio **${f(Math.max(gpu.heldout_full_on_gpu.uniform32.worst_bounce_ratio, gpu.heldout_full_on_gpu.distance_lod.worst_bounce_ratio), 3)}**, worst next-bounce ÷ reflected-flux ${f(Math.max(gpu.heldout_full_on_gpu.uniform32.worst_next_bounce_over_reflected_flux, gpu.heldout_full_on_gpu.distance_lod.worst_next_bounce_over_reflected_flux), 3)}, no non-finite output.`
      : ''
  }`;
}

if (energy) {
  const lin = (energy.emission_linearity.rows as J[]).map((r) => [`×${r.emission_scale}`, rgb(r.energy_over_linear_prediction_rgb), f(r.worst_bounce_energy_over_emitted_power, 3), f(r.max_i0, 2)]);
  sections.energy_linearity = table(['Emitter radiance scale', 'Indirect energy ÷ linear prediction (R / G / B), physics: 1', 'Worst bounce energy ÷ emitted power', 'Max I0'], lin);
  const sweepRows: string[][] = [];
  for (const [lod, sw] of Object.entries(energy.albedo_sweep.lods as Record<string, J>)) {
    for (const r of sw.rows as J[]) sweepRows.push([lod, f(r.wall_albedo, 1), f(r.total_energy, 1), f(r.bounce_ratio_2_over_1, 3), f(r.bounce_ratio_3_over_2, 3), f(r.worst_bounce_energy_over_emitted_power, 3)]);
  }
  sections.energy_albedo = table(['LOD', 'Wall albedo', 'Total indirect energy', 'Bounce 2 ÷ bounce 1 (physics ≤ 1)', 'Bounce 3 ÷ bounce 2', 'Worst bounce energy ÷ emitted power'], sweepRows);
  sections.energy_furnace = table(
    ['Albedo', 'Analytic bounces 1 / 2 / 3', 'Network mean bounces 1 / 2 / 3', 'Network total ÷ analytic', 'Brightest patch ÷ analytic'],
    (energy.white_furnace.rows as J[]).map((r) => [f(r.albedo, 2), rgb(r.analytic_bounces), rgb(r.network_mean_bounces), f(r.network_total_over_analytic, 3), f(r.max_patch_total_over_analytic, 3)]),
  );
  sections.energy_dark = [
    `- **No emitters:** residual indirect energy ${f(100 * Math.max(...energy.dark_scene.energy_leak_vs_lit_rgb), 3)}% of the lit scene (max I0 ${energy.dark_scene.max_i0}); physics: 0.`,
    `- **Zero albedo everywhere:** residual ${f(100 * Math.max(...energy.black_scene.energy_vs_lit_rgb), 1)}% of the lit scene's indirect energy (max I0 ${f(energy.black_scene.max_i0, 3)}); physics: 0.`,
  ].join('\n');
}

if (gpu) {
  sections.gpu_summary = [
    table(
      ['Check (WebGPU v4 kernels, headless Chromium on the real GPU)', 'Result', 'Gate'],
      [
        ['Parity vs locked PyTorch FP16 reference, 6 probes (O4)', `worst RMSE **${f(gpu.o4_parity_vs_pytorch_fp16.v4.worst_rmse, 5)}** (v3 kernels: ${f(gpu.o4_parity_vs_pytorch_fp16.v3.worst_rmse, 5)})`, `≤ ${gpu.gates.parity_rmse_max}`],
        [`GPU vs exact FP32 CPU reference, ${gpu.demo_scenes.token_sets.length} demo token sets (SH and per bounce)`, `worst RMSE **${f(gpu.demo_scenes.worst_gpu_vs_cpu_rmse, 5)}**`, `≤ ${gpu.gates.parity_rmse_max}`],
        ['v4 vs v3 kernels on the same inputs', `worst RMSE ${f(gpu.demo_scenes.worst_v4_vs_v3_rmse, 5)}`, 'reported'],
        ['SE(3) invariance: rigid rotation + 100 m translation', `drift RMSE ${f(gpu.se3_invariance_drift_rmse, 5)}`, `≤ ${gpu.gates.se3_drift_rmse_max}`],
        [`Stress inputs (${gpu.stress.length} cases incl. 1 / 2 / 5 / 2048 tokens, ×1000 emission, zero and huge areas, coincident patches)`, `all finite: ${gpu.stress.every((s: J) => s.finite) ? 'yes' : 'NO'}; worst GPU-vs-CPU relative error ${f(100 * Math.max(...gpu.stress.map((s: J) => s.gpu_vs_cpu_relative)), 2)}%`, `finite, ≤ ${100 * gpu.gates.stress_relative_error_max}%`],
        ['Intrinsic (stem) cache on vs off', gpu.stem_cache_output_rmse === 0 ? 'bit-identical output' : `RMSE ${gpu.stem_cache_output_rmse}`, 'identical'],
        ['Browser console / page errors, external requests', `${gpu.console_errors.length} / ${gpu.page_errors.length}, ${gpu.external_requests.length}`, '0'],
      ],
    ),
    '',
    `Overall: **${gpu.passed ? 'PASSED' : 'FAILED'}** on ${gpu.adapter.vendor} ${gpu.adapter.architecture} (${gpu.adapter.description}). Source: \`artifacts/verification/gpu_verification.json\`.`,
  ].join('\n');
}

let touched = 0;
for (const file of ['ROOFLINE.md', 'VERIFICATION.md', 'README.md']) {
  const abs = repoPath(file);
  if (!existsSync(abs)) continue;
  let text = readFileSync(abs, 'utf8');
  let changed = false;
  for (const [name, body] of Object.entries(sections)) {
    const re = new RegExp(`(<!-- BEGIN:${name} -->)[\\s\\S]*?(<!-- END:${name} -->)`);
    if (re.test(text)) {
      const next = text.replace(re, `$1\n${body}\n$2`);
      if (next !== text) {
        text = next;
        changed = true;
      }
    }
  }
  if (changed) {
    writeFileSync(abs, text);
    touched++;
  }
  const missing = [...text.matchAll(/<!-- BEGIN:([a-z_]+) -->/g)].map((m) => m[1]).filter((n) => !(n in sections));
  if (missing.length > 0) console.log(`[docs] ${file}: no data for sections ${missing.join(', ')}`);
}
console.log(`[docs] rendered ${Object.keys(sections).length} sections into ${touched} file(s)`);
