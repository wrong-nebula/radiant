/**
 * Deterministic half of the roofline argument: the exact arithmetic a forward pass must perform.
 *
 * The multiply-accumulate (MAC) count depends only on the architecture and the token count. Dividing
 * it by a GPU's peak MAC throughput P gives a hard lower bound on single-pass latency:
 *     T_floor(N) = W(N) / P,   W(N) = N * M_gemm + L * H * 64 * N^2.
 * This test derives W(N) for every demo scene and LOD mode, cross-checks the closed form against the
 * weight binary itself, and tabulates the floor for the vendor-nominal throughput of the Apple M1
 * 8-core GPU. The measured throughput lives in roofline_probes.json (machine-dependent, sealed).
 *
 * Results are written to artifacts/verification/roofline_model.json.
 */
import { describe, expect, it } from 'vitest';
import { countForwardMacs } from '../../src/radiant/forwardV4.ts';
import { referenceLods, referenceSceneKeys } from '../lib/references.ts';
import { loadPatchReference } from '../lib/references.ts';
import { round, writeLog } from '../lib/report.ts';
import { assertOracleInputs, modelQ8 } from '../lib/suite.ts';

/** Apple's stated peak for the 8-core M1 GPU: 2.6 TFLOPS; one MAC = one multiply + one add. */
const VENDOR_PEAK_FLOPS = 2.6e12;
const VENDOR_PEAK_MAC_PER_S = VENDOR_PEAK_FLOPS / 2;
const TARGET_MS = 1.0;

describe('roofline model (exact operation counts)', () => {
  it('closed-form MAC count matches the weight binary', () => {
    assertOracleInputs();
    const m = modelQ8();
    const L = m.layout;
    const { dModel, nHeads, nLayers, dFF } = m.header;
    // Count weights straight from the canonical layout offsets (u32 units = 2 floats).
    const size = (a: number, b: number): number => (b - a) * 2;
    let weights = size(L.stem1W, L.stem1B) + size(L.stem2W, L.stem2B);
    for (const ly of L.layers) {
      weights += size(ly.qSemW, ly.qSemB) + size(ly.kSemW, ly.kSemB) + size(ly.vInvW, ly.vInvB) + size(ly.geoQW, ly.geoQB) + size(ly.geoKW, ly.geoKB);
      weights += size(ly.wOW, ly.wOB) + size(ly.fc1W, ly.fc1B) + size(ly.fc2W, ly.fc2B);
    }
    weights += size(L.head1W, L.head1B) + size(L.head2W, L.head2B);
    const c = countForwardMacs(m.header, 1);
    expect(c.gemm).toBe(weights);
    expect(c.gemm).toBe(6_889_728);
    expect(c.attention).toBe(nLayers * nHeads * 64);
    expect(dModel).toBe(256);
    expect(dFF).toBe(1024);
    expect(countForwardMacs(m.header, 240).total).toBe(240 * 6_889_728 + 9 * 8 * 64 * 240 * 240);
  });

  it('tabulates the latency floor for every demo scene and LOD', () => {
    const header = modelQ8().header;
    const rows: Record<string, unknown>[] = [];
    let allAutoAbove = true;
    for (const key of referenceSceneKeys()) {
      for (const lod of referenceLods(key)) {
        const n = loadPatchReference(key, lod).nPatches;
        const c = countForwardMacs(header, n);
        const floorMs = (c.total / VENDOR_PEAK_MAC_PER_S) * 1000;
        const floorCachedMs = ((c.total - c.cacheable) / VENDOR_PEAK_MAC_PER_S) * 1000;
        if (lod === 'auto' && floorCachedMs <= TARGET_MS) allAutoAbove = false;
        rows.push({
          scene: key,
          lod,
          n_tokens: n,
          gemm_macs: c.gemm,
          attention_macs: c.attention,
          total_macs: c.total,
          cacheable_macs: c.cacheable,
          floor_ms_at_vendor_peak: round(floorMs, 4),
          floor_ms_at_vendor_peak_with_intrinsic_cache: round(floorCachedMs, 4),
          single_pass_1ms_excluded_by_floor: floorCachedMs > TARGET_MS,
        });
      }
    }
    // Largest token count whose floor is still <= 1 ms at the vendor peak (no caching credit).
    let nMax = 0;
    while (countForwardMacs(header, nMax + 1).total / VENDOR_PEAK_MAC_PER_S <= TARGET_MS / 1000) nMax++;
    expect(nMax).toBeGreaterThan(100);
    expect(nMax).toBeLessThan(240);
    // Every default-LOD (auto) demo scene needs more arithmetic than the GPU can do in 1 ms.
    expect(allAutoAbove).toBe(true);

    const c1 = countForwardMacs(header, 1);
    writeLog('artifacts/verification/roofline_model.json', {
      kind: 'RADIANT_ROOFLINE_MODEL',
      statement:
        'A forward pass at N tokens performs W(N) multiply-accumulates. No implementation of the classical dense evaluation can finish faster than W(N) / P on a GPU whose peak sustained MAC throughput is P.',
      architecture: { d_model: header.dModel, heads: header.nHeads, layers: header.nLayers, d_ff: header.dFF, bounce_head_outputs: header.isMultiBounce ? 36 : 12 },
      work: {
        gemm_macs_per_token: c1.gemm,
        attention_macs_per_token_pair: header.nLayers * header.nHeads * 64,
        formula: 'W(N) = N * gemm_macs_per_token + attention_macs_per_token_pair * N^2',
        cacheable_macs_per_token: c1.cacheable,
        cacheable_note: 'stem + layer-0 QKV projection depend only on token intrinsics; skipped while materials and patch areas are unchanged',
        weight_bytes_half_float: c1.weightBytesF16,
      },
      reference_throughput: {
        vendor_peak_flops: VENDOR_PEAK_FLOPS,
        vendor_peak_mac_per_s: VENDOR_PEAK_MAC_PER_S,
        note: 'Apple M1 8-core GPU, 2.6 TFLOPS as stated by Apple; 1 MAC = 2 FLOP. Measured peaks are recorded in roofline_probes.json.',
      },
      target_ms: TARGET_MS,
      max_tokens_with_floor_within_target_at_vendor_peak: nMax,
      scenes: rows,
    });
  });
});
