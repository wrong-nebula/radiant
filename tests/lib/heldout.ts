/**
 * Access to the sealed held-out evaluation bundle (data/heldout_eval_bundle.npz): strictly unseen
 * scenes tokenized by the Python pipeline with 1024-spp Warp ground truth.
 */
import { NpzFile } from './npz.ts';
import { HELDOUT_NPZ } from './paths.ts';

export interface HeldoutScene {
  set: 'uniform32' | 'distance_lod';
  index: number;
  topology: string;
  tokens: Float32Array; // [N, 21]
  target: Float32Array; // [N, 12] 3-bounce Order-1 SH
}

let npz: NpzFile | null = null;
const cache = new Map<string, { tokens: Float32Array; targets: Float32Array; offsets: Int32Array; topologies: string[] }>();

function group(prefix: '' | 'lod_') {
  if (!npz) npz = new NpzFile(HELDOUT_NPZ);
  let g = cache.get(prefix);
  if (!g) {
    g = {
      tokens: npz.f32(`${prefix}tokens_fp16`),
      targets: npz.f32(`${prefix}targets_fp16`),
      offsets: npz.i32(`${prefix}scene_offsets`),
      topologies: npz.strings(`${prefix}topologies`),
    };
    cache.set(prefix, g);
  }
  return g;
}

export function heldoutSceneCount(set: HeldoutScene['set']): number {
  return group(set === 'uniform32' ? '' : 'lod_').offsets.length - 1;
}

export function heldoutScene(set: HeldoutScene['set'], index: number): HeldoutScene {
  const g = group(set === 'uniform32' ? '' : 'lod_');
  const a = g.offsets[index];
  const b = g.offsets[index + 1];
  return {
    set,
    index,
    topology: g.topologies[index],
    tokens: g.tokens.slice(a * 21, b * 21),
    target: g.targets.slice(a * 12, b * 12),
  };
}

/**
 * Deterministic stratified subset evaluated on the CPU reference (the WebGPU harness covers the full
 * 256 + 128 scenes): the first `perTopology` scenes of each unseen topology.
 */
export function heldoutSubset(set: HeldoutScene['set'], perTopology: number): number[] {
  const g = group(set === 'uniform32' ? '' : 'lod_');
  const seen = new Map<string, number>();
  const picks: number[] = [];
  for (let i = 0; i < g.topologies.length; i++) {
    const c = seen.get(g.topologies[i]) ?? 0;
    if (c < perTopology) {
      picks.push(i);
      seen.set(g.topologies[i], c + 1);
    }
  }
  return picks;
}
