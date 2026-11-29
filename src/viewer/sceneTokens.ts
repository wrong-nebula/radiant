/**
 * Renderer-free tokenization of the playable demo rooms.
 *
 * Reproduces exactly what `main.ts` does on room load (multi-LOD patch sampling, camera-distance
 * LOD selection, world-token packing) without needing a WebGPU renderer or a DOM, so benchmarks and
 * the verification suite evaluate the very same token sets the live viewer feeds to the network.
 */

import * as THREE from 'three/webgpu';
import {
  type LODMode,
  type LocalObjectTokens,
  type PatchLOD,
  sampleMeshMultiLOD,
  selectObjectLOD,
  writeWorldTokens,
} from '../radiant/patchSampler.ts';
import { TOKEN_STRIDE } from '../radiant/shMath.ts';
import {
  type RoomBuildResult,
  buildCornellRoom,
  buildLCorridorRoom,
  buildStudioShowcaseRoom,
  buildVaultedGalleryRoom,
} from './rooms.ts';

export const DEMO_ROOM_KEYS = ['cornell', 'vaulted_gallery', 'l_corridor', 'studio_showcase'] as const;
export type DemoRoomKey = (typeof DEMO_ROOM_KEYS)[number];

export const DEMO_CAMERA_FOV_DEG = 48;
export const DEMO_CAMERA_NEAR = 0.05;
export const DEMO_CAMERA_FAR = 80;

export interface SceneObjectInfo {
  name: string;
  isEmitter: boolean;
  lod: PatchLOD;
  patchStart: number;
  patchCount: number;
}

export interface SceneTokenSet {
  roomKey: DemoRoomKey;
  title: string;
  lodMode: LODMode;
  nTokens: number;
  tokens: Float32Array;
  objects: SceneObjectInfo[];
  cameraPos: [number, number, number];
  cameraTarget: [number, number, number];
  built: RoomBuildResult;
  local: LocalObjectTokens[];
}

export function buildDemoRoom(roomKey: DemoRoomKey): RoomBuildResult {
  switch (roomKey) {
    case 'cornell':
      return buildCornellRoom();
    case 'vaulted_gallery':
      return buildVaultedGalleryRoom();
    case 'l_corridor':
      return buildLCorridorRoom();
    case 'studio_showcase':
      return buildStudioShowcaseRoom();
    default:
      throw new Error(`Unknown demo room: ${String(roomKey)}`);
  }
}

export function sampleRoomObjects(built: RoomBuildResult, keepDetail = false): LocalObjectTokens[] {
  return built.objects.map((spec, i) => sampleMeshMultiLOD(spec.mesh, i, 5, 0.45, keepDetail));
}

/**
 * Select per-object LODs for the room's default camera and pack world tokens.
 * `local` is mutated (activeLod / patches / patchStart) exactly like the viewer's `_syncDistanceLODs`.
 */
export function packRoomTokens(
  roomKey: DemoRoomKey,
  built: RoomBuildResult,
  local: LocalObjectTokens[],
  lodMode: LODMode,
  cameraPos?: THREE.Vector3,
): SceneTokenSet {
  const camera = new THREE.PerspectiveCamera(DEMO_CAMERA_FOV_DEG, 1280 / 760, DEMO_CAMERA_NEAR, DEMO_CAMERA_FAR);
  camera.position.copy(cameraPos ?? built.cameraPos);

  // Two selection sweeps: the viewer runs one on load and one on the first animation frame; the
  // 15% hysteresis band makes the second a fixed point of the first.
  for (let sweep = 0; sweep < 2; sweep++) {
    for (let i = 0; i < local.length; i++) {
      const tok = local[i];
      const next = selectObjectLOD(tok, camera, lodMode, Boolean(built.objects[i]?.isEmitter));
      tok.activeLod = next;
      tok.patches = tok.lods?.[next] ?? tok.patches;
    }
  }

  let cursor = 0;
  const objects: SceneObjectInfo[] = [];
  for (let i = 0; i < local.length; i++) {
    const tok = local[i];
    tok.patchStart = cursor;
    objects.push({
      name: built.objects[i].name,
      isEmitter: built.objects[i].isEmitter,
      lod: tok.activeLod,
      patchStart: cursor,
      patchCount: tok.patches.length,
    });
    cursor += tok.patches.length;
  }

  const tokens = new Float32Array(cursor * TOKEN_STRIDE);
  for (let i = 0; i < local.length; i++) {
    writeWorldTokens(local[i], tokens, local[i].patchStart);
  }

  return {
    roomKey,
    title: built.title,
    lodMode,
    nTokens: cursor,
    tokens,
    objects,
    cameraPos: [camera.position.x, camera.position.y, camera.position.z],
    cameraTarget: [built.cameraTarget.x, built.cameraTarget.y, built.cameraTarget.z],
    built,
    local,
  };
}

/** Build, sample and tokenize a demo room in one call (fresh meshes every time). */
export function tokenizeDemoRoom(roomKey: DemoRoomKey, lodMode: LODMode = 'auto', keepDetail = false): SceneTokenSet {
  const built = buildDemoRoom(roomKey);
  const local = sampleRoomObjects(built, keepDetail);
  return packRoomTokens(roomKey, built, local, lodMode);
}
