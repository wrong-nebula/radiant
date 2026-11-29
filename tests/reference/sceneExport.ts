/**
 * Reference-scene definitions and geometry export for path-traced ground truth.
 *
 * Every reference scene is one of the playable demo rooms (optionally with the same live edits the
 * Playwright audit performs), tokenized exactly like the viewer does. The exporter emits:
 *   - the world-space triangle soup the patches were clustered from (per-face material),
 *   - per-LOD patch tables (tokens + triangle membership CDFs) for patch-level references,
 *   - a camera G-buffer (visible surface point + shading normal per pixel) for image-space references.
 */

import * as THREE from 'three/webgpu';
import type { LODMode, LocalObjectTokens, PatchLOD } from '../../src/radiant/patchSampler.ts';
import { extractMaterialProps } from '../../src/radiant/patchSampler.ts';
import {
  DEMO_CAMERA_FAR,
  DEMO_CAMERA_FOV_DEG,
  DEMO_CAMERA_NEAR,
  type DemoRoomKey,
  type SceneTokenSet,
  buildDemoRoom,
  packRoomTokens,
  sampleRoomObjects,
} from '../../src/viewer/sceneTokens.ts';
import type { RoomBuildResult } from '../../src/viewer/rooms.ts';

export interface ReferenceSceneDef {
  key: string;
  room: DemoRoomKey;
  description: string;
  lods: LODMode[];
  /** Live edit applied after the room is loaded (mirrors scripts/playwright_audit.py). */
  edit?: (built: RoomBuildResult) => void;
}

const ALL_LODS: LODMode[] = ['auto', 'fixed32', 'eco', 'hero'];

function findMesh(built: RoomBuildResult, name: string): THREE.Mesh {
  const spec = built.objects.find((o) => o.name === name);
  if (!spec) throw new Error(`Object "${name}" not found in room "${built.title}"`);
  return spec.mesh;
}

export const REFERENCE_SCENES: ReferenceSceneDef[] = [
  { key: 'cornell', room: 'cornell', description: 'Room 1: Classic Cornell Color-Bleed Box', lods: ALL_LODS },
  { key: 'vaulted_gallery', room: 'vaulted_gallery', description: 'Room 2: Vaulted Brutalist Gallery with Skylight', lods: ALL_LODS },
  { key: 'l_corridor', room: 'l_corridor', description: 'Room 3: L-Corridor, doorway open', lods: ALL_LODS },
  { key: 'studio_showcase', room: 'studio_showcase', description: 'Room 4: Studio Showcase', lods: ALL_LODS },
  {
    key: 'cornell_shifted',
    room: 'cornell',
    description: 'Room 1 after the audit edit: crimson wall moved +0.85 m, emerald wall recoloured cobalt',
    lods: ['auto', 'fixed32'],
    edit: (built) => {
      findMesh(built, 'Crimson Left Wall').position.x += 0.85;
      const mat = findMesh(built, 'Emerald Right Wall').material as THREE.MeshStandardNodeMaterial;
      mat.color.copy(new THREE.Color('#1a47db'));
    },
  },
  {
    key: 'l_corridor_occluded',
    room: 'l_corridor',
    description: 'Room 3 after the audit edit: sliding door moved +1.65 m to block the doorway',
    lods: ['auto', 'fixed32'],
    edit: (built) => {
      findMesh(built, 'Sliding Occluder Door').position.z += 1.65;
    },
  },
];

export interface BuiltReferenceScene {
  def: ReferenceSceneDef;
  built: RoomBuildResult;
  local: LocalObjectTokens[];
}

/** Build a reference scene: load the room (viewer LOD state), then apply its live edit. */
export function buildReferenceScene(def: ReferenceSceneDef): BuiltReferenceScene {
  const built = buildDemoRoom(def.room);
  const local = sampleRoomObjects(built, true);
  if (def.edit) {
    // The viewer selects LODs on room load before any edit; reproduce that hysteresis state first.
    packRoomTokens(def.room, built, local, 'auto');
    def.edit(built);
    for (const o of built.objects) o.mesh.updateMatrixWorld(true);
  }
  return { def, built, local };
}

/** Token set for one LOD mode (mutates `scene.local` LOD state exactly like the viewer). */
export function tokenizeReferenceScene(scene: BuiltReferenceScene, lodMode: LODMode): SceneTokenSet {
  if (!scene.def.edit) {
    // Fresh room load in this LOD mode: the viewer starts every object at LOD 32.
    for (const tok of scene.local) {
      tok.activeLod = 32;
      tok.patches = tok.lods?.[32] ?? tok.patches;
    }
  }
  return packRoomTokens(scene.def.room, scene.built, scene.local, lodMode);
}

export interface SceneGeometry {
  nFaces: number;
  verts: Float32Array; // [F*3, 3] world-space triangle soup
  faceNormals: Float32Array; // [F, 3] geometric normals
  faceAlbedo: Float32Array; // [F, 3]
  faceRoughness: Float32Array; // [F]
  faceMetallic: Float32Array; // [F]
  faceEmission: Float32Array; // [F, 3]
  faceObject: Int32Array; // [F]
  faceArea: Float32Array; // [F] world-space area
  objectFaceStart: Int32Array; // [nObjects + 1]
}

const _v = new THREE.Vector3();

export function exportSceneGeometry(scene: BuiltReferenceScene): SceneGeometry {
  let nFaces = 0;
  for (const tok of scene.local) {
    if (!tok.detail) throw new Error('exportSceneGeometry requires sampleRoomObjects(..., keepDetail = true)');
    nFaces += tok.detail.triCount;
  }
  const g: SceneGeometry = {
    nFaces,
    verts: new Float32Array(nFaces * 9),
    faceNormals: new Float32Array(nFaces * 3),
    faceAlbedo: new Float32Array(nFaces * 3),
    faceRoughness: new Float32Array(nFaces),
    faceMetallic: new Float32Array(nFaces),
    faceEmission: new Float32Array(nFaces * 3),
    faceObject: new Int32Array(nFaces),
    faceArea: new Float32Array(nFaces),
    objectFaceStart: new Int32Array(scene.local.length + 1),
  };
  let f = 0;
  for (let o = 0; o < scene.local.length; o++) {
    const tok = scene.local[o];
    const det = tok.detail!;
    const mesh = tok.mesh;
    mesh.updateWorldMatrix(true, false);
    const mw = mesh.matrixWorld;
    const mat = extractMaterialProps(mesh);
    g.objectFaceStart[o] = f;
    for (let t = 0; t < det.triCount; t++, f++) {
      const src = t * 9;
      const dst = f * 9;
      for (let c = 0; c < 3; c++) {
        _v.set(det.triVerts[src + c * 3], det.triVerts[src + c * 3 + 1], det.triVerts[src + c * 3 + 2]).applyMatrix4(mw);
        g.verts[dst + c * 3] = _v.x;
        g.verts[dst + c * 3 + 1] = _v.y;
        g.verts[dst + c * 3 + 2] = _v.z;
      }
      const ax = g.verts[dst], ay = g.verts[dst + 1], az = g.verts[dst + 2];
      const e1x = g.verts[dst + 3] - ax, e1y = g.verts[dst + 4] - ay, e1z = g.verts[dst + 5] - az;
      const e2x = g.verts[dst + 6] - ax, e2y = g.verts[dst + 7] - ay, e2z = g.verts[dst + 8] - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const len = Math.hypot(nx, ny, nz);
      g.faceArea[f] = 0.5 * len;
      if (len > 1e-20) {
        g.faceNormals[f * 3] = nx / len;
        g.faceNormals[f * 3 + 1] = ny / len;
        g.faceNormals[f * 3 + 2] = nz / len;
      } else {
        g.faceNormals[f * 3 + 1] = 1;
      }
      g.faceAlbedo.set(mat.albedo, f * 3);
      g.faceRoughness[f] = mat.roughness;
      g.faceMetallic[f] = mat.metallic;
      g.faceEmission.set(mat.emission, f * 3);
      g.faceObject[f] = o;
    }
  }
  g.objectFaceStart[scene.local.length] = f;
  return g;
}

export interface PatchTables {
  nPatches: number;
  tokens: Float32Array; // [P, 21]
  patchObject: Int32Array; // [P]
  triOffsets: Int32Array; // [P]
  triCounts: Int32Array; // [P]
  triIndices: Int32Array; // [sum(counts)] indices into the scene face list
  triCdf: Float32Array; // [sum(counts)] per-patch cumulative area CDF ending at 1
  facePatch: Int32Array; // [F] patch index owning each face under this LOD assignment
}

export function exportPatchTables(scene: BuiltReferenceScene, set: SceneTokenSet, geo: SceneGeometry): PatchTables {
  const P = set.nTokens;
  const patchObject = new Int32Array(P);
  const triCounts = new Int32Array(P);
  const facePatch = new Int32Array(geo.nFaces).fill(-1);
  for (let o = 0; o < scene.local.length; o++) {
    const tok = scene.local[o];
    const lod = tok.activeLod as PatchLOD;
    const labels = tok.detail!.labels[lod];
    if (!labels) throw new Error(`Missing clustering labels for LOD ${lod}`);
    const f0 = geo.objectFaceStart[o];
    for (let k = 0; k < tok.patches.length; k++) patchObject[tok.patchStart + k] = o;
    for (let t = 0; t < labels.length; t++) {
      const p = tok.patchStart + labels[t];
      facePatch[f0 + t] = p;
      triCounts[p]++;
    }
  }
  const triOffsets = new Int32Array(P);
  let total = 0;
  for (let p = 0; p < P; p++) {
    triOffsets[p] = total;
    total += triCounts[p];
  }
  const triIndices = new Int32Array(total);
  const triCdf = new Float32Array(total);
  const cursor = triOffsets.slice();
  for (let f = 0; f < geo.nFaces; f++) {
    const p = facePatch[f];
    if (p >= 0) triIndices[cursor[p]++] = f;
  }
  for (let p = 0; p < P; p++) {
    let area = 0;
    for (let k = 0; k < triCounts[p]; k++) area += geo.faceArea[triIndices[triOffsets[p] + k]];
    let acc = 0;
    for (let k = 0; k < triCounts[p]; k++) {
      acc += geo.faceArea[triIndices[triOffsets[p] + k]];
      triCdf[triOffsets[p] + k] = area > 0 ? acc / area : (k + 1) / triCounts[p];
    }
    if (triCounts[p] > 0) triCdf[triOffsets[p] + triCounts[p] - 1] = 1;
  }
  return { nPatches: P, tokens: set.tokens, patchObject, triOffsets, triCounts, triIndices, triCdf, facePatch };
}

export interface GBuffer {
  width: number;
  height: number;
  nPixels: number; // pixels that hit a non-emitter surface
  pixIndex: Int32Array; // [M] y * width + x
  pixPos: Float32Array; // [M, 3] world position
  pixNormal: Float32Array; // [M, 3] world shading normal (what the TSL node shades with)
  pixGeoNormal: Float32Array; // [M, 3] world geometric normal
  pixObject: Int32Array; // [M]
  pixAlbedo: Float32Array; // [M, 3]
  coverage: { hit: number; emitter: number; miss: number };
}

/** Primary visibility through the room's default camera, honouring FrontSide culling like the renderer. */
export function renderGBuffer(scene: BuiltReferenceScene, width: number, height: number): GBuffer {
  const { built } = scene;
  const camera = new THREE.PerspectiveCamera(DEMO_CAMERA_FOV_DEG, width / height, DEMO_CAMERA_NEAR, DEMO_CAMERA_FAR);
  camera.position.copy(built.cameraPos);
  camera.lookAt(built.cameraTarget);
  camera.updateMatrixWorld(true);
  camera.updateProjectionMatrix();

  const meshes = built.objects.map((o) => o.mesh);
  const objectOf = new Map<THREE.Object3D, number>();
  const normalMats: THREE.Matrix3[] = [];
  meshes.forEach((m, i) => {
    m.updateMatrixWorld(true);
    objectOf.set(m, i);
    normalMats.push(new THREE.Matrix3().getNormalMatrix(m.matrixWorld));
    if (!m.geometry.boundingSphere) m.geometry.computeBoundingSphere();
  });

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const n = new THREE.Vector3();
  const gn = new THREE.Vector3();
  const idx: number[] = [];
  const pos: number[] = [];
  const nrm: number[] = [];
  const gnr: number[] = [];
  const obj: number[] = [];
  const alb: number[] = [];
  let emitter = 0;
  let miss = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      ndc.set(((x + 0.5) / width) * 2 - 1, -(((y + 0.5) / height) * 2 - 1));
      raycaster.setFromCamera(ndc, camera);
      const hits = raycaster.intersectObjects(meshes, false);
      if (hits.length === 0) {
        miss++;
        continue;
      }
      const hit = hits[0];
      const o = objectOf.get(hit.object)!;
      if (built.objects[o].isEmitter) {
        emitter++;
        continue;
      }
      gn.copy(hit.face!.normal).applyMatrix3(normalMats[o]).normalize();
      if (hit.normal) n.copy(hit.normal).applyMatrix3(normalMats[o]).normalize();
      else n.copy(gn);
      // Keep the shading normal on the visible side of the surface.
      if (n.dot(raycaster.ray.direction) > 0) n.negate();
      if (gn.dot(raycaster.ray.direction) > 0) gn.negate();
      const mat = extractMaterialProps(hit.object as THREE.Mesh);
      idx.push(y * width + x);
      pos.push(hit.point.x, hit.point.y, hit.point.z);
      nrm.push(n.x, n.y, n.z);
      gnr.push(gn.x, gn.y, gn.z);
      obj.push(o);
      alb.push(mat.albedo[0], mat.albedo[1], mat.albedo[2]);
    }
  }
  return {
    width,
    height,
    nPixels: idx.length,
    pixIndex: Int32Array.from(idx),
    pixPos: Float32Array.from(pos),
    pixNormal: Float32Array.from(nrm),
    pixGeoNormal: Float32Array.from(gnr),
    pixObject: Int32Array.from(obj),
    pixAlbedo: Float32Array.from(alb),
    coverage: { hit: idx.length, emitter, miss },
  };
}
