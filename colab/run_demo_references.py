"""Path-traced references for every playable demo scene, traced on a Colab GPU with the SAME NVIDIA
Warp patch tracer the network was trained against (`radiant/datagen/warp_tracer.py`).

Inputs  (built locally by `node tests/reference/exportBundle.ts`):
  .cache/reference/scene_bundle.json + scene_bundle.bin

Outputs (downloaded into the repo):
  data/demo_references.npz              patch-level per-bounce Order-1 SH, per-pixel indirect irradiance,
                                        patch-to-patch form-factor matrices
  artifacts/demo_reference_report.json  spp, Monte-Carlo noise of the references, timings, O1 gate re-run

Usage:
  python3 colab/run_demo_references.py [--gpu T4] [--patch-grid 96] [--pixel-grid 32] [--ff-grid 64]
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from colab.session import ManagedColabSession

BUNDLE_DIR = REPO_ROOT / ".cache" / "reference"

REMOTE_CODE = r'''
import hashlib, json, os, subprocess, sys, tarfile, time
import numpy as np

try:
    import warp as wp
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "warp-lang"])
    import warp as wp

WORK = "/content/radiant_ref"
os.makedirs(WORK, exist_ok=True)
with tarfile.open("/content/radiant_src.tar.gz", "r:gz") as tf:
    tf.extractall(WORK)
sys.path.insert(0, WORK)

wp.init()
wp.config.quiet = True
DEVICE = "cuda:0" if wp.get_cuda_device_count() > 0 else "cpu"

from radiant.datagen.warp_tracer import (
    trace_scene_patches_warp,
    _sample_cosine_hemisphere,
    _binary_search_cdf,
    _orthonormal_basis_from_normal,
)
from radiant.datagen.physics_gate import run_o1_physics_gate

PATCH_GRID = __PATCH_GRID__
PIXEL_GRID = __PIXEL_GRID__
FF_GRID = __FF_GRID__
RAYS_PATCH = PATCH_GRID * PATCH_GRID      # per seed (two independent seeds are traced)
RAYS_PIXEL = PIXEL_GRID * PIXEL_GRID      # per seed
RAYS_FF = FF_GRID * FF_GRID
SEEDS = (20261129, 77123411)

t_all = time.perf_counter()
manifest = json.load(open("/content/scene_bundle.json"))
blob = open("/content/scene_bundle.bin", "rb").read()
assert len(blob) == manifest["byteLength"], "bundle size mismatch"
bundle_sha = hashlib.sha256(blob).hexdigest()


def arr(name):
    a = manifest["arrays"][name]
    n = int(np.prod(a["shape"])) if len(a["shape"]) else 1
    return np.frombuffer(blob, dtype=a["dtype"], count=n, offset=a["offset"]).reshape(a["shape"]).copy()


def frisvad(n):
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    sign = np.where(n[:, 2] >= 0.0, 1.0, -1.0)
    a = -1.0 / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.stack([1.0 + sign * n[:, 0] * n[:, 0] * a, sign * b, -sign * n[:, 0]], axis=1)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-20)
    bb = np.cross(n, t)
    bb = bb / np.maximum(np.linalg.norm(bb, axis=1, keepdims=True), 1e-20)
    return t.astype(np.float32), bb.astype(np.float32), n.astype(np.float32)


@wp.kernel
def _form_factor_kernel(
    mesh_id: wp.uint64,
    verts: wp.array(dtype=wp.vec3),
    faces: wp.array(dtype=int),
    face_normals: wp.array(dtype=wp.vec3),
    face_patch: wp.array(dtype=int),
    patch_tri_offsets: wp.array(dtype=int),
    patch_tri_counts: wp.array(dtype=int),
    patch_tri_indices: wp.array(dtype=int),
    patch_tri_cdf: wp.array(dtype=float),
    patch_pos: wp.array(dtype=wp.vec3),
    patch_T: wp.array(dtype=wp.vec3),
    patch_B: wp.array(dtype=wp.vec3),
    patch_N: wp.array(dtype=wp.vec3),
    n_patches: int,
    rays_per_patch: int,
    max_t: float,
    seed: int,
    out_ff: wp.array(dtype=float),
    out_lost: wp.array(dtype=float),
):
    # First path segment of the reference tracer (identical origin / direction sampling), binned by the
    # patch that owns the hit face: F[i, j] = P(cosine-weighted ray leaving patch i lands on patch j).
    tid = wp.tid()
    p_idx = tid // rays_per_patch
    r_idx = tid - p_idx * rays_per_patch
    if p_idx >= n_patches:
        return
    rng = wp.rand_init(seed, tid)
    pT = patch_T[p_idx]
    pB = patch_B[p_idx]
    pN = patch_N[p_idx]
    tri_count = patch_tri_counts[p_idx]
    ro = patch_pos[p_idx]
    surf_n = pN
    if tri_count > 0:
        off = patch_tri_offsets[p_idx]
        u_tri = wp.randf(rng)
        slot = _binary_search_cdf(patch_tri_cdf, off, tri_count, u_tri)
        f_idx = patch_tri_indices[slot]
        v0 = verts[faces[f_idx * 3 + 0]]
        v1 = verts[faces[f_idx * 3 + 1]]
        v2 = verts[faces[f_idx * 3 + 2]]
        r1 = wp.sqrt(wp.randf(rng))
        r2 = wp.randf(rng)
        ro = v0 * (1.0 - r1) + v1 * (r1 * (1.0 - r2)) + v2 * (r1 * r2)
        fn = face_normals[f_idx]
        if wp.dot(fn, pN) > 0.1:
            surf_n = fn
        else:
            surf_n = pN
    grid = int(wp.sqrt(float(rays_per_patch)))
    if grid * grid == rays_per_patch and grid > 1:
        gx = r_idx % grid
        gy = r_idx // grid
        u1 = (float(gx) + wp.randf(rng)) / float(grid)
        u2 = (float(gy) + wp.randf(rng)) / float(grid)
    else:
        u1 = wp.randf(rng)
        u2 = wp.randf(rng)
    rd0 = _sample_cosine_hemisphere(u1, u2, pT, pB, pN)
    if wp.dot(rd0, surf_n) <= 0.02:
        st, sb = _orthonormal_basis_from_normal(surf_n)
        rd0 = _sample_cosine_hemisphere(u1, u2, st, sb, surf_n)
    w = 1.0 / float(rays_per_patch)
    q = wp.mesh_query_ray(mesh_id, ro + surf_n * 2.0e-3, rd0, max_t)
    if not q.result:
        wp.atomic_add(out_lost, p_idx * 2 + 0, w)     # escaped the scene
        return
    if wp.dot(rd0, face_normals[q.face]) > 0.0:
        wp.atomic_add(out_lost, p_idx * 2 + 1, w)     # absorbed on a back face
        return
    wp.atomic_add(out_ff, p_idx * n_patches + face_patch[q.face], w)


def trace_form_factors(geo, lod, seed):
    P = lod["tokens"].shape[0]
    verts_wp = wp.array(geo["verts"], dtype=wp.vec3, device=DEVICE)
    faces_wp = wp.array(geo["faces"].reshape(-1), dtype=int, device=DEVICE)
    mesh = wp.Mesh(points=verts_wp, indices=faces_wp)
    out_ff = wp.zeros(P * P, dtype=float, device=DEVICE)
    out_lost = wp.zeros(P * 2, dtype=float, device=DEVICE)
    tok = lod["tokens"]
    wp.launch(
        _form_factor_kernel,
        dim=P * RAYS_FF,
        inputs=[
            mesh.id, verts_wp, faces_wp,
            wp.array(geo["face_normals"], dtype=wp.vec3, device=DEVICE),
            wp.array(lod["face_patch"], dtype=int, device=DEVICE),
            wp.array(lod["patch_tri_offsets"], dtype=int, device=DEVICE),
            wp.array(lod["patch_tri_counts"], dtype=int, device=DEVICE),
            wp.array(lod["patch_tri_indices"], dtype=int, device=DEVICE),
            wp.array(lod["patch_tri_cdf"], dtype=float, device=DEVICE),
            wp.array(np.ascontiguousarray(tok[:, 0:3]), dtype=wp.vec3, device=DEVICE),
            wp.array(np.ascontiguousarray(tok[:, 3:6]), dtype=wp.vec3, device=DEVICE),
            wp.array(np.ascontiguousarray(tok[:, 6:9]), dtype=wp.vec3, device=DEVICE),
            wp.array(np.ascontiguousarray(tok[:, 9:12]), dtype=wp.vec3, device=DEVICE),
            P, RAYS_FF, 1.0e4, seed, out_ff, out_lost,
        ],
        device=DEVICE,
    )
    wp.synchronize()
    return out_ff.numpy().reshape(P, P).astype(np.float32), out_lost.numpy().reshape(P, 2).astype(np.float32)


def trace_patches(geo, lod, rays, seed):
    tok = lod["tokens"]
    return trace_scene_patches_warp(
        verts=geo["verts"], faces=geo["faces"], face_normals=geo["face_normals"],
        face_albedo=geo["face_albedo"], face_roughness=geo["face_roughness"],
        face_metallic=geo["face_metallic"], face_emission=geo["face_emission"],
        patch_tri_offsets=lod["patch_tri_offsets"], patch_tri_counts=lod["patch_tri_counts"],
        patch_tri_indices=lod["patch_tri_indices"], patch_tri_cdf=lod["patch_tri_cdf"],
        patch_pos=np.ascontiguousarray(tok[:, 0:3]), patch_T=np.ascontiguousarray(tok[:, 3:6]),
        patch_B=np.ascontiguousarray(tok[:, 6:9]), patch_N=np.ascontiguousarray(tok[:, 9:12]),
        rays_per_patch=rays, max_bounces=3, seed=seed, device=DEVICE, per_bounce=True,
    )


def trace_points(geo, pos, nrm, rays, seed, chunk=16384):
    """Per-point per-bounce indirect irradiance (points behave as zero-area patches)."""
    out = np.zeros((pos.shape[0], 36), dtype=np.float32)
    T, B, N = frisvad(nrm.astype(np.float64))
    for s in range(0, pos.shape[0], chunk):
        e = min(pos.shape[0], s + chunk)
        m = e - s
        out[s:e] = trace_scene_patches_warp(
            verts=geo["verts"], faces=geo["faces"], face_normals=geo["face_normals"],
            face_albedo=geo["face_albedo"], face_roughness=geo["face_roughness"],
            face_metallic=geo["face_metallic"], face_emission=geo["face_emission"],
            patch_tri_offsets=np.zeros(m, np.int32), patch_tri_counts=np.zeros(m, np.int32),
            patch_tri_indices=np.zeros(1, np.int32), patch_tri_cdf=np.ones(1, np.float32),
            patch_pos=np.ascontiguousarray(pos[s:e]), patch_T=T[s:e], patch_B=B[s:e], patch_N=N[s:e],
            rays_per_patch=rays, max_bounces=3, seed=seed + s, device=DEVICE, per_bounce=True,
        )
    return out


def tonemap(x):
    v = np.maximum(x, 0.0)
    return np.power(np.clip(v / (1.0 + v), 0.0, 1.0), 1.0 / 2.2)


def psnr_tm(a, b):
    mse = float(np.mean((tonemap(a) - tonemap(b)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


# ---------------------------------------------------------------------------------------------
# 0. Re-run the O1 physics gate on this very session (white furnace, bounce-0 exclusion, Cornell).
# ---------------------------------------------------------------------------------------------
t0 = time.perf_counter()
o1 = run_o1_physics_gate(device=DEVICE, out_path=None)
o1_sec = time.perf_counter() - t0
print(f"[ref] O1 physics gate re-run on {DEVICE}: passed={o1.get('passed')} ({o1_sec:.1f}s)", flush=True)

out = {}
report = {
    "kind": "RADIANT_DEMO_SCENE_REFERENCES",
    "tracer": "radiant/datagen/warp_tracer.py::trace_scene_patches_warp (NVIDIA Warp BVH, 3 bounces, bounce 0 excluded)",
    "device": DEVICE,
    "warp_version": str(getattr(wp.config, "version", "unknown")),
    "bundle_sha256": bundle_sha,
    "rays_per_patch_total": RAYS_PATCH * len(SEEDS),
    "rays_per_pixel_total": RAYS_PIXEL * len(SEEDS),
    "rays_per_patch_form_factor": RAYS_FF,
    "seeds": list(SEEDS),
    "o1_physics_gate_rerun": o1,
    "scenes": {},
}

for key, meta in manifest["scenes"].items():
    ts = time.perf_counter()
    F = meta["nFaces"]
    geo = {
        "verts": arr(f"{key}/verts").astype(np.float32),
        "faces": np.arange(F * 3, dtype=np.int32).reshape(F, 3),
        "face_normals": arr(f"{key}/face_normals"),
        "face_albedo": arr(f"{key}/face_albedo"),
        "face_roughness": arr(f"{key}/face_roughness"),
        "face_metallic": arr(f"{key}/face_metallic"),
        "face_emission": arr(f"{key}/face_emission"),
    }
    srep = {"lods": {}, "n_faces": F}
    for lod_name in meta["lods"].keys():
        pre = f"{key}/lod/{lod_name}"
        lod = {n: arr(f"{pre}/{n}") for n in (
            "tokens", "patch_object", "patch_tri_offsets", "patch_tri_counts",
            "patch_tri_indices", "patch_tri_cdf", "face_patch")}
        a = trace_patches(geo, lod, RAYS_PATCH, SEEDS[0])
        b = trace_patches(geo, lod, RAYS_PATCH, SEEDS[1])
        ref = 0.5 * (a + b)
        tot_a = a[:, 0:12] + a[:, 12:24] + a[:, 24:36]
        tot_b = b[:, 0:12] + b[:, 12:24] + b[:, 24:36]
        out[f"{pre}/tokens"] = lod["tokens"].astype(np.float32)
        out[f"{pre}/patch_object"] = lod["patch_object"].astype(np.int16)
        out[f"{pre}/ref_sh36"] = ref.astype(np.float32)
        lrep = {
            "n_patches": int(ref.shape[0]),
            "empty_patches": int((lod["patch_tri_counts"] == 0).sum()),
            # PSNR between the two independent half-sample estimates: the averaged reference is ~3 dB better.
            "half_vs_half_i0_psnr_db": round(psnr_tm(tot_a[:, 0:3], tot_b[:, 0:3]), 2),
            "half_vs_half_i0_rmse": float(np.sqrt(np.mean((tot_a[:, 0:3] - tot_b[:, 0:3]) ** 2))),
            "mean_i0_total": [float(x) for x in (ref[:, 0:3] + ref[:, 12:15] + ref[:, 24:27]).mean(axis=0)],
        }
        if lod_name in ("auto", "fixed32"):
            ff, lost = trace_form_factors(geo, lod, SEEDS[0])
            out[f"{pre}/form_factors"] = ff
            out[f"{pre}/ff_lost"] = lost
            lrep["form_factor_row_sum_max"] = float((ff.sum(axis=1) + lost.sum(axis=1)).max())
            lrep["form_factor_row_sum_min"] = float((ff.sum(axis=1) + lost.sum(axis=1)).min())
            lrep["form_factor_escape_mean"] = float(lost[:, 0].mean())
            lrep["form_factor_backface_mean"] = float(lost[:, 1].mean())
        srep["lods"][lod_name] = lrep

    pos = arr(f"{key}/pix/pos")
    nrm = arr(f"{key}/pix/normal")
    idx = arr(f"{key}/pix/index")
    pa = trace_points(geo, pos, nrm, RAYS_PIXEL, SEEDS[0])
    pb = trace_points(geo, pos, nrm, RAYS_PIXEL, SEEDS[1])
    pix = 0.5 * (pa + pb)
    i0 = np.concatenate([pix[:, 0:3], pix[:, 12:15], pix[:, 24:27]], axis=1)   # [M, 9] per-bounce I0 RGB
    ta = pa[:, 0:3] + pa[:, 12:15] + pa[:, 24:27]
    tb = pb[:, 0:3] + pb[:, 12:15] + pb[:, 24:27]
    out[f"{key}/pix/index"] = idx.astype(np.int32)
    out[f"{key}/pix/i0_bounces"] = i0.astype(np.float16)
    gb_hash = hashlib.sha256()
    for nme in ("index", "pos", "normal", "object"):
        a_ = manifest["arrays"][f"{key}/pix/{nme}"]
        gb_hash.update(blob[a_["offset"]:a_["offset"] + a_["bytes"]])
    srep["pixels"] = {
        "n_pixels": int(pos.shape[0]),
        "width": meta["camera"]["width"],
        "height": meta["camera"]["height"],
        "gbuffer_sha256": gb_hash.hexdigest(),
        "half_vs_half_i0_psnr_db": round(psnr_tm(ta, tb), 2),
        "half_vs_half_i0_rmse": float(np.sqrt(np.mean((ta - tb) ** 2))),
        "mean_i0_total": [float(x) for x in (i0[:, 0:3] + i0[:, 3:6] + i0[:, 6:9]).mean(axis=0)],
    }
    srep["camera"] = meta["camera"]
    srep["description"] = meta["description"]
    srep["seconds"] = round(time.perf_counter() - ts, 2)
    report["scenes"][key] = srep
    print(f"[ref] {key}: lods={list(meta['lods'].keys())} pixels={pos.shape[0]} "
          f"patch half-vs-half PSNR={[v['half_vs_half_i0_psnr_db'] for v in srep['lods'].values()]} "
          f"pixel half-vs-half PSNR={srep['pixels']['half_vs_half_i0_psnr_db']} ({srep['seconds']}s)", flush=True)

report["total_seconds"] = round(time.perf_counter() - t_all, 2)
np.savez_compressed("/content/demo_references.npz", **out)
json.dump(report, open("/content/demo_reference_report.json", "w"), indent=2)
print(f"[ref] DONE total={report['total_seconds']}s npz={os.path.getsize('/content/demo_references.npz') / 1e6:.2f} MB", flush=True)
print("REF_JOB_OK", flush=True)
'''


def _make_source_tarball(tar_path: Path) -> None:
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted((REPO_ROOT / "radiant").rglob("*.py")):
            tf.add(p, arcname=str(p.relative_to(REPO_ROOT)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Trace demo-scene references on a Colab GPU")
    ap.add_argument("--gpu", default="T4")
    ap.add_argument("--patch-grid", type=int, default=96, help="sqrt(rays per patch) per seed (2 seeds)")
    ap.add_argument("--pixel-grid", type=int, default=32, help="sqrt(rays per pixel) per seed (2 seeds)")
    ap.add_argument("--ff-grid", type=int, default=64, help="sqrt(rays per patch) for form factors")
    args = ap.parse_args()

    bundle_json = BUNDLE_DIR / "scene_bundle.json"
    bundle_bin = BUNDLE_DIR / "scene_bundle.bin"
    if not bundle_json.exists() or not bundle_bin.exists():
        raise SystemExit("Missing scene bundle; run `node tests/reference/exportBundle.ts` first")

    code = (
        REMOTE_CODE.replace("__PATCH_GRID__", str(args.patch_grid))
        .replace("__PIXEL_GRID__", str(args.pixel_grid))
        .replace("__FF_GRID__", str(args.ff_grid))
    )
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / "radiant_src.tar.gz"
        _make_source_tarball(tar_path)
        with ManagedColabSession(gpu=args.gpu, fallback_gpus=("L4",), notes="demo_scene_references") as sess:
            sess.upload(tar_path, "/content/radiant_src.tar.gz")
            sess.upload(bundle_json, "/content/scene_bundle.json")
            sess.upload(bundle_bin, "/content/scene_bundle.bin")
            out = sess.exec_code(code, timeout=2400, stream=True)
            if "REF_JOB_OK" not in out:
                raise SystemExit("Remote reference job did not complete")
            sess.download("/content/demo_references.npz", REPO_ROOT / "data" / "demo_references.npz")
            sess.download("/content/demo_reference_report.json", REPO_ROOT / "artifacts" / "demo_reference_report.json")

    rep = json.loads((REPO_ROOT / "artifacts" / "demo_reference_report.json").read_text())
    print(f"[colab] references traced on {rep['device']} in {rep['total_seconds']}s; "
          f"O1 re-run passed={rep['o1_physics_gate_rerun'].get('passed')}", flush=True)


if __name__ == "__main__":
    main()
