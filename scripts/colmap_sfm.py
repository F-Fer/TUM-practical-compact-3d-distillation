"""COLMAP from scratch on the benchmark's pose scenes: the classical SfM baseline next to RoMa v2 + BA and GMR.

Runs in its own environment (.venv-colmap-cuda: pycolmap-cuda12 4.x from PyPI, SIFT and matching on the GPU, the mappers
on the CPU; the main .venv keeps pycolmap 3.10 for VGGT's BA code), see scripts/slurm_colmap.sh. Per scene: the native images (the evaluator's gt_meta.npz image_files, in that
order) -> SIFT (COLMAP defaults: <= 8192 features, longest side <= 3200 px) -> exhaustive matching + geometric
verification -> the incremental mapper and the global mapper (GLOMAP, part of COLMAP since 4.0) from the same
database. One shared camera per scene with COLMAP's RADIAL model (f, cx, cy, k1, k2: the lens model GMR's BA uses);
otherwise COLMAP's defaults (EXIF focal as the prior where the files have it, principal point fixed in BA). refine_pp=1
also refines the shared principal point in the mappers' BA (GMR's camera model; DTU's is ~25 px off the image centre)
and writes to <mapper>_pp/; it reuses the database, so only the mapping runs again.

The largest reconstruction is kept; frames outside it are unregistered (scripts/colmap_score.py counts every pair with
one of them as a failure). Writes per mapper <dst>/<mapper>/scenes/<ds>/<scene>.npz (extrinsics [N, 3, 4] world-to-camera,
identity where unregistered; intrinsics [N, 3, 3] in native pixels; registered [N]; times) and the sparse model in
<dst>/<mapper>/sparse/<ds>/<scene>/. The database is kept in <dst>/db/<ds>/<scene>.db (built in /tmp, copied after
matching), so a rerun or another mapper reuses the features and matches and keeps their measured time.

    .venv-colmap-cuda/bin/python scripts/colmap_sfm.py workspace/evaluation/dvlt workspace/tto/colmap \
        datasets=hiroom,7scenes,scannetpp,dtu64,eth3d mappers=incremental,global [scenes=a,b] [device=auto|cpu|cuda]
"""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import pycolmap

DEFAULTS = {
    "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d",
    "mappers": "incremental,global",
    "scenes": "",  # comma-separated scene names (relative to the dataset dir); empty: all
    "camera_model": "RADIAL",
    "device": "auto",
    "max_features": 8192,  # COLMAP's default
    "max_image_size": 3200,  # COLMAP's default
    "refine_pp": 0,  # 1: refine the shared principal point in the mappers' BA (COLMAP's default: fixed at the centre)
}


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        k, v = a.split("=", 1)
        if k not in cfg:
            sys.exit(f"unknown option {k}")
        cfg[k] = type(cfg[k])(v)
    return cfg


def val(x):
    return x() if callable(x) else x


def scene_dirs(src, ds):
    root = os.path.join(src, "model_results", ds)
    return sorted(os.path.relpath(os.path.dirname(p), root) for p, _, _ in os.walk(root) if os.path.basename(p) == "unposed")


def extract_and_match(files, db, cfg, dev):
    """Features and matches into db; returns (image dir with the linked files, names in frame order, times)."""
    img_dir = tempfile.mkdtemp(prefix="colmap_img_")
    names = []
    for i, f in enumerate(files):
        n = f"{i:04d}{os.path.splitext(f)[1].lower()}"
        os.symlink(os.path.abspath(f), os.path.join(img_dir, n))
        names.append(n)
    if os.path.exists(db):
        return img_dir, names, None
    tmp_db = os.path.join(tempfile.mkdtemp(prefix="colmap_db_"), "database.db")
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = cfg["camera_model"]
    eo = pycolmap.FeatureExtractionOptions()
    eo.sift.max_num_features = cfg["max_features"]
    eo.max_image_size = cfg["max_image_size"]
    t0 = time.perf_counter()
    pycolmap.extract_features(tmp_db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro,
                              extraction_options=eo, device=dev)
    t1 = time.perf_counter()
    pycolmap.match_exhaustive(tmp_db, device=dev)
    t2 = time.perf_counter()
    os.makedirs(os.path.dirname(db), exist_ok=True)
    shutil.copy(tmp_db, db + ".part")
    os.replace(db + ".part", db)
    shutil.rmtree(os.path.dirname(tmp_db), ignore_errors=True)
    return img_dir, names, {"feat_s": t1 - t0, "match_s": t2 - t1}


def run_mapper(mapper, db, img_dir, out_dir, refine_pp):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()
    if mapper == "incremental":
        o = pycolmap.IncrementalPipelineOptions()
        o.ba_refine_principal_point = bool(refine_pp)
        recs = pycolmap.incremental_mapping(db, img_dir, out_dir, options=o)
    elif mapper == "global":
        o = pycolmap.GlobalPipelineOptions()
        o.mapper.bundle_adjustment.refine_principal_point = bool(refine_pp)
        recs = pycolmap.global_mapping(db, img_dir, out_dir, options=o)
    else:
        sys.exit(f"unknown mapper {mapper}")
    return dict(recs), time.perf_counter() - t0


def poses(rec, names):
    N = len(names)
    ext = np.tile(np.eye(4)[:3], (N, 1, 1))
    K = np.tile(np.eye(3), (N, 1, 1))
    reg = np.zeros(N, bool)
    params = {}
    if rec is None:
        return ext, K, reg, params
    idx = {n: i for i, n in enumerate(names)}
    for im in rec.images.values():
        if not val(im.has_pose) or im.name not in idx:
            continue
        i = idx[im.name]
        ext[i] = np.asarray(val(im.cam_from_world).matrix())
        cam = rec.cameras[im.camera_id]
        K[i] = cam.calibration_matrix()
        reg[i] = True
        params = {"model": cam.model_name, "params": [float(p) for p in cam.params], "width": int(cam.width), "height": int(cam.height)}
    return ext, K, reg, params


def main():
    src, dst, cfg = sys.argv[1], sys.argv[2], parse(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)
    os.makedirs(dst, exist_ok=True)
    json.dump({**cfg, "pycolmap": pycolmap.__version__}, open(os.path.join(dst, f"colmap_config{'_pp' if cfg['refine_pp'] else ''}.json"), "w"), indent=2)
    dev = getattr(pycolmap.Device, cfg["device"])
    mappers = [m for m in cfg["mappers"].split(",") if m]
    tag = {m: m + ("_pp" if cfg["refine_pp"] else "") for m in mappers}  # output directory per mapper
    only = set(s for s in cfg["scenes"].split(",") if s)
    print(f"[colmap] pycolmap {pycolmap.__version__} cuda {pycolmap.has_cuda} device {cfg['device']} mappers {mappers}")
    for ds in [d for d in cfg["datasets"].split(",") if d]:
        for scene in scene_dirs(src, ds):
            if only and scene not in only:
                continue
            outs = {m: os.path.join(dst, tag[m], "scenes", ds, scene + ".npz") for m in mappers}
            todo = [m for m in mappers if not os.path.exists(outs[m])]
            if not todo:
                continue
            gt = np.load(os.path.join(src, "model_results", ds, scene, "unposed", "exports", "gt_meta.npz"), allow_pickle=True)
            files = [str(f) for f in gt["image_files"]]
            db = os.path.join(dst, "db", ds, scene + ".db")
            tj = db + ".json"
            img_dir, names, times = extract_and_match(files, db, cfg, dev)
            if times is not None:
                json.dump(times, open(tj, "w"))
            times = json.load(open(tj))
            for m in todo:
                sp = os.path.join(dst, tag[m], "sparse", ds, scene)
                shutil.rmtree(sp, ignore_errors=True)
                try:
                    recs, map_s = run_mapper(m, db, img_dir, sp, cfg["refine_pp"])
                except Exception as e:  # a mapper error counts as no reconstruction
                    print(f"[colmap] {m} {ds} {scene} FAILED {e!r}")
                    recs, map_s = {}, float("nan")
                best = max(recs.values(), key=lambda r: val(r.num_reg_images), default=None)
                ext, K, reg, cam = poses(best, names)
                info = {**times, "map_s": map_s, "opt_s": times["feat_s"] + times["match_s"] + map_s, "num_models": len(recs),
                        "num_reg": int(reg.sum()), "num_frames": len(names), "reg_rate": float(reg.mean()),
                        "num_points3D": int(val(best.num_points3D)) if best is not None else 0}
                os.makedirs(os.path.dirname(outs[m]), exist_ok=True)
                np.savez(outs[m], extrinsics=ext.astype(np.float64), intrinsics=K, registered=reg, info=json.dumps({**info, "camera": cam}))
                print(f"[colmap] {tag[m]:14s} {ds} {scene}: registered {reg.sum()}/{len(names)} in {len(recs)} model(s), "
                      f"feat {times['feat_s']:.1f} match {times['match_s']:.1f} map {map_s:.1f} s, cam {cam.get('params', [])[:3]}")
            shutil.rmtree(img_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
