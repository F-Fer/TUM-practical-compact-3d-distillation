"""GLUEMAP (third_party/gluemap: colmap/gluemap, Pan, Schönberger, Pollefeys, CVPR 2026, "Global Structure-from-Motion
Meets Feedforward Reconstruction") on the benchmark's pose scenes: the "global SfM on top of a feed-forward model"
baseline next to GMR, RoMa v2 + BA and COLMAP.

GLUEMAP per scene: SALAD retrieval graph -> Doppelgangers++ (MASt3R) pair check -> the feed-forward backbone (Pi3 by
default) on local star configurations at 518 px -> rotation / intrinsics / similarity averaging and global BA ->
SIFT track snapping and augmented BA (COLMAP sparse model in <work>/gluemap_aba). Its defaults (configs/base.yaml:
SIMPLE_PINHOLE, one camera per image size) except on ETH3D, whose raw fisheye DSLR images get a RADIAL camera as in
the COLMAP baseline (option camera_model), run through its own run_single_dataset with the models loaded once;
nothing in third_party/gluemap is changed.

Runs in the GLUEMAP env (scripts/setup_gluemap.sh), see scripts/slurm_gluemap.sh. Writes, like scripts/colmap_sfm.py
(scored by scripts/colmap_score.py: a pair with an unregistered frame counts as a failure), <dst>/scenes/<ds>/<scene>.npz
(extrinsics [N, 3, 4] world-to-camera, identity where unregistered; intrinsics; registered [N]; info with opt_s = the
scene's wall time without model loading, after one untimed warm-up scene, and the stage times) and the work dir
<dst>/sparse/<ds>/<scene> (GLUEMAP's final sparse model; with keep_work=1 its whole work dir <dst>/work/<ds>/<scene>,
which is otherwise deleted; it is also deleted before a scene runs, so every scene is timed from scratch).

    $GLUEMAP_ENV/bin/python scripts/gluemap_run.py workspace/evaluation/dvlt workspace/tto/gluemap/pi3 \
        datasets=hiroom,7scenes,scannetpp,dtu64,eth3d [scenes=a,b] [model=pi3] [ckpt=/scratch/.../checkpoints]
"""
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# GLUEMAP targets torch 2.4, where torch.load unpickles anything; since torch 2.6 it defaults to weights_only=True,
# which refuses the official Doppelgangers++ / SALAD checkpoints (pickled argparse objects)
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
GLUEMAP = os.path.join(REPO, "third_party", "gluemap")
sys.path.insert(0, GLUEMAP)  # its `thirdparty` package (path_to_thirdparty) is not installed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pycolmap  # noqa: E402

import gluemap_ours  # noqa: E402
from colmap_sfm import poses, scene_dirs, val  # noqa: E402

DEFAULTS = {
    "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d",
    "scenes": "",  # comma-separated scene names (relative to the dataset dir); empty: all
    "model": "pi3",  # GLUEMAP's chosen_model (pi3 = its default), or one of ours: dvlt, da3-small (gluemap_ours.py)
    "ckpt": "/scratch/vc17/pr26rb00/gluemap/checkpoints",
    "warmup": 1,  # run the first scene once untimed (CUDA / cuDNN set-up, torch.hub, first-call costs)
    "keep_work": 0,  # 1: keep GLUEMAP's work dir (databases, ~240 MB per DTU scene); 0: keep only the final sparse
                     # model (gluemap_aba, copied to <dst>/sparse/<ds>/<scene>)
    "warmup_frames": 16,  # ... on its first frames only (a whole 64-frame DTU scene took 7 min; 0: all)
    "fix_virtual_only": 1,  # 1: patch_virtual_only_frames (below); 0: GLUEMAP as released
    "camera_model": "eth3d:RADIAL",  # per dataset, ds:MODEL,...; the others keep GLUEMAP's SIMPLE_PINHOLE. ETH3D's
                     # images are the raw DSLR JPGs (THIN_PRISM_FISHEYE, k1 ~ 0.21): SIMPLE_PINHOLE gave Pi3 15.0 AUC@3
                     # there (all frames registered), COLMAP's RADIAL 94.0; BA refines k1, k2 from 0
}
INFO_KEYS = ["opt_s", "preproc_s", "twoview_s", "star_s", "post_s", "num_reg", "num_frames", "reg_rate", "num_points3D"]


def parse(args):
    cfg = dict(DEFAULTS)
    for a in args:
        k, v = a.split("=", 1)
        if k not in cfg:
            sys.exit(f"unknown option {k}")
        cfg[k] = type(cfg[k])(v)
    return cfg


def patch_virtual_only_frames():
    """Runtime fix of a GLUEMAP bug (nothing in third_party changes). Its augmented BA builds pycolmap's BA problem
    from the real (SIFT) observations, then adds the virtual residuals (backbone depth) on each frame's 7-parameter
    pose block rig_from_world.params. A frame left without any real observation (all filtered as outliers) has no
    such block in pycolmap's problem, so the virtual residuals introduce it without the quaternion manifold, and
    Ceres moves the 4 quaternion coefficients freely: the frame ends with a non-rotation (|q| up to 1e5). That hit
    12 of 4204 frames of the first Pi3 run (7 scenes, 5 of them in ETH3D office) and frame 0 of a HiRoom scene with
    DéjàView (AUC@30 2.3). pyceres 2.6 has no product manifold for that block, so such a frame now keeps its pose
    from the global stage (block constant); every frame with real observations is optimised as before."""
    from gluemap.estimators import augmented_bundle_adjustment as aba

    original = aba._add_virtual_track_residuals

    def add_virtual_track_residuals(problem, *args, **kwargs):
        ref = kwargs.get("reference_reconstruction", args[1] if len(args) > 1 else None)
        absent = []
        for fr in ref.frames.values():
            try:
                pose = fr.rig_from_world.params
            except Exception:  # a frame without a pose
                continue
            if not problem.has_parameter_block(pose):
                absent.append(pose)
        original(problem, *args, **kwargs)
        fixed = 0
        for pose in absent:
            if problem.has_parameter_block(pose):
                problem.set_parameter_block_constant(pose)
                fixed += 1
        if fixed:
            print(f"[gluemap] {fixed} frame(s) without real observations: pose held at the global estimate")

    aba._add_virtual_track_residuals = add_virtual_track_residuals


def total(x):
    return float(x.get("total", np.nan)) if isinstance(x, dict) else float(x) if x is not None else np.nan


def run_scene(run_single_dataset, config, models, device, dtype, files, work):
    """GLUEMAP on the files (linked as 0000.ext, ... in frame order); returns (reconstruction or None, names, timing, s)."""
    img_dir = tempfile.mkdtemp(prefix="gluemap_img_")
    names = []
    for i, f in enumerate(files):
        n = f"{i:04d}{os.path.splitext(f)[1].lower()}"
        os.symlink(os.path.abspath(f), os.path.join(img_dir, n))
        names.append(n)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    rec, timing = None, {}
    t0 = time.perf_counter()
    try:
        _, timing = run_single_dataset(config, os.path.basename(work), img_dir, None, work, 1, 0, device, dtype, models=models)
    except Exception:  # a pipeline error counts as no reconstruction
        traceback.print_exc()
    s = time.perf_counter() - t0
    out = os.path.join(work, "gluemap_aba")
    if os.path.exists(os.path.join(out, "images.bin")) or os.path.exists(os.path.join(out, "images.txt")):
        rec = pycolmap.Reconstruction(out)
    shutil.rmtree(img_dir, ignore_errors=True)
    return rec, names, timing, s


def main():
    src, dst, cfg = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), parse(sys.argv[3:])
    sys.stdout.reconfigure(line_buffering=True)
    import torch

    from benchmark.run_benchmark import create_args_from_config, run_single_dataset
    from gluemap.utils.cli import load_config
    from gluemap.utils.gpu import init_distributed
    from gluemap.utils.model_loader import load_all_models

    config = load_config(os.path.join(GLUEMAP, "configs", "base.yaml"))
    ck = cfg["ckpt"]
    config.update({"chosen_model": cfg["model"], "path_feedforward": os.path.join(ck, f"{cfg['model']}.safetensors"),
                   "path_retrieval": os.path.join(ck, "dino_salad.ckpt"),
                   "path_tracker": os.path.join(ck, "vggsfm_v2_0_0_track_predictor.bin"),
                   "path_dg": os.path.join(ck, "checkpoint-dg+visym.pth"),
                   "force_load": False, "temp_path": os.path.join(dst, "tmp")})
    os.makedirs(dst, exist_ok=True)
    json.dump({**cfg, "gluemap_config": config, "torch": torch.__version__, "pycolmap": pycolmap.__version__},
              open(os.path.join(dst, "gluemap_config.json"), "w"), indent=2, default=str)
    args = create_args_from_config(config, "", "")
    rank, world_size, device, dtype = init_distributed(args)
    if cfg["fix_virtual_only"]:
        patch_virtual_only_frames()
    models, device = load_all_models(args)  # for a model of ours: everything but the backbone
    if cfg["model"] in gluemap_ours.MODELS:
        models = gluemap_ours.install(models, cfg["model"])
    print(f"[gluemap] model {cfg['model']} on {device} ({torch.cuda.get_device_name()}), torch {torch.__version__}")

    only = set(s for s in cfg["scenes"].split(",") if s)
    todo = []
    for ds in [d for d in cfg["datasets"].split(",") if d]:
        for scene in scene_dirs(src, ds):
            if (not only or scene in only) and not os.path.exists(os.path.join(dst, "scenes", ds, scene + ".npz")):
                todo.append((ds, scene))
    gt_files = lambda ds, scene: [str(f) for f in np.load(  # noqa: E731
        os.path.join(src, "model_results", ds, scene, "unposed", "exports", "gt_meta.npz"), allow_pickle=True)["image_files"]]
    if todo and cfg["warmup"]:
        ds, scene = todo[0]
        files = gt_files(ds, scene)[:cfg["warmup_frames"] or None]
        _, _, _, s = run_scene(run_single_dataset, config, models, device, dtype, files, os.path.join(dst, "work", "_warmup"))
        shutil.rmtree(os.path.join(dst, "work", "_warmup"), ignore_errors=True)
        print(f"[gluemap] warm-up on {ds} {scene} ({len(files)} frames): {s:.1f} s")
    cams = dict(c.split(":") for c in cfg["camera_model"].split(",") if c)
    for ds, scene in todo:
        files = gt_files(ds, scene)
        conf = {**config, "camera_model": cams.get(ds, config["camera_model"])}
        rec, names, timing, s = run_scene(run_single_dataset, conf, models, device, dtype, files,
                                          os.path.join(dst, "work", ds, scene))
        ext, K, reg, cam = poses(rec, names)
        info = {"opt_s": s, "preproc_s": total(timing.get("preprocessing")), "twoview_s": total(timing.get("twoview_inference")),
                "star_s": total(timing.get("star_inference")), "post_s": total(timing.get("postprocessing")),
                "num_reg": int(reg.sum()), "num_frames": len(names), "reg_rate": float(reg.mean()),
                "num_points3D": int(val(rec.num_points3D)) if rec is not None else 0}
        assert list(info) == INFO_KEYS
        out = os.path.join(dst, "scenes", ds, scene + ".npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, extrinsics=ext.astype(np.float64), intrinsics=K, registered=reg, info=json.dumps({**info, "camera": cam}))
        if not cfg["keep_work"]:
            work = os.path.join(dst, "work", ds, scene)
            if rec is not None:
                shutil.copytree(os.path.join(work, "gluemap_aba"), os.path.join(dst, "sparse", ds, scene), dirs_exist_ok=True)
            shutil.rmtree(work, ignore_errors=True)
        print(f"[gluemap] {ds} {scene}: registered {reg.sum()}/{len(names)} in {s:.1f} s (preproc {info['preproc_s']:.1f}, "
              f"twoview {info['twoview_s']:.1f}, star {info['star_s']:.1f}, post {info['post_s']:.1f}), "
              f"{conf['camera_model']} {[round(float(p), 4) for p in cam.get('params', [])]}")


if __name__ == "__main__":
    main()
