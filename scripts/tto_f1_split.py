"""Which part of the recon gap is cameras and which is depth: TTO outputs with the cameras replaced by the ground truth.

Usage: .venv/bin/python scripts/tto_f1_split.py <src work dir> <dst dir> [datasets=hiroom,7scenes,scannetpp,eth3d] [opts="iters=25"] [only=start]

Per dev scene writes three prediction sets in the benchmark layout under <dst>/<arm>/ (score each with scripts/eval_tto.py <src> <dst>/<arm> <datasets> recon_unposed):
  tto         the photometric TTO output (cameras and depth)
  tto_gtcam   the TTO depth, the GT extrinsics (in the scale of the TTO cameras) and the GT focal length
  pred_gtcam  the feed-forward depth with the GT extrinsics and focal length
  start       (only=start: just this arm, no TTO) the feed-forward prediction itself, so that it is scored by the same eval_tto.py on the same scenes
"""

import os
import shutil
import sys

import cv2
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba


def with_gt_cameras(pred, gt, ref_ext):
    ext = gt["extrinsics"][:, :3].astype(np.float32).copy()
    ext[:, :, 3] *= pba.camera_spread(ref_ext) / max(pba.camera_spread(ext), 1e-12)
    k = pred["intrinsics"].astype(np.float32).copy()
    w_orig = cv2.imread(str(gt["image_files"][0])).shape[1]
    k[:, 0, 0] = gt["intrinsics"][:, 0, 0] * pred["depth"].shape[2] / w_orig
    k[:, 1, 1] = gt["intrinsics"][:, 1, 1] * pred["depth"].shape[2] / w_orig
    return {**pred, "extrinsics": ext, "intrinsics": k}


def save(dst, arm, dataset, scene, exports, pred):
    out = os.path.join(dst, arm, "model_results", dataset, scene, "unposed", "exports")
    os.makedirs(os.path.join(out, "mini_npz"), exist_ok=True)
    np.savez(os.path.join(out, "mini_npz", "results.npz"), **pred)
    shutil.copy(os.path.join(exports, "gt_meta.npz"), os.path.join(out, "gt_meta.npz"))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    opt = {"datasets": "hiroom,7scenes,scannetpp,eth3d", "opts": "iters=25", "only": ""}
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        opt[k] = v
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    cfg = pba.parse_overrides(opt["opts"].split())
    for dataset in opt["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")[: pba.DEV[dataset]]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            if opt["only"] == "start":
                exports = os.path.join(scene_dir, "unposed", "exports")
                save(dst, "start", dataset, scene, exports, dict(np.load(os.path.join(exports, "mini_npz", "results.npz"))))
                continue
            if os.path.exists(os.path.join(dst, "tto_gtcam", "model_results", dataset, scene, "unposed", "exports", "mini_npz", "results.npz")):
                continue
            exports = os.path.join(scene_dir, "unposed", "exports")
            gt = dict(np.load(os.path.join(exports, "gt_meta.npz"), allow_pickle=True))
            pred = dict(np.load(os.path.join(exports, "mini_npz", "results.npz")))
            try:
                out, _, _ = pba.refine_scene(gt["image_files"], pred, cfg, device)
            except torch.cuda.OutOfMemoryError as e:
                print(f"[split] {dataset} {scene} FAILED: {e!r}"[:200])
                torch.cuda.empty_cache()
                continue
            out = {"conf": pred["conf"], **out}
            save(dst, "tto", dataset, scene, exports, out)
            save(dst, "tto_gtcam", dataset, scene, exports, with_gt_cameras(out, gt, out["extrinsics"]))
            save(dst, "pred_gtcam", dataset, scene, exports, with_gt_cameras(pred, gt, pred["extrinsics"]))
            print(f"[split] {dataset} {scene}")


if __name__ == "__main__":
    main()
