"""Where do the seconds go in "Solv3R C calls + photometric TTO", and what does a pipeline that keeps the images in memory save?

Usage: .venv/bin/python scripts/solv3r_pipeline_time.py <src work dir> <out.jsonl> [calls=8,16] [datasets=hiroom,7scenes,scannetpp,dtu64,eth3d] [subset=dev]
(src: any run_bench.py work dir; it only provides the scene list and gt_meta.npz, e.g. workspace/evaluation/dvlt)

Per scene and C, each stage timed with a CUDA sync: image loading (Solv3R's load_images from disk), encode, the C calls, the camera / depth decode,
then the photometric TTO (run_tto_pba defaults, T = 25) twice on the same prediction:
  files   refine_scene(files, ...): re-reads and resizes every image from disk (what the compute plots' `decode_s` contains)
  tensor  refine_scene(..., images=<the tensor the model already holds>): no disk access
Both are scored (camera-head AUC@3 / AUC@30 against GT); the first scene is run once untimed as a warm-up. A difference in AUC between the two comes from
the resize (cv2 INTER_AREA from the original vs Solv3R's own resize), not from the optimisation.
"""

import json
import os
import sys
import time

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "third_party", "solv3r"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_tto_pba as pba
from depth_anything_3.utils.geometry import as_homogeneous
from solv3r import Solv3R, load_images
from solv3r_latent_study import decode_np, score

DEFAULTS = {"calls": "8,16", "datasets": "hiroom,7scenes,scannetpp,dtu64,eth3d", "subset": "dev", "tto_iters": 25}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self):
        self.t = {}

    def run(self, name, fn):
        sync()
        t0 = time.perf_counter()
        out = fn()
        sync()
        self.t[name] = time.perf_counter() - t0
        return out


def one_scene(model, files, gt_ext, cfg, device, calls):
    tm = Timer()
    images = tm.run("load", lambda: load_images([str(f) for f in files]))
    ctx = tm.run("encode", lambda: model.encode(images))
    z = tm.run("solve", lambda: model.solve(ctx, calls=calls))
    pred = tm.run("decode", lambda: decode_np(model, z, ctx))
    pba_cfg = pba.parse_overrides([f"iters={cfg['tto_iters']}"])
    row = {"calls": calls, "S": int(images.shape[0]), "start": score(pred, gt_ext)}
    for mode in ("files", "tensor"):
        kw = {"images": images} if mode == "tensor" else {}
        out, info, _ = tm.run("tto_" + mode, lambda: pba.refine_scene(files, pred, pba_cfg, device, **kw))
        torch.cuda.empty_cache()
        row[mode] = {**score(out, gt_ext), "wall_s": tm.t["tto_" + mode], "decode_s": info["decode_s"], "covis_s": info["covis_s"]}
    row["stages"] = tm.t
    return row


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    src, out_path = sys.argv[1], sys.argv[2]
    cfg = dict(DEFAULTS)
    for a in sys.argv[3:]:
        k, _, v = a.partition("=")
        cfg[k] = type(DEFAULTS[k])(v)
    sys.stdout.reconfigure(line_buffering=True)
    os.chdir(REPO_ROOT)
    device = torch.device("cuda")
    model = Solv3R.from_pretrained(device=device)
    done = set()
    if os.path.exists(out_path):
        done = {(r["dataset"], r["scene"], r["calls"]) for r in map(json.loads, open(out_path))}
    warm = False
    for dataset in cfg["datasets"].split(","):
        data_dir = os.path.join(src, "model_results", dataset)
        scenes = sorted(os.path.dirname(p) for p, _, _ in os.walk(data_dir) if os.path.basename(p) == "unposed")
        n = pba.DEV[dataset]
        scenes = scenes[:n] if cfg["subset"] == "dev" else scenes[n:]
        for scene_dir in scenes:
            scene = os.path.relpath(scene_dir, data_dir)
            gt = dict(np.load(os.path.join(scene_dir, "unposed", "exports", "gt_meta.npz"), allow_pickle=True))
            gt_ext = torch.from_numpy(as_homogeneous(gt["extrinsics"]))
            for calls in [int(c) for c in cfg["calls"].split(",")]:
                if (dataset, scene, calls) in done:
                    continue
                try:
                    if not warm:
                        one_scene(model, gt["image_files"], gt_ext, cfg, device, calls)
                        warm = True
                    row = one_scene(model, gt["image_files"], gt_ext, cfg, device, calls)
                except torch.cuda.OutOfMemoryError as e:
                    print(f"[pipe] {dataset} {scene} C={calls} FAILED: {e!r}"[:200])
                    torch.cuda.empty_cache()
                    continue
                row.update(dataset=dataset, scene=scene)
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
                s = row["stages"]
                print(f"[pipe] {dataset} {scene} S={row['S']} C={calls}: load {s['load']:.2f} enc {s['encode']:.2f} solve {s['solve']:.2f} dec {s['decode']:.2f} | "
                      f"tto files {s['tto_files']:.2f}s (decode_s {row['files']['decode_s']:.2f}) tensor {s['tto_tensor']:.2f}s (decode_s {row['tensor']['decode_s']:.2f}) | "
                      f"AUC@3 start {100 * row['start']['auc03']:.1f} files {100 * row['files']['auc03']:.1f} tensor {100 * row['tensor']['auc03']:.1f}")


if __name__ == "__main__":
    main()
