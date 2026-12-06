"""Development set: DA3-BENCH's dataset classes on scenes the benchmark doesn't contain (lists in scripts/devset/scenes.py).

Importing this module registers the datasets with DA3's evaluator (run_bench.py does), pose mode only:

    dev_dtu       DTU-64's loader on 8 other DTU scans (49 views each)
    dev_eth3d     ETH3D's loader on the 12 high-res test scenes (public poses, hidden scans)
    dev_12scenes  7-Scenes' role: the first scan of each 12-Scenes room (sequence0 of split.txt, 158-1053 frames; 7-Scenes
                  uses one sequence, seq-01); the evaluator samples 100 frames with its fixed seed, as for 7-Scenes. A
                  room was scanned 3-5 times and the scans share one frame (the dataset's global BA). Poses are
                  camera-to-world of the colour camera (colour extrinsic = identity in info.txt; depth reprojected
                  between frames with them agrees to 0.3-0.8 %); frames without an alignment have "-1.#INF" poses
                  and are skipped. Harder than 7-Scenes for DA3-SMALL (2026-12-05: AUC@3 / @30 1.0 / 31.9 vs 14.6 /
                  78.2; median pair rotation error 5-18 deg vs 2-4) and less so for DéjàView (10.2 / 79.9 vs 29.7 /
                  88.1): the views are close-ups (median predicted depth ~0.5-0.7 m). Frames 0-999 (2-3 scans) gave
                  the same scores as one scan.

    uv run scripts/run_bench.py nvidia/dvlt "eval.datasets=[dev_dtu,dev_eth3d,dev_12scenes]" "eval.modes=[pose]" \
        workspace.work_dir=workspace/evaluation_dev/dvlt

Data: workspace/benchmark_dataset/dev (-> /cluster/vc17/pr26rb00/dev_dataset), from scripts/devset/download.sh.
DA3-BENCH (all 81 pose scenes) is the test set from 2026-12-05 on; knowledge/evaluation.md.
"""

import os
import re
import sys

import numpy as np
from addict import Dict

from depth_anything_3.bench.datasets.dtu64 import DTU64
from depth_anything_3.bench.datasets.eth3d import ETH3D
from depth_anything_3.bench.datasets.sevenscenes import SevenScenes
from depth_anything_3.bench.registries import MV_REGISTRY

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "devset"))
from scenes import DTU_DEV_SCENES, ETH3D_DEV_SCENES, TWELVESCENES_DEV_SCENES  # noqa: E402

DEV_ROOT = "workspace/benchmark_dataset/dev"


@MV_REGISTRY.register(name="dev_dtu")
class DevDTU(DTU64):
    data_root = f"{DEV_ROOT}/dtu"
    camera_root = f"{DEV_ROOT}/dtu/Cameras"
    SCENES = DTU_DEV_SCENES


@MV_REGISTRY.register(name="dev_eth3d")
class DevETH3D(ETH3D):
    data_root = f"{DEV_ROOT}/eth3d"
    SCENES = ETH3D_DEV_SCENES

    def _should_filter_image(self, scene, image_name):
        return False


def _info(path):
    """12-Scenes' info.txt (BundleFusion format): 'key = values' lines."""
    out = {}
    for line in open(path):
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.split()
    return out


@MV_REGISTRY.register(name="dev_12scenes")
class Dev12Scenes(SevenScenes):
    data_root = f"{DEV_ROOT}/12scenes"
    SCENES = TWELVESCENES_DEV_SCENES
    scan = 0  # sequence<scan> of split.txt

    def get_data(self, scene):
        if scene in self._scene_cache:
            return self._scene_cache[scene]
        d = os.path.join(self.data_root, scene, "data")
        info = _info(os.path.join(self.data_root, scene, "info.txt"))
        # colour intrinsics at the colour image's resolution
        Kc = np.array(info["m_calibrationColorIntrinsic"], np.float32).reshape(4, 4)[:3, :3]
        out = Dict({"image_files": [], "extrinsics": [], "intrinsics": [], "aux": Dict({"gt_depth_files": []})})
        seqs = re.findall(r"start=(\d+)\s*;\s*end=(\d+)", open(os.path.join(self.data_root, scene, "split.txt")).read())
        start, end = (int(x) for x in seqs[self.scan])
        for i in range(start, end + 1):
            img = os.path.join(d, f"frame-{i:06d}.color.jpg")
            pose = os.path.join(d, f"frame-{i:06d}.pose.txt")
            if not (os.path.exists(img) and os.path.exists(pose)):
                continue
            txt = open(pose).read()
            if "INF" in txt.upper() or "NAN" in txt.upper():  # no alignment: written as "-1.#INF" (np.loadtxt
                continue  # would read "#" as a comment and return [-1, -1, -1, -1])
            c2w = np.array(txt.split(), dtype=np.float64).reshape(4, 4)
            out.image_files.append(img)
            out.extrinsics.append(np.linalg.inv(c2w).astype(np.float32))
            out.intrinsics.append(Kc.copy())
            out.aux.gt_depth_files.append(os.path.join(d, f"frame-{i:06d}.depth.png"))
        out.extrinsics = np.asarray(out.extrinsics, np.float32)
        out.intrinsics = np.asarray(out.intrinsics, np.float32)
        print(f"[12-Scenes] {scene}: {len(out.image_files)} images")
        self._scene_cache[scene] = out
        return out
