"""Scene lists of the development set (no imports, so the download scripts stay light). knowledge: evaluation.md.

The dev set mirrors DA3-BENCH dataset by dataset with scenes that the benchmark doesn't contain; DA3-BENCH (all 81 pose
scenes) is the test set from 2026-12-05 on.
"""

# DTU (counterpart of DTU-64): 8 of the 92 scans in neither DTU-49 (recon) nor DTU-64 (pose), drawn with
# np.random.RandomState(0).choice(eligible, 8, replace=False); 49 views (DTU's MVS release has 49 positions, DTU-64's
# first 49 are the same images and cameras), lighting 3.
DTU_DEV_SCENES = ["scan5", "scan22", "scan27", "scan38", "scan41", "scan52", "scan91", "scan109"]

# ETH3D (counterpart of ETH3D): the 12 high-res multi-view *test* scenes. Their laser scans are hidden, but the camera
# calibration (intrinsics + poses) is public, so they score pose only. The benchmark uses 11 of the 13 training scenes;
# DA3 excluded the other two (meadow, terrace) for "known issues".
ETH3D_DEV_SCENES = [
    "botanical_garden", "boulders", "bridge", "door", "exhibition_hall", "lecture_room",
    "living_room", "lounge", "observatory", "old_computer", "statue", "terrace_2",
]

# 12-Scenes (counterpart of 7-Scenes; Valentin et al. 2016), <apartment or office>/<room>.
TWELVESCENES_DEV_SCENES = [
    "apt1/kitchen", "apt1/living", "apt2/bed", "apt2/kitchen", "apt2/living", "apt2/luke",
    "office1/gates362", "office1/gates381", "office1/lounge", "office1/manolis", "office2/5a", "office2/5b",
]
