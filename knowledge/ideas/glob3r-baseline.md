# Glob3R as the "learned matching head + global SfM" baseline (its Pi3X, released unordered configuration)
Status: answered (its Pi3X on all 81 pose scenes + 4 recon sets, 2026-12-11; open: its 3 failed scenes) · Area: baseline · Updated 2026-12-11

**Answer:** Glob3R registers every frame of all 81 pose scenes and reaches **69.2 AUC@3 / 92.3 AUC@30 at 18.0 s per
scene** (HiRoom 70.6, 7-Scenes 31.0, ScanNet++ 77.3, DTU 96.7, ETH3D 70.6), recon **F1 71.8** (HiRoom 80.4, 7-Scenes
53.7, ScanNet++ 73.0, ETH3D 80.0). That is level with RoMa v2 + BA from DéjàView (69.7 at 13.7 s, F1 69.5), below
GLUEMAP with Pi3 (71.5 at 302 s) and clearly below GMR from DéjàView (fast: 81.2 at 2.6 s, F1 74.4; every version
79.0-82.2) and DA3-SMALL GMR base (75.9 at 3.9 s). Per set, GMR fast is ahead on HiRoom (85.7), ScanNet++ (95.0), DTU
(99.9) and ETH3D (98.2); Glob3R is ahead only on 7-Scenes (31.0 vs 27.1 pose, 53.7 vs 51.8 F1), whose pseudo ground
truth doesn't measure precision (7-Scenes ground truth). Three scenes fail for Glob3R alone, with every frame
registered: HiRoom `828774/cam_sampled_23` 0.0 (GMR fast 87.4, GLUEMAP 46.7), ScanNet++ `40aec5fffa` 0.1 and
`09c1414f1b` 0.6 (GMR 96.3 / 98.2, GLUEMAP 77.2 / 54.1; HiRoom `828760/cam_sampled_04` fails for every method). Without
them it would still be below GMR (HiRoom 73.0 vs 85.7, ScanNet++ 85.8 vs 95.0). ETH3D is weak on office / terrains / relief_2 / courtyard (45-54), possibly its one-coefficient
camera on the raw DSLR images (GLUEMAP: pinhole 15.0, RADIAL 86.4; untested here). Its time is 3.6 s (HiRoom) to 38 s
(ScanNet++) per scene, image loading excluded (on ETH3D facade loading the full-resolution originals takes another 33 s).

**Why.** Glob3R (Deng et al., NeurIPS 2026, arXiv 2607.09225, submodule `third_party/Glob3R` at `553096e`)
starts from a feed-forward model's poses like GMR, but its matches come from a dense matching head trained on frozen
Pi3X tokens (16 H20 GPUs, 4-5 days), not from the predicted depth and cameras. Its own ablation: the coarse warp alone
helps little, the refinement matters (as for GMR). The midterm related-work table lists it as "to run".

**Pipeline** (per scene, `glob3r/inference/unordered.py`): SALAD retrieval orders the images into a pseudo-sequence ->
Pi3X on windows of 2 x window_size views (stride window_size) -> keyframes by overlap -> the matching head's warps
keyframe -> window frames (coarse at stride 4, refined to full resolution), confident keyframe pixels -> tracks ->
SALAD loop edges between keyframes -> maximum spanning tree init -> L1 + IRLS rotation averaging -> global positioning
-> 3 BA rounds with reprojection filtering + a final BA (one shared camera: f, principal point, simple radial k1).

**Setup.** `git submodule update --init --recursive third_party/Glob3R` (its PyPose / BAE / InstantSfM are
nested submodules), then `scripts/setup_glob3r.sh` (Slurm, idempotent): micromamba env `/scratch/vc17/pr26rb00/envs/glob3r` (Python
3.12, SuiteSparse 7.10.1, CUDA 12.8 compiler / headers and cuDSS from conda-forge, GCC 13: the nodes have no CUDA
toolkit, no system cuDSS and no sudo; cuDSS pinned to 0.7.1.4 as in its docs: with conda-forge's default 1.0 BAE's
`sparse_cusolve.cu` doesn't compile, job 5859), its pip pins (torch 2.9.0 + cu128, opencv headless), its pinned PyPose / BAE /
InstantSfM submodules built for sm_120 (`scripts/glob3r_env.sh`: `CUDA_HOME` is a directory of links into the env's
`targets/x86_64-linux`, which torch's extension builder needs). Weights in `/scratch/vc17/pr26rb00/glob3r/weights`.
Driver `scripts/glob3r_run.py` (models loaded once, one untimed warm-up, Glob3R's own `unordered.reconstruct` per
scene; runtime wrappers only cache the model, time the loading and read the optimiser's final state), Slurm
`scripts/slurm_glob3r.sh <run> <datasets>` (pose scores with `colmap_score.py`), F1 `scripts/slurm_glob3r_f1.sh <run>`
(`eval_tto.py` recon_unposed on the per-frame depth Glob3R's `--save_dense` export uses: the Pi3X point map's z,
rescaled per camera to the final BA by its `recompute_depth_scales`; unregistered frames get depth 0 and an identity
pose, an outlier for the evaluator's RANSAC alignment). Table / figure: `plot_roma.py` (Glob3R rows).

**Settings.** Its released unordered preset (`scripts/run_dataset.py` "eth3d", the only unordered one: 1024 points,
tracking_conf 0.3, loop_conf 0.2, min_overlap 0.2, window_size 10 = the paper's N = 20, `--running_keyframe`) on every
set, since the benchmark gives image sets (as for COLMAP / GLUEMAP); HiRoom's 10-frame scenes get window_size 5 (its
README: reduce it for short inputs). ETH3D: the benchmark's raw DSLR images (its own preset uses the undistorted ones);
its simple radial k1 is refined. Time = wall time per scene without model and image loading (since 2026-12-11 every method's time in
`plot_roma.py` excludes image loading: COLMAP's and GLUEMAP's decoding is subtracted there).

## Evidence
| date | setting (model, set, seeds, baseline) | change | result | source (report §, run names) |
|---|---|---|---|---|
| 2026-12-11 | Glob3R `553096e`, its Pi3X, released unordered preset; HiRoom `828745/cam_sampled_05` (10 frames), `828738/cam_sampled_08` (23), DTU scan105, ETH3D facade; RTX 5090 | smoke test (`scripts/glob3r_smoke.sh`) | all frames registered; AUC@3 HiRoom 54.8 / 70.0 (2.7 / 9.8 s), DTU 98.6 (19.3 s), facade 80.1 (29.7 s + 32.6 s loading); HiRoom F1 71.1 (DéjàView alone 63.0 on the two scenes). GLUEMAP Pi3 on the same: 81.5 / 93.1, 100, 82.2 | job 5866, `workspace/tto/glob3r/smoke` |
| 2026-12-11 | as above, all 81 pose scenes (HiRoom 30, 7-Scenes 7, ScanNet++ 20, DTU-64 13, ETH3D 11) and the 4 recon sets, vs GMR / RoMa v2 + BA / GLUEMAP / COLMAP (`results/gmr/roma_compute.md`) | Glob3R | 100 % registered. AUC@3 (AUC@30, s per scene): HiRoom 70.6 (92.0, 3.6), 7-Scenes 31.0 (87.3, 35.0), ScanNet++ 77.3 (88.8, 38.2), DTU 96.7 (99.7, 16.3), ETH3D 70.6 (93.7, 11.6); mean **69.2 / 92.3 at 18.0 s**; AUC@1 26.4 / 4.1 / 33.8 / 40.8 / 23.0. F1 80.4 / 53.7 / 73.0 / 80.0 = **71.8** (GMR DéjàView fast 74.4, RoMa turbo 69.5, DéjàView alone 67.7). Failed scenes: HiRoom 828774/cam_sampled_23 0.0 (GMR fast 87.4), 828760/cam_sampled_04 5.2 (every method fails: GMR 0.7, GLUEMAP 1.5, COLMAP 0.0), ScanNet++ 40aec5fffa 0.1 (GMR 96.3), 09c1414f1b 0.6 (GMR 98.2). ETH3D k1 -0.019 to -0.031, f 3344-3401 (calibration ≈ 3410). Pose jobs 19 + 17 min, F1 16 min | jobs 5867, 5868, 5869, `results/pba/runs/glob3r/default` |

## Open / don't repeat
- Setup: job 5859 failed in the BAE build (cuDSS 1.0, fixed); 5862's smoke test failed on image paths (gt_meta's are
  relative to the repo root, the driver runs from Glob3R's directory; fixed); 5866 passed. The smoke test fails unless
  every scene keeps >= 80 % of its frames, HiRoom AUC@30 >= 50 and F1 >= 0.3, so chained full runs (afterok) start only
  on a working pipeline.
- Why its 3 own failures happen with every frame registered (retrieval order, loops, symmetry?) is not examined.
- A RADIAL (k1, k2) camera on ETH3D's raw DSLR images, as GLUEMAP needed, is untested (Glob3R's camera is fixed to
  one shared SIMPLE_RADIAL in its optimiser; changing it means patching third-party code).
- Ordered mode (its TUM / T&T presets) on the sequence sets (HiRoom, 7-Scenes, ScanNet++) is untested.
- DéjàView in Pi3X's place is not possible without retraining: the matching head reads Pi3X's tokens.

Related: [gluemap-baseline](gluemap-baseline.md), [colmap-baseline](colmap-baseline.md), [guided-match-refinement](guided-match-refinement.md)
