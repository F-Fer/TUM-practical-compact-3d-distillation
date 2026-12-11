# Evaluation: sets, noise, conventions and pitfalls

Read this before comparing any two numbers. Updated 2026-12-05.

## Development and test sets (from 2026-12-05)

For the paper the whole DA3 benchmark is the **test set** (all 81 pose scenes, recon on its four sets). The old dev /
held-out split below stays only to read the older numbers. Development now uses scenes the benchmark doesn't contain,
loaded by the benchmark's own dataset classes (`scripts/dev_datasets.py`, registered by `run_bench.py`; data
`workspace/benchmark_dataset/dev` → `/cluster/vc17/pr26rb00/dev_dataset`, fetched by `scripts/devset/download.sh`,
scene lists `scripts/devset/scenes.py`; feed-forward predictions in `workspace/evaluation_dev/<model>/` from
`scripts/devset/predict.sh`, same layout as `workspace/evaluation`, so `sba_fast.py` / `gmr_ba.py` take it as source with
`datasets=dev_dtu,dev_12scenes,dev_eth3d subset=all`; `sba_sum.py` switches its columns to the dev sets):

| set | stands in for | scenes | DéjàView alone AUC@3 / @30 | DA3-SMALL alone |
|---|---|---|---|---|
| `dev_dtu` | DTU-64 | 8 DTU scans not in DA3-BENCH (scan5, 22, 27, 38, 41, 52, 91, 109), 49 views, fetched from `Rectified.zip` by HTTP range requests (`fetch_dtu.py`, 0.9 GB instead of 130) | 86.9 / 98.7 (DTU-64: 79.5) | 26.5 / 89.9 (30.7) |
| `dev_12scenes` | 7-Scenes | 12-Scenes, all 12 rooms, the first scan of each (158-1053 frames → 100, the evaluator's seed) | 10.2 / 79.9 (7-Scenes: 29.7 / 88.1) | 1.0 / 31.9 (14.6 / 78.2) |
| `dev_eth3d` | ETH3D | the 12 high-res multi-view *test* scenes (public poses, hidden scans; pose only; distorted DSLR images as in the benchmark, extracted with `uvx py7zr`) | 46.6 / 91.4 (ETH3D: 35.9) | 7.0 / 50.2 |

- 12-Scenes GT checked: depth reprojected between frames with the poses agrees to 0.3-0.8 %; frames without an alignment
  are written as `-1.#INF` (`np.loadtxt` reads `#` as a comment and returns 4 numbers). It is harder than 7-Scenes for
  DA3-SMALL (median pair rotation error 5-18° vs 2-4°; close-up views at ~0.5-0.7 m); DéjàView's pair errors are near
  its 7-Scenes level. Its GT is a global BA (BundleFusion), not KinectFusion, so unlike 7-Scenes it may reward TTO.
- **12-Scenes (like 7-Scenes) can't rank precise TTO**: its GT is depth-SLAM, so every method from DéjàView alone (10.2)
  to the best GMR (10.7) stays at ~10 AUC@3 and ~80 AUC@30, and 7-Scenes sits at 26-27 for every TTO on the benchmark.
  Brachmann et al. (ICCV 2021, "On the limits of pseudo ground truth in visual camera re-localisation") show the
  depth-SLAM pseudo-GT of 7-Scenes / 12-Scenes is itself off by a few cm / degrees against SfM pseudo-GT. Use it only as
  a guard against breaking indoor scenes; rank precision on DTU AUC@1 (0.1° bins up to 1°) and ETH3D AUC@3 / AUC@1.
- Missing: a HiRoom and a ScanNet++ counterpart (ScanNet++ needs an access request; Hypersim test / Replica for HiRoom),
  and recon (the dev sets are pose-only).

## Scene sets (until 2026-12-04)

| set | scenes (HiRoom / 7-Scenes / ScanNet++ / DTU-64 / ETH3D) | use |
|---|---|---|
| **dev** | 10 / 2 / 3 / 4 / 3 = 22, the first scenes of each dataset | tuning, all compute plots |
| **held-out** | 20 / 5 / 17 / 9 / 8 = 59, the rest of the pose datasets | testing what dev chose (REPORT3 §6 onwards) |
| **full** | 30 / 7 / 20 / 13 / 11 = 81 (+ DTU-49 22 scenes for recon/Chamfer) | the DA3 benchmark itself |
| mini ("subset" in REPORT3) | 5 / 1 / 2 / 2 / 3 = 13 | cheap sweeps; correlation with the dev mean 0.98 over 109 runs |
| drift, tiny | 5/0/0/2/3, 2/0/0/0/1 | GT-start and debugging runs |

`scripts/index_runs.py` labels every run with its set (column `set` in [runs.csv](runs.csv)).

## Metrics and averages

- **Pose:** AUC@3 / AUC@30 in %, the mean over the five pose datasets (each dataset = mean over its scenes). Pose
  numbers in the PBA runs come from `<dataset>_pba.json` (per scene), the same values as the evaluator's `_pose.json`.
- **Recon F1:** TSDF fusion of the benchmark, `recon_unposed`. Two averages are in use: **4 sets** (HiRoom, 7-Scenes,
  ScanNet++, ETH3D; the compute plots since 2026-11-02, REPORT5 onwards) and **3 sets** (without ETH3D; REPORT1-4,
  CLAUDE.md/README tables, the track-BA runs `time_*`). Don't compare across the two. ETH3D recon on the 3 dev scenes
  takes ~80 s and ≤ 15 GB RAM; on the full set its fusion needs up to ~58 GB.
- **DTU:** DTU-64 for pose, DTU-49 Chamfer distance (mm) for recon. Every track-BA run scores DTU-64 AUC@3 = 100
  (saturated), which inflates the five-dataset mean of track runs by several points.
- Recon scores aren't exactly reproducible (Open3D's unseeded point sampling, ~1e-4 F1). On tum2 BASE's initial
  ETH3D F1 is 3-7 points above tum1's (different predictions, same pose).

## Noise: how big a difference has to be

| what | spread | source |
|---|---|---|
| dev AUC@3 mean, over seeds | ±0.2 to ±0.4 (sessions 3-5); ±0.6 (session 1, slower config) | REPORT1, REPORT3 §0, REPORT5 |
| dev F1 mean, over seeds | ±0.5 to ±1 (HiRoom F1 alone ±2) | REPORT3 §0, ablations 2026-11-02 |
| held-out AUC@3 mean, one seed | roughly ±0.5 | REPORT5 §9 |
| a single scene | several points | the optimisation is chaotic (below) |
| GMR W2 (`gmr_ba.py`), dev AUC@3 mean over the point-sampling seed | 70.8 to 72.8 (seeds 0-2, refiner `d3`; HiRoom 64.8 to 71.5), 69.7 to 69.8 for `w3f`: refiners within ~1.5 on dev are a tie, compare on the match benchmark (`gmr_eval.py`) and held-out | 2026-11-29, `gmr/t_d3_w2_s*` (knowledge/ideas/guided-match-refinement.md) |
| RoMa + BA (`sba_fast.py feat=roma`), single ETH3D scenes | bimodal: delivery_area 5 or 50-54, terrains 13-18 or 85, courtyard 19.5 or 85-90 AUC@3 between RoMa settings / input sizes; ETH3D means of RoMa runs differ by up to 12 points for this reason | 2026-12-05, `roma/*_q8`, `*_r0` (knowledge/ideas/fast-sparse-ba.md) |
| ETH3D dev mean at long T | 30.4 to 39.9 over seeds (the radial gate decides differently) | REPORT4 §3 |
| ETH3D dev mean, B′ T = 25, same seed | 20.8 / 27.2 (seeds 0 / 1) with the saved predictions vs 31.1 / 31.2 with a re-export that differs by ~1e-7 in depth (float round-off): the 3-scene mean moves by up to 10 points from an input perturbation that small. Compare ETH3D only over several seeds *and* on held-out (8 scenes) | 2026-11-24, `lpba/ft` (knowledge/ideas/da3-tta.md) |

- **Chaos:** PBA diverges after tens of iterations from a 1e-9 perturbation (REPORT3 §2). On the GPU runs aren't
  bit-identical (`index_add_` atomics); on the CPU they are. So compare seed means, not scenes.
- **Dev overfits.** Several dev gains didn't survive held-out: the pose basis (+8.6 ScanNet++ on dev, +0.2 held-out),
  the stop rule (+1.8 dev, +0.6 held-out), gate 0.01 vs 0.02 (+1.3 dev, +0.1 held-out). ETH3D has 3 dev scenes and
  decides much of the dev mean (one fifth of it). Report held-out numbers for anything that will be claimed.

## Timing conventions

- **TTO time** = `opt_s` per scene: feature extraction + Adam + LM. Not included: image decoding (~1.6-1.8 s per scene,
  "a pipeline has the images"), covisibility (4-23 ms), the DA3 forward pass.
- **Total time** on the compute plots = DA3 forward (`workspace/evaluation/<model>/timings.jsonl`) + TTO. DA3 forward on
  the 5090: SMALL 0.40, BASE 0.85, LARGE-1.1 1.60, GIANT-1.1 3.10 s (dev means); full-benchmark medians 0.37 / 0.76 /
  1.54 / 2.85 s. (Checked 2026-11-10: the latest `runs.jsonl` entry of all four models is an RTX 5090 on tum2; plots
  before 11-06 used RTX 3080 forward times.)
- **Baseline comparison** (`plot_roma.py`, `results/gmr/roma_compute.*` and the slide plots from it; since 2026-12-11):
  total = the model's forward pass **of each scene** + TTO, **mean** over the 81 scenes (forward DéjàView 1.27 s,
  SMALL 0.44 s). Before, the full-benchmark medians (0.96 / 0.37 s) were added to mean TTO times, which understated
  every GMR / RoMa total by 0.31 s (DéjàView) / 0.07 s (SMALL): the 100-frame scenes take 2-3x the median. **Image
  loading is excluded for every method:** GMR, RoMa, the forward passes and Glob3R are timed after loading; COLMAP's
  and GLUEMAP's wall times include decoding, so the decoding time with their own readers
  (`scripts/time_image_loading.py`, warm cache, one thread: COLMAP 1.33 s, PIL 0.97 s per scene; GMR's cv2 0.86 s,
  ETH3D's 24 MP JPGs 3-6 s) is subtracted per scene ([colmap-baseline](ideas/colmap-baseline.md)).
- **Fairness check of the baseline comparison** (2026-12-11): every method gets the same frames (the evaluator's
  `gt_meta.npz` `image_files`, in order) and the same GT; none sees GT poses or intrinsics; Glob3R's retrieval order is
  mapped back to the frame order. Re-scoring GMR with the baselines' scorer (`colmap_score.py`) reproduces its AUC
  within 0.1. On the 59 held-out scenes the order is the same: GMR DéjàView base 83.1, GLUEMAP + DéjàView 73.6, RoMa +
  BA turbo 72.5, GLUEMAP Pi3 70.3, Glob3R 70.2, COLMAP 63.3. Camera models differ (GMR k1 + k2 + shared principal
  point; GLUEMAP RADIAL on ETH3D only; Glob3R k1 + principal point; COLMAP RADIAL), each baseline as released or
  with its documented option; GMR without any lens model (`m384_nok`) still has 80.1 (ETH3D 89.2), above every
  baseline ([guided-match-refinement](ideas/guided-match-refinement.md)). Not checked: whether RoMa v2's training data
  overlaps ScanNet++ (it would favour GMR and RoMa + BA, which use its refiners).
- The **first scene of each dataset** includes process warm-up (up to 16 s on the old LM path) and is replaced by the
  dataset's median (`plot_compute.py`, `index_runs.py`).
- **GPU:** RTX 5090 on tum2 for sessions 1-4 and 7 and the compute plots; RTX 3070 for session 5 (2.5x slower on small
  scenes, 5-6x on 100 frames) and session 6. Runs that shared a GPU have contaminated times (named in each report);
  `<run>_t` reruns hold clean times.
- The TTO cost doesn't depend on the model (same frames and pixels), so the TTO advantage shrinks as the forward pass grows.

## Pitfalls found in the evaluation itself

- **Frame order changes the pose AUC.** `compute_pose` gets world-to-camera matrices, so `inv(T_i) @ T_j` isn't the
  relative pose and its translation depends on which camera is first. Sorting DTU scan1's frames moves AUC@3 27.1 → 33.9
  with identical predictions. TTO runs must keep the frame order (failure-mode report).
- **The reference view is a hidden variable** of DA3: on one ScanNet++ scene AUC@3 ranges 2.3-26.1 with the reference
  view alone. Keep `ref_view_strategy=first` when comparing ([gross failures](ideas/gross-failures-and-reference-view.md)).
- **7-Scenes is an unreliable reference.** GT depth is shifted 4-12 px horizontally against the RGB images (4 scenes
  checked; controls < 1 px), GT rotations are slightly non-orthonormal, and the GT is KinectFusion with the depth
  camera's intrinsics (fx 585 vs ~525 RGB; DA3 predicts ~530) (Brachmann et al., ICCV 2021). No TTO method moves
  7-Scenes AUC@3 off ~26-28 (full) / ~35 (dev), and its "focal error" of 8-10 % never decreases. Treat 7-Scenes changes
  as noise unless large.
- **BA leaves the scale free.** Refined cameras can be 0.2x to 125000x DA3's size while the saved depth is DA3's; the
  evaluator takes the scale from the poses, so fusion blew up (RAM). `run_tto_ba.py` rescales the depth; `init_from`
  in `run_tto_pba.py` rescales translations to DA3's scale (without it: a degenerate solution with AUC@30 = 10).
- **`results.npz` stays pinhole.** Neither radial model is written out, so the evaluator's fusion never sees the lens:
  radial lens models don't help ETH3D recon directly.
- **Old PBA configurations no longer reproduce bit-exactly** (sampling probabilities from the blurred grey image since
  session 3; `gray=True` default since 2026-11-02, earlier runs are RGB). Within noise.
- `open3d` must stay 0.19.0 (0.20.0 makes empty TSDF meshes, F1 ≈ 1 % without an error); `pycolmap` 3.10.0.
