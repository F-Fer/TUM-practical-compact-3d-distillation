# GLUEMAP as the "global SfM on top of a feed-forward model" baseline (its Pi3 default, then our models in it)
Status: answered (Pi3, DéjàView and DA3-SMALL on all 81 scenes, 2026-12-08; open: does the BA fix cost precision) · Area: baseline · Updated 2026-12-11

**Answer:** GLUEMAP registers every frame of all 81 pose scenes with every backbone. With its default Pi3 it reaches **71.5 AUC@3 / 94.7 AUC@30** at **~302 s per scene**
(HiRoom 70.4, 7-Scenes 25.8, ScanNet++ 75.0, DTU 99.9, ETH3D 86.4 with a RADIAL camera), with DéjàView in Pi3's place
**73.1 / 94.6** at ~291 s (75.1, 27.4, 76.7, 100.0, 86.1): the backbone changes little, DéjàView is slightly ahead.
Over DéjàView alone (58.7 / 94.0) GLUEMAP adds 14.4 AUC@3, from DTU (79.5 → 100), ETH3D (36.0 → 86.1, with the lens
model) and ScanNet++ (72.0 → 76.7); on HiRoom (76.0 → 75.1) and 7-Scenes (29.8 → 27.4) it ends slightly below the
raw prediction. With DA3-SMALL as the backbone: **64.5 / 90.2** at ~274 s (51.1, 24.4, 69.1, 99.9, 77.6), +50 over
DA3-SMALL alone (14.4 / 75.0) but 7-9 below GLUEMAP with Pi3 or DéjàView: unlike GMR, GLUEMAP does not make up for
the weaker model (HiRoom and ETH3D failures, below). GMR on the same DéjàView prediction is 9.1 AUC@3 higher at ~1/80 of the time (base 82.2 / 96.8 at
3.6 s total; every GMR version 79.0-82.2 at 2.0-9.9 s; image loading excluded everywhere), and the better DA3-SMALL GMR versions (base 75.9, precise
76.7) are above GLUEMAP with any backbone; on DA3-SMALL GLUEMAP is at GMR turbo's level (65.4 / 90.6 at ~1.2 s). GLUEMAP is above COLMAP (incremental 63.8 / 79.5 at 25 s), its AUC@30
is at GMR's level, but it is less precise: HiRoom 75.1 vs GMR DéjàView base 89.8, ScanNet++ 76.7 vs 95.4, ETH3D 86.1
vs 99.0. Figure: `results/gmr/roma_compute.png`.

**Why.** GLUEMAP (Pan, Schönberger, Pollefeys, CVPR 2026, arXiv 2605.26103, `third_party/gluemap` at `adc9e4b`) is the
COLMAP group's pipeline for exactly our setting: a feed-forward model's poses and depth refined by global SfM and BA.
It takes a swappable backbone (Pi3 / Pi3X / VGGT / MapAnything; a custom one through `LocalInference.predict`
returning depth, confidence, extrinsics, intrinsics), so beyond the system-level number with its default Pi3, our
models can run inside it: the same feed-forward start, GLUEMAP's refinement vs GMR's.

**Pipeline** (per scene): SALAD retrieval graph (100 neighbours) → Doppelgangers++ (MASt3R) pair check → the
backbone on local star configurations at 518 px → rotation, intrinsics and similarity averaging + global BA → SIFT
track snapping and augmented BA (`gluemap_aba`). Defaults from its `configs/base.yaml` (SIMPLE_PINHOLE, one camera per
image size).

**Setup.** `git submodule update --init --recursive third_party/gluemap` (SALAD, Doppelgangers++, Pi3 etc. are
nested submodules), then `scripts/setup_gluemap.sh` (Slurm; idempotent): micromamba env `/scratch/vc17/pr26rb00/envs/gluemap` from
conda-forge (Ceres / Eigen / METIS / Boost / compilers for the C++ extension `pygluemap`, PyTorch from conda-forge with
CUDA ≥ 12.8: GLUEMAP pins torch 2.4.1 + CUDA 12.4, which can't run on the RTX 5090), its pip pins otherwise (opencv
headless: no libGL on the nodes), editable build, checkpoints in `/scratch/vc17/pr26rb00/gluemap/checkpoints`
(Pi3, SALAD, VGGSfM tracker, Doppelgangers++). Driver `scripts/gluemap_run.py` (loads the models once, one untimed
warm-up scene, GLUEMAP's own `run_single_dataset` per scene, output in the COLMAP baseline's npz format), Slurm
`scripts/slurm_gluemap.sh <datasets>`, scores `scripts/colmap_score.py` (unregistered frames: failed pairs, as for
COLMAP). Time = wall time per scene without model loading (retrieval + pair check + star inference + mapping +
refinement) on one RTX 5090 + 16 cores.

## Evidence
| date | setting (model, set, seeds, baseline) | change | result | source (report §, run names) |
|---|---|---|---|---|
| 2026-12-07 | GLUEMAP defaults (Pi3, SIMPLE_PINHOLE), DTU scan105 (64 frames) + HiRoom `20241230/828738/cam_sampled_08` (23), RTX 5090 | smoke test | DTU: 64/64 registered, AUC@3 100 / AUC@1 50.5 (principal point fixed at the centre, as COLMAP: 50.7) in 396 s (pair check 101, Pi3 stars 147 of which VGGSfM tracking ~60 %, rest 139); HiRoom: 23/23, AUC@3 93.1 / AUC@30 99.3 in 62 s (COLMAP incremental and global: 40 / 80, 1.7 s). A whole-scene warm-up took 424 s, so these times are not first-call costs. | job 5477, `workspace/tto/gluemap/pi3` (both scenes copied there) |
| 2026-12-08 | as above, HiRoom 30 / 7-Scenes 7 / DTU-64 13 / ETH3D 11 scenes (ScanNet++ still running), vs COLMAP and GMR DéjàView base (colmap-baseline) | GLUEMAP with Pi3 | every frame registered in every scene. AUC@3 (AUC@30, s per scene): HiRoom 70.4 (95.0, 25), 7-Scenes 25.8 (85.5, 576), DTU 99.9 (100.0, 291; AUC@1 50.4, the fixed principal point), ETH3D **15.0** (78.7, 180). COLMAP incremental: 40.7 / 24.0 / 99.9 / 94.0, GMR DéjàView base: 89.8 / 26.7 / 99.9 / 99.0. ETH3D is low on every scene (3.5-32.2): the benchmark's ETH3D images are the raw DSLR JPGs (`dslr_calibration_jpg/cameras.txt`: THIN_PRISM_FISHEYE, k1 ≈ 0.21, f ≈ 3410), and SIMPLE_PINHOLE can't model them (focal 3490-3558). COLMAP used RADIAL, GMR `radial=2`. | jobs 5482, 5483, `workspace/tto/gluemap/pi3` (ETH3D moved to `pi3_eth3d_pinhole`) |
| 2026-12-08 | as above, ETH3D 11 scenes | `camera_model=eth3d:RADIAL` (k1, k2 from 0, refined in GLUEMAP's BA) | AUC@3 15.0 → **86.4** (AUC@30 78.7 → 95.5, AUC@1 58.3), all frames registered, 205 s per scene (+14 %). Focal 3402-3428 on every scene (calibration ≈ 3410; pinhole 3490-3558), k1 ≈ -0.097, k2 ≈ 0.065. Weak scenes: relief 40.7, office 54.3, facade 82.2; the rest 90-99.6. COLMAP RADIAL: incremental 94.0, global 79.3; GMR DéjàView base 99.0 | job 5510, `workspace/tto/gluemap/pi3_radial` (copied into `pi3`) |
| 2026-12-08 | GLUEMAP with Pi3, all 81 pose scenes (ETH3D RADIAL), RTX 5090 + 16 cores; vs GMR / RoMa / COLMAP in `plot_roma.py` | full run | 100 % registered everywhere; AUC@3 **71.6** (AUC@30 94.7), 305.6 s per scene: HiRoom 70.4 (25 s), 7-Scenes 25.8 (576 s), ScanNet++ 75.7 (AUC@30 97.3, 696 s), DTU 99.9 (291 s), ETH3D 86.4 (205 s). GMR DéjàView base 82.2 / 96.8 at 3.3 s; COLMAP incremental 63.8 / 79.5 at 26 s | jobs 5480-5483, 5510; `results/pba/runs/gluemap/pi3_unfixed` (`runs.csv` gluemap/pi3_unfixed; before the fix below) |
| 2026-12-08 | Pi3 as above; the 5 scenes with broken frames (ScanNet++ 7bc286c1b6, cc5237fd77, bde1e479ad, acd95847c5, ETH3D office) rerun with `fix_virtual_only=1`, the 2 HiRoom ones from the fix test (job 5516) | GLUEMAP bug fix (below) | no non-rotation left; AUC@3 before → after 66.6 → 65.5, 63.6 → 48.7, 77.2 → 79.5, 84.5 → 82.9, office 54.3 → 54.3 (AUC@30 73.5 → 77.9). cc5237fd77 is worse on every frame (median per-frame error 1.42° → 1.97°; DéjàView 1.51°), not at the held frame: run-to-run variation or a side effect of the fix (open, below). All 81 scenes: **71.5 / 94.7** (ScanNet++ 75.7 → 75.0), 302 s | job 5518; `results/pba/runs/gluemap/pi3` (`runs.csv` gluemap/pi3) |
| 2026-12-08 | GLUEMAP with DéjàView as the backbone (K = 12, 504 px, `scripts/gluemap_ours.py`), all 81 scenes, `fix_virtual_only=1`, ETH3D RADIAL; vs GLUEMAP + Pi3, DéjàView alone (`dvlt/eval`), GMR DéjàView base (`gmrv_all/k_m384`) | backbone swap | 100 % registered, no non-rotation. AUC@3 **73.1** (AUC@30 94.6), 291 s per scene: HiRoom 75.1 (92.7, 27 s), 7-Scenes 27.4 (86.3, 628 s), ScanNet++ 76.7 (97.3, 600 s), DTU 100.0 (100.0, AUC@1 52.2, 313 s), ETH3D 86.1 (96.7, AUC@1 50.0, 218 s). vs Pi3 in GLUEMAP +1.5 (HiRoom +4.7, 7-Scenes +1.6, ScanNet++ +1.7, DTU +0.1, ETH3D −0.3); vs DéjàView alone (58.7: 76.0, 29.8, 72.0, 79.5, 36.0) +14.4; vs GMR base (82.2: 89.8, 26.7, 95.4, 99.9, 99.0) −9.1. HiRoom AUC@30 92.7 (Pi3 95.0) from two failures: 828766/cam_sampled_10 14.6 / 36.6 (Pi3 52.5 / 93.1; no held frame) and 828760/cam_sampled_04 0.7 / 47.1 (Pi3 1.5 / 54.1). The fix held 1-3 frames in 9 scenes, 7 of them the scenes where Pi3 broke: the loss of observations depends on the scene, not the backbone | jobs 5492, 5493; `results/pba/runs/gluemap/dvlt` (`runs.csv` gluemap/dvlt) |
| 2026-12-08 | GLUEMAP with DA3-SMALL as the backbone (504 px, DA3's camera decoder, `scripts/gluemap_ours.py`), all 81 scenes, `fix_virtual_only=1`, ETH3D RADIAL; vs GLUEMAP + Pi3 / DéjàView, DA3-SMALL alone (`DA3-SMALL/eval`), GMR DA3-SMALL (`gmrv_all`) | backbone swap | 100 % registered, no non-rotation (fix held 1-3 frames in 10 scenes). AUC@3 **64.5** (AUC@30 90.2), 274 s per scene: HiRoom 51.1 (83.4, 26 s), 7-Scenes 24.4 (81.8, 575 s), ScanNet++ 69.1 (96.0, 557 s), DTU 99.9 (100.0, 303 s), ETH3D 77.6 (89.8, 220 s). vs DA3-SMALL alone (14.4 / 75.0: 9.5, 14.5, 9.0, 30.7, 8.6) +50.1; vs GLUEMAP + Pi3 −7.0, + DéjàView −8.6; vs GMR base (75.9 / 94.0: 76.2, 26.6, 84.4, 100.0, 92.4) −11.4, GMR turbo 65.4 / 90.6. Failures where Pi3 and DéjàView succeed: HiRoom 828774/cam_sampled_23 0.0 / 24.7 (Pi3 46.7 / 93.0, DéjàView 63.0 / 95.7), 828791/cam_sampled_12 1.4 / 39.4 (46.7 / 93.6, 37.2 / 93.6), ETH3D delivery_area 12.8 / 47.8 (97.8, 94.7); 828766/cam_sampled_10 2.0 / 13.2 (DéjàView also fails there). Principal point at the image centre (DA3's camera decoder), as Pi3's | jobs 5494, 5495; `results/pba/runs/gluemap/da3-small` (`runs.csv` gluemap/da3-small) |
| 2026-12-11 | all 81 scenes, `plot_roma.py` (all methods) | time convention: image loading excluded for every method; one decoding of the scene's images with GLUEMAP's reader (PIL `Image.open(...).convert("RGB")`, `scripts/time_image_loading.py`, job 5889) subtracted per scene. Its stages (SALAD retrieval, pair check, stars at 1024 px, track snapping) decode the images again; those stay in | decoding 0.97 s per scene (ETH3D 3.84); Pi3 303.1 → **302.2 s**, DéjàView 292.3 → **291.3 s**, DA3-SMALL 275.1 → **274.1 s**; `preproc_s` (SALAD retrieval with its loading) exceeds the decoding by ≥ 0.04 s in every scene. GMR DéjàView base is now 3.6 s total (mean forward 1.27 s instead of the median 0.96 s): ~1/80 of GLUEMAP + DéjàView's time | `workspace/tto/image_loading/pil.json`, `results/gmr/roma_compute.md` |

## Open / don't repeat
- **Setup done (job 5475, 2026-12-07):** PyTorch 2.13 + CUDA 12.9 from conda-forge (sm_120 in the arch list, matmul
  on the 5090), GLUEMAP's pinned Eigen 3.4.0 / Ceres 2.2.0 / METIS 5.1.0 / Boost 1.85.0, pycolmap-cuda12 4.0.4 (CUDA),
  `pygluemap` built, all GLUEMAP imports work. Three failed attempts before: 5447 (the compute nodes have no `curl`;
  downloads go through Python), 5462 (micromamba finds `__cuda` through `nvidia-smi`, which fails on the nodes with an
  NVML driver/library mismatch although CUDA works, so the GPU PyTorch was unsolvable; `CONDA_OVERRIDE_CUDA=12.8`),
  5466 (no `git` on the nodes for pip's git install of LightGlue; git from conda-forge). uniception pulls PyPI's
  torchaudio (built for another torch, imported only by uniception's install scripts): uninstalled.
- **torch ≥ 2.6:** `torch.load` defaults to `weights_only=True` and refuses the Doppelgangers++ checkpoint (pickled
  objects); `gluemap_run.py` sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (the smoke test in 5475 failed there).
- MASt3R (Doppelgangers++) warns "cannot find cuda-compiled version of RoPE2D, using a slow pytorch version": GLUEMAP's
  install never compiles CroCo's `curope`, so upstream runs the same way. Check its share of the time (`twoview_s`)
  before deciding whether to build it (it would need `cuda-nvcc` and a build outside the submodule).
- **All 81 scenes with Pi3** (2026-12-07 evening): `workspace/tto/gluemap/pi3`, jobs 5480 (ScanNet++) and 5482
  (HiRoom, 7-Scenes, DTU, ETH3D), each followed by a continuation job for scenes left after the 6 h limit (5481, 5483,
  `--dependency=afterany`; job chains rearranged on 2026-12-08 when another user took the second node). Estimated ~8 GPU-hours from the DTU timing (pair check grows with the number of pairs, the
  stars with the frames). The driver now warms up on 16 frames (`warmup_frames`) and keeps only the final sparse
  model per scene (`sparse/<ds>/<scene>`; the work dir is ~240 MB per DTU scene and `/scratch/vc17` was 86 % full).
- GLUEMAP's pinned pycolmap 4.0.4 lacks `ReprojectionErrorType`, so its observation filter falls back to the
  Python version (~3 s per call, several calls per scene); upstream with its own pins does the same.
- **Our models as the backbone** (`scripts/gluemap_ours.py`, `gluemap_run.py model=dvlt|da3-small`): GLUEMAP's star
  images (518 px, [0, 1]) resized to longest side 504 (multiples of 14, as in our benchmark), DéjàView K = 12 with
  poses from its rays (as `baselines.py`), DA3's network without its API (camera decoder); depth upsampled back,
  intrinsics scaled per axis, poses relative to the first view. Registered by patching `create_local_inference` in
  `gluemap.controllers.star_inference` at runtime. Env additions (`--no-deps`): accelerate 1.8.1, open3d 0.19.0
  (DéjàView imports both at module level), addict. Smoke test on two HiRoom scenes (`workspace/tto/gluemap_smoke_{dvlt,da3-small}`):
  the first (job 5487) failed at loading for both: open3d imports plotly and dash at import time (its requirements
  are now installed, pinned to the main .venv's versions, also in `setup_gluemap.sh`), and the DA3-SMALL checkpoint
  has no LayerNorm weights in the aux head's levels 1-3 (`head.scratch.output_conv2_aux.{1,2,3}.2`), which DA3's own
  `from_pretrained` (strict=False) leaves at PyTorch's init, as every benchmark run did; `gluemap_ours.py` now loads
  the same way and asserts that nothing else is missing. Second smoke test: job 5512. Then all 81 scenes each
  (`workspace/tto/gluemap/{dvlt,da3-small}`): two Slurm chains of one job at a time, ScanNet++ 5480 → 5487 (smoke) →
  5492 (DéjàView) → 5494 (DA3-SMALL) → 5496 (continuations), the other sets 5518 (Pi3 rerun) → 5493 → 5495 → 5497,
  released 2026-12-08 02:05 with `fix_virtual_only=1` and ETH3D RADIAL; all nodes were busy until 03:42, so the
  chains were reordered for DéjàView first: 5492 → 5518 → 5494 → 5496 and 5493 → 5495 → 5497. DéjàView finished at
  07:39 (100 frames: ~10 min per scene, like Pi3), DA3-SMALL at 10:52 (~9 min); the continuation jobs found
  nothing left.
- **Principal point:** GLUEMAP median-averages the backbone's intrinsics per camera (`intrinsics_averaging`) and its
  BA keeps the principal point fixed. Its Pi3 adapter puts it at the image centre; ours pass the predicted one, so the
  DéjàView runs used one 0.07-0.2 % off centre (DA3-SMALL's is at the centre) (ETH3D 3016 vs 3024 px, ScanNet++ 958.7 vs 960, HiRoom 511 vs 512):
  at most 0.14° of ray tilt, mostly absorbed as a rotation, not rerun. Centring it in `gluemap_ours.py` would match
  Pi3's convention exactly.
- **Open: does the fix cost precision?** Pi3 ScanNet++ cc5237fd77 63.6 → 48.7 AUC@3 after the fix, uniformly over
  its frames (evidence above). The held frame keeps its virtual residuals, so a poor global pose could pull shared
  virtual points; or it is run-to-run variation (unmeasured on 100-frame scenes; HiRoom ~2 points). Test: the scene
  with `fix_virtual_only=0` and `=1`, twice each (~40 GPU-min). If the fix is the cause, the alternative is to drop
  that frame's virtual residuals instead of holding it.
- **ETH3D camera model:** `gluemap_run.py camera_model=ds:MODEL,...` (GLUEMAP's own `--camera_model`, per dataset;
  default `eth3d:RADIAL`, the others keep SIMPLE_PINHOLE). GLUEMAP builds every camera with
  `create_from_model_id`, so the extra parameters start at 0, and its BA refines them (pycolmap's default
  `refine_extra_params`). It fixes ETH3D (evidence above), so the GLUEMAP rows use it; the DéjàView / DA3-SMALL
  jobs started after the change and use it too.
- **GLUEMAP bug, frames without real observations** (found 2026-12-08 in the backbone smoke tests): its augmented
  BA (`gluemap/estimators/augmented_bundle_adjustment.py`) builds pycolmap's BA problem from the real (SIFT)
  observations, then adds the virtual residuals (backbone depth) on each frame's 7-parameter pose block
  `rig_from_world.params`. When the reprojection filter has removed every real observation of a frame, pycolmap
  never added that block, so the virtual residuals introduce it without the quaternion manifold and Ceres moves the
  quaternion coefficients freely: the frame ends "registered" with a non-rotation (|q| up to 1e5, its pairs fail
  completely). First Pi3 run: 12 of 4204 frames in 7 scenes (ScanNet++ 7bc286c1b6 ×2, cc5237fd77, bde1e479ad,
  acd95847c5; ETH3D office ×5, which explains its 54.3; HiRoom 828763/cam_sampled_12, 828760/cam_sampled_04).
  DéjàView and DA3-SMALL as backbones hit it in both smoke scenes (frame 0 of 828744/cam_sampled_04 lost all
  observations after a 2° coarse error: AUC@30 2.3 / 2.5). `gluemap_run.py fix_virtual_only=1` (default; runtime
  patch of `_add_virtual_track_residuals`) holds such a frame's pose at the global estimate (pyceres 2.6 has no
  product manifold for the 7-parameter block); frames with real observations are optimised as before. Test (job
  5516, `workspace/tto/gluemap_fixtest_{dvlt,pi3,da3-small}`): it fires for 1-2 frames per BA call, no non-rotation
  is left; HiRoom 828744/cam_sampled_04 DéjàView 0.0 → 55.1 AUC@3 (AUC@30 3.4 → 95.4), DA3-SMALL 0.0 → 23.7 (2.5 →
  89.8); unaffected scenes move by run-to-run noise (DéjàView 828738/cam_sampled_08 68.4 → 66.5; the two affected
  Pi3 HiRoom scenes 1.5 → 1.5, 44.4 → 45.2). The 7 affected Pi3 scenes: the two HiRoom ones from this test, the
  other five rerun (job 5518); the unfixed ones are in `workspace/tto/gluemap/pi3_unfixed`.
- Smoke results before the fix (HiRoom 828738/cam_sampled_08, where no frame broke for DéjàView): DéjàView 68.4 /
  96.8 AUC@3 / AUC@30 vs Pi3 93.1 / 99.3; rotations as good as Pi3's (median ≤ 1°), pairs under 1° 57 % vs 85 %.
- Pi3 timing on the benchmark: HiRoom 10-19 frames 12-48 s, ScanNet++ 100 frames 638 s (pair check 248, stars 199,
  rest 180), all frames registered so far.

Related: [colmap-baseline](colmap-baseline.md), [guided-match-refinement](guided-match-refinement.md), [fast-sparse-ba](fast-sparse-ba.md)
