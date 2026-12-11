# COLMAP from scratch as the classical SfM baseline (incremental and global mapper)
Status: answered (2026-12-07) · Area: baseline · Updated 2026-12-11

**Answer:** COLMAP from scratch with its defaults (GPU SIFT, exhaustive matching) reaches **63.8 AUC@3 / 79.5 AUC@30
(incremental mapper)** and 58.7 / 77.7 (global mapper) over the 81 pose scenes at 22-25 s per scene (image decoding excluded, as for every method): below every GMR
version (DéjàView 79.0-82.2 at 2.0-9.9 s, DA3-SMALL 65.4-76.7 at 1.2-9.1 s) and level with RoMa v2 + BA on DA3-SMALL
(62-65 at 13-130 s). It is only competitive on dense, textured captures (DTU 99.9, ETH3D 94.0 with the incremental
mapper; GMR DéjàView 99.9 / 99.0). It fails on HiRoom's sparse views (40.7; 72 % of frames registered) and on
ScanNet++ (incremental 60.6 with 80 % registered; global registers 99 % but 45.5, five of 20 scenes at AUC@3 ≈ 0);
GMR DéjàView 89.8 / 95.4 there. The global mapper registers more frames than the incremental one but is less accurate
(ETH3D 79.3, ScanNet++ 45.5). Refining the shared principal point (`refine_pp=1`) fixes the sub-degree precision on DTU
(AUC@1 51 → 83) and ETH3D (incremental AUC@3 94.0 → 97.3), but breaks DTU scan97 (AUC@3 60 / 67) and leaves the means
unchanged (63.6 / 58.6). Figure and table: `results/gmr/roma_compute.{png,md}` (grey squares, defaults only).

**Setup.** `scripts/colmap_sfm.py` in its own environment `.venv-colmap-cuda` (`pycolmap-cuda12` 4.2.1 from PyPI: SIFT and
matching on the RTX 5090, the mappers on the CPU, since the wheel's Ceres has no CUDA; the main `.venv` keeps pycolmap
3.10 for VGGT's BA code), Slurm wrapper `scripts/slurm_colmap.sh <datasets>`, scores
`scripts/colmap_score.py`. Per scene: the native images in the evaluator's frame order (HiRoom 1024², 7-Scenes 640x480,
ScanNet++ 1920x1440, DTU 1600x1200, ETH3D 6048x4032) → SIFT with COLMAP's defaults (≤ 8192 features, longest side
≤ 3200 px) → exhaustive matching + geometric verification → the incremental mapper and the global mapper (GLOMAP,
merged into COLMAP 4.0) from the same database. One shared camera per scene with the RADIAL model (f, cx, cy, k1, k2:
GMR's lens model); otherwise COLMAP's defaults (EXIF focal as the prior where the files have it; principal point not
refined in BA). Not the feed-forward model: the same numbers go next to both models in the plot, total time = COLMAP's
time (no forward pass).

**Protocol.** The largest reconstruction is kept; every pair with a frame outside it counts as a failure (error
infinite, in no AUC bin), and the tables give the registration rate. Pose only: COLMAP's dense MVS needs a CUDA build,
which the wheels don't have. Time = SIFT + matching + mapping per scene on a tum2 node (RTX 5090 + 16 CPU cores).

## Evidence
| date | setting (model, set, seeds, baseline) | change | result | source (report §, run names) |
|---|---|---|---|---|
| 2026-12-07 | COLMAP defaults (GPU SIFT, exhaustive, RADIAL shared camera, pp fixed), HiRoom 30 / 7-Scenes 7 / DTU-64 13 / ETH3D 11 scenes; vs GMR (`gmrv_all`) | incremental vs global mapper | AUC@3 (AUC@1, registered %, s per scene): incremental HiRoom 40.7 (26.7, 72 %, 1.1), 7-Scenes 24.0 (2.0, 99.6 %, 15.5), DTU 99.9 (50.7, 100 %, 24.7), ETH3D 94.0 (63.8, 98.9 %, 23.8); global 41.7 (30.6, 89 %, 1.2), 27.3 (2.5, 100 %, 11.3), 100.0 (50.8, 100 %, 19.9), 79.3 (54.9, 99.7 %, 16.3). GMR DéjàView base: 89.8 (60.4), 26.7 (2.5), 99.9 (84.2), 99.0 (82.4) at 0.6-4.6 s of TTO. COLMAP fails on HiRoom's sparse views (incremental registers 2-3 of 10-14 frames on 4 scenes); the global mapper registers more but scores the same, and breaks two ETH3D scenes with every frame registered (relief_2 19, delivery_area 26 AUC@3). DTU's AUC@1 floor (~0.5 deg) matches its principal point (823, 619) vs the fixed centre (800, 600) at f 2890 | job 5429, `workspace/tto/colmap/{incremental,global}` |
| 2026-12-07 | as above, ScanNet++ 20 scenes | incremental vs global mapper | incremental 60.6 AUC@3 (AUC@1 40.6, 80.2 % registered: 52-67 of 100 frames on the 5 worst scenes, 2-3 models each), global 45.5 (25.9, 99.4 %; 5 scenes at AUC@3 0-1 with 96-100 frames registered) at 71 / 68 s per scene; GMR DéjàView base 95.4, DA3-SMALL base 84.4 | job 5430 |
| 2026-12-07 | as above, all 81 scenes | `refine_pp=1`: shared principal point refined in the mappers' BA (same databases) | means: incremental 63.8 → 63.6 AUC@3, global 58.7 → 58.6. DTU AUC@1 50.7 → 82.9 (incr.) / 50.8 → 83.1 (global), but scan97 AUC@3 100 → 60 / 67 (its focal was already off: 2945 vs ~2890); ETH3D incremental 94.0 → 97.3 (AUC@1 63.8 → 85.1), global 79.3 → 81.9; HiRoom, 7-Scenes, ScanNet++ within 1.1 | jobs 5433, 5434, `workspace/tto/colmap/*_pp` |
| 2026-12-07 | all 81 scenes, mean of the 5 sets | COLMAP vs GMR / RoMa | AUC@3 / AUC@30 / s per scene: COLMAP incremental 63.8 / 79.5 / 26.4, global 58.7 / 77.7 / 23.5; GMR DéjàView turbo 79.0 / 96.3 / 1.7, base 82.2 / 96.8 / 3.3; GMR DA3-SMALL base 75.9 / 94.0 / 3.8; RoMa + BA DéjàView turbo 69.7 / 94.6 / 13.4. Metrics and poses archived in `results/pba/runs/colmap/<mapper>` | `plot_roma.py`, `knowledge/runs.csv` (model `colmap`) |
| 2026-12-11 | all 81 scenes, `plot_roma.py` (all methods) | time convention: image loading excluded for every method (GMR, RoMa, the forward passes and Glob3R are timed after loading); COLMAP's decoding, timed with its own reader (`pycolmap.Bitmap.read` grey, `scripts/time_image_loading.py`, job 5889, VC18, warm page cache, one thread), subtracted per scene | decoding 1.33 s per scene (HiRoom 0.07, 7-Scenes 0.44, ScanNet++ 1.11, DTU 1.22, ETH3D 5.89: 24 MP DSLR JPGs); it is 72 % of `feat_s` (1.85 s mean; ETH3D 6.64), at least 0.05 s of `feat_s` is left in every scene: the single reader thread is the bottleneck of the feature step, the GPU SIFT runs alongside. COLMAP incremental 26.40 → **25.07 s**, global 23.54 → **22.20 s** (pp refined 25.89 / 22.46); AUC unchanged. The forward times of GMR's models became per-scene means at the same time (DéjàView 1.27 s instead of the median 0.96 s): GMR DéjàView 2.0-9.9 s, DA3-SMALL 1.2-9.1 s | `workspace/tto/image_loading/colmap.json`, `results/gmr/roma_compute.md` |

## Open / don't repeat
- Smoke test (job 5384, 2026-12-06; HiRoom `20241230/828738/cam_sampled_08`, DTU scan105): the GPU wheel runs on the 5090
  (DTU 64 frames: SIFT 1.9 s vs 5.8 s on 16 cores, matching 12.5 vs 21.0 s; mapping 17 s incremental / 13 s global
  either way). HiRoom: incremental registered 16/23, global 21/23; DTU 64/64 both. The global mapper warns that it wants
  focal priors (no EXIF in these sets); left at the default (no `view_graph_calibrator`).
- Scoring pitfall: DA3's `se3_to_relative_pose_error` computes `inv(P_i) P_j` of world-to-camera poses, which depends on
  the world frame; `compute_pose` aligns both trajectories to frame 0 first. Without that alignment (first scorer
  version) DéjàView's raw poses scored AUC@3 0 instead of 86.7. `colmap_score.py` aligns to the first registered frame.
- Runtime: about 1 h on one node for all 81 scenes (jobs 5429 + 5430: 18 + 28 min; a `refine_pp` rerun 22 min). The
  SQLite databases (6 GB) stay in `workspace/tto/colmap/db` for reruns of the mappers.
- Untested: the global mapper's focal priors (`view_graph_calibrator`, which its warning suggests), sequential or
  vocabulary-tree matching (faster than exhaustive, likely less robust here), more SIFT features, learned features
  (SuperPoint + LightGlue in COLMAP); and a "BA on top of feed-forward" system baseline (GLUEMAP with our models,
  Glob3R), the next comparison.
- Recon F1 with COLMAP's poses would need either a CUDA MVS build or a hybrid (COLMAP poses + feed-forward depth).

Related: [guided-match-refinement](guided-match-refinement.md), [fast-sparse-ba](fast-sparse-ba.md), [track-ba](track-ba.md)
