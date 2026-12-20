# GMR: the papers we have to compare against

Literature sweep of 2026-12-19 (alphaXiv full-text search and reading of the closest papers; written by Claude for Finn).
It extends the prior-work table in `knowledge/ideas/guided-match-refinement.md` (checked 2026-11-26), which is now out
of date: eight relevant papers appeared in the three weeks since. The area moves monthly; re-check before writing.

**What GMR claims, so what a competitor is.** GMR takes the cameras and depth of a feed-forward model (3DFM), uses the
induced geometric warp of every covisible pair as the coarse correspondence, corrects it with RoMa v2's small
convolutional refiners fine-tuned on feed-forward errors, and runs a GPU BA with free points and a lens model. A paper
competes with GMR if it **refines a 3DFM's output with image evidence to reach SfM-level pose accuracy, fast**. The
axes on which we have to win or at least hold: pose accuracy at tight thresholds (AUC@1 where the GT is precise),
end-to-end time, robustness to a weak initialisation, and the dense geometry that comes out.

**Is the combination still new?** Yes, as of 2026-12-19. No paper found uses the 3DFM's induced warp as the coarse
match *and* refines it with a learned module trained on feed-forward errors before a BA on unordered images. The
closest mechanisms: EPO (induced edge reprojection, hand-designed residual), MASt3R-SLAM (induced warp, hand-written
local search, two views), DROID-style SLAM (induced flow + learned update, but video, own features, trained from
scratch), Glob3R (learned refiners, but on its own head's coarse warp).

## Summary: the comparison set

| priority | paper | why | have it? | effort |
|---|---|---|---|---|
| **must run** | EPO revisited (2612.18375) | same task, matching-free, seconds, six 3DFMs > 80 AUC@1, code released | no | medium (code public) |
| **must run** | Keystone (2611.39121) | same task with local features, "refinement matters more than init", strong simple baseline | no | medium-high (LoMa + COLMAP BA rounds; code status unknown, re-implementable) |
| **must run** | LoopMap (2612.10865) as init *and* as baseline | strongest 3DFM, claims BA adds nothing on ≤ 128 views | no | low-medium (weights released) |
| **must run** | COLMAP / GLOMAP on **LoMa or FlexGlue** matches | the classical reference every competitor uses; ours runs on SIFT and is weak (DTU AUC@1 51) | SIFT only | medium |
| must run | RoMa v2 + sparse BA (= GGPT's SfM stage, 2603.11174) | the dense-matcher hybrid; GMR replaces exactly its coarse stage | yes (our RoMa + BA) | done, check it matches GGPT's recipe |
| should run | BLASt3R (2609.05210) | hybrid with a trained fast multi-view matcher, offline + online, GPU BA | no | high unless code is out |
| should run | VGGT + BA (VGGT's tracker + BA) | the default "3DFM + BA" baseline in every paper | partly (Antonin's `tracker=vggsfm`) | low |
| have | GLUEMAP (2605.26103), Glob3R (2607.09225) | hybrid global SfM; learned matching on 3DFM features | yes | done |
| cite | DeepBA (2611.18256, TUM) | learned BA from matches; weak at tight thresholds | – | – |
| cite | Refin3R (2611.23051), Scaffold3D (2611.41905), GGPT's point transformer | dense geometry from SfM points: the route to better F1 | – | – |
| cite | GeoPilot (2612.22227), PosePlaner (2610.34845), AdaVGGT (2612.03732) | other ways to refine 3DFM poses; small gains | – | – |
| cite | MASt3R-SLAM, RoMa-Ω, DROID-SLAM / MegaSaM / ViPE, PixSfM, Detector-Free SfM, Dense-SfM, MV-RoMa | mechanism ancestors | – | – |

## 1. Direct competitors (same task)

### EPO revisited: Edge-based Pose Optimization for 3D Foundation Models Revisited (2612.18375, 11 Dec 2026)
Graz / ETH Zürich / Microsoft (D'Urso, Pan, Barath, Pollefeys, Fraundorfer). Code: github.com/mattiadurso/EPO.

- **Method.** Frozen 3DFM. Canny edges of each image are back-projected with the 3DFM depth and projected into
  overlapping views; residual = distance to the nearest edge (distance-transform field). Fixes three failure causes
  of the original EPO: ambiguity (8 orientation-binned fields, mutual check), discretisation (2x-resolution fine stage,
  tangent-line sub-pixel residual), conditioning (explicit parameters, LM with analytic Jacobians, free per-edge depth
  scale eliminated by Schur complement). Warm start with 100 Adam steps of old EPO. Focal, distortion and principal
  point refined. Optional feature-metric stage (+≤ 1 AUC@1). Dense depth refit from the edge depths. Custom Triton
  kernels; optimised VGGT-Ω inference.
- **Numbers.** ETH3D AUC@1 VGGT-Ω 23.1 → 86.4 (87.4 with features); COLMAP + LoMa 84.7. On ETH3D + DTU (mean
  AUC@1 / @3, s per scene end-to-end, RTX 4090): VGGT-Ω 85.3 / 94.8, 5 s; π³X 82.9 / 92.6, 15 s; DA3-Giant 80.2 /
  89.9, 9 s; **DéjàView 81.9 / 92.1, 11 s**; Solv3R 83.9 / 94.0, 12 s; LoopMap 69.4 → 86.2 / 95.2, 14 s. Five more
  datasets (TerraSky3D, ScanNet++, Mip-NeRF 360, T&T, 7-Scenes with COLMAP GT, AUC@3/5): DéjàView 81.7 / 87.7 at 32 s.
  Sparse-view DL3DV with 3DGS PSNR; online SLAM (best ATE on 6 of 8 datasets); relocalisation; Zip-NeRF 1-2k images in
  7-13 min.
- **Against GMR.** Same niche (seconds, any 3DFM, no keypoint matching). Their measurement is hand-designed (edges);
  ours is learned (refiner trained on feed-forward errors) and dense. Their weakness is the edge basin: they need a
  warm start and a coarse-to-fine schedule; our learned capture range is measured (`gmr_basin`). Rough, **not
  comparable** reference: DéjàView + GMR base on the DA3 benchmark's ETH3D / DTU-64 reaches about 82 / 84 AUC@1 at
  3.6 s total on a 5090 (different scenes, frame counts, GPU). Low-texture rooms (HiRoom) should be hard for both.
- **To run.** EPO on our 81 scenes from DéjàView and DA3-SMALL (the weak start is the interesting test: they never
  start from anything that bad); GMR on their ETH3D / DTU AUC@1 protocol from VGGT-Ω, π³X, DéjàView, LoopMap; same GPU.

### Keystone: Proper Refinement Matters More Than Accurate SfM Initialization (2611.39121, 28 Nov 2026)
CTU Prague / Comenius / Southeast (Aung, Kocur, Ding, Sattler, Kukelova). Project page keystone-refine.github.io
(code status not checked).

- **Method.** Take cameras from anything (3DFM, COLMAP, hybrid), match LoMa-B features (4,096 keypoints, exhaustive
  for small sets, retrieval for large), then R = 5 rounds of triangulation + COLMAP global BA (soft-ℓ1) with track
  completion / merging / filtering, 5 inner loops each. The 3DFM's depth is deliberately not used (lifting depth was
  2-14 AUC@1 worse than triangulation). Large scenes: two interleaved chunk partitions + similarity averaging.
- **Numbers.** ETH3D distorted (AUC@1 / @3): DéjàView 5.2 / 29.8 → 75.1 / 88.6; VGGT-Ω 75.3 / 88.9; GLUEMAP 41.1 /
  71.8 → 75.9 / 89.8; COLMAP 55.8 / 77.4 → 70.9 / 84.2. Across seven 3DFMs the AUC@3 spread shrinks 44 → 11 points.
  Also IMC2021, SMERF, Rotunda (strong distortion), ETH3D-SLAM and Aachen sequences, LaMAR / Aachen DB (thousands
  of images). Time: CPU BA, ~21 min summed over ETH3D (~1.6 min per scene, two thirds global BA).
- **Against GMR.** The simplest strong baseline and the one reviewers will ask for. It needs a matcher + CPU BA rounds
  (minutes); GMR needs no detector, no matcher and runs on the GPU (seconds). Their thesis ("the initialisation matters
  less than the refinement") overlaps our project question; our angle is where it stops (DA3-SMALL, capture range).
  Note their finding that 3DFM depth hurts: GMR also triangulates free points and only uses depth for the warp.
- **To run.** Keystone on our 81 scenes from DéjàView and DA3-SMALL; ideally with their code, otherwise LoMa +
  pycolmap rounds following their §3 (document the re-implementation).

### GGPT's SfM stage: RoMa v2 + sparse BA + DLT (2603.11174, Mar 2026; ETH Zürich)
- **Method.** 3DFM initialisation, dense matches between all pairs (RoMa + UFM, later RoMa v2), cycle-consistency
  filter, BA on a few high-confidence anchor tracks per image (SuperPoint saliency), then DLT triangulation of all
  matches. (GGPT's point transformer, which refines the dense points, is a separate contribution, see §3.)
- **Numbers.** ETH3D (~36 views) AUC@1 / @3 81 / 85 in 38 s excluding matching (RoMa v1); matching dominates (RoMa v2
  10 s for 16 views). Used as the SfM front end of Refin3R and Scaffold3D.
- **Against GMR.** This *is* the pipeline GMR shortcuts: GMR keeps the refiners and replaces RoMa's coarse stage with
  the 3DFM warp. Our "RoMa v2 + BA" baseline is the same idea; check that its settings are as strong as GGPT's
  (cycle check, anchor selection, full-resolution matching) so no reviewer can call it a weak baseline.

### BLASt3R: Bundle Adjustment of Any Image Set with Multi-View Matching and Monocular Priors (2609.05210, Sep 2026)
NAVER LABS Europe (Leroy, Weinzaepfel, Revaud). Project page europe.naverlabs.com/blast3r.

- **Method.** A trained streaming multi-view dense matcher (MUSt3R-style memory, CroCo init, large data mixture),
  monocular "adjustable pointmaps" (a 16-component depth basis), and one GPU BA over cameras, tracks and depth
  coefficients. Same pipeline offline and online; retrieval keeps cost linear.
- **Numbers.** ETH3D mAA@30 98.5 (COLMAP 82.0, VGGT + BA 88.4, DF-SfM 89.0); T&T; Co3D / Re10K; TUM-RGBD ATE best
  among uncalibrated. 70x faster than VGGT + BA at 200 frames (H100). Weaker in sparse views (Refin3R's table).
- **Against GMR.** A trained matcher instead of the 3DFM's warp, heavy training budget. Relevant as the "one BA for
  offline and online" system and as a speed reference. Run it only if code and weights are public.

### LoopMap: Structure-from-Motion by Looping a Feedforward Transformer (2612.10865, 7 Dec 2026)
Meta Reality Labs / CMU (Pan, Keetha, Schönberger, ...). Weights and code released.

- **Method.** VGGT-Ω post-trained into a looped latent optimiser (image tokens re-injected each iteration, random
  depth training, adaptive stopping). Best average pose over 23 datasets; "BA does not further improve its poses on
  ≤ 128 views" (but still slightly on long sequences).
- **Against GMR.** Not a refinement method but the strongest initialisation, and a direct challenge to the premise that
  refinement is needed. EPO already shows refinement still lifts it (69.4 → 86.2 AUC@1 on ETH3D + DTU). We must show
  GMR on top of LoopMap, and LoopMap alone as a baseline at its time cost.

## 2. Baselines a reviewer expects in the pose table

- **COLMAP / GLOMAP on learned matches.** EPO and Keystone use LoMa (2604.04931); Keystone also FlexGlue (2610.32976),
  which is better on repeated structures (ETH3D AUC@3: COLMAP + LoMa 75.4, + FlexGlue 81.7). DeepBA's table shows the
  same effect on DTU (COLMAP RRA@3 87 with SIFT, 100 with eLoFTR). Our COLMAP baseline uses GPU SIFT: keep it, but
  add COLMAP or GLOMAP on LoMa.
- **VGGT + BA.** VGGT's own tracker + BA (`demo_colmap.py`); in every hybrid paper's table. Antonin's track BA with
  `tracker=vggsfm` is close to it.
- **GLUEMAP, Glob3R.** Done on all 81 scenes (`knowledge/ideas/gluemap-baseline.md`, `glob3r-baseline.md`).
- **MASt3R-SfM.** Common in tables, slow (minutes); optional.
- **InstantSfM (2510.13310), FastMap (2505.04612).** GPU / first-order SfM, speed references; optional.

## 3. Related work to cite and position (not to run)

**Mechanism ancestors of GMR.**
- MASt3R-SLAM (2412.12392): "iterative projective matching", the two-view pointmap's warp refined by a hand-written
  local feature search. The non-learned ancestor; our refiner-with-RoMa-weights ablation plays this role.
- RoMa-Ω (2609.09507, §5.1): VGGT-Ω's depth warp used as matches without refinement equals the 3DFM's own pose; the
  refiner is where new information enters (as our ablations show).
- DROID-SLAM (2108.10869), MegaSaM, ViPE (2508.10934), DROID-SLAM in the Wild (2603.19076), F² SLAM (2610.05207):
  induced flow + learned update + dense BA, on video, trained from scratch.
- PixSfM (2108.08291), Detector-Free SfM (2306.15669), Dense-SfM (2501.14277), MV-RoMa (2603.27542), XRefine
  (2601.12530): match / track refinement before BA, from classical starts.
- Render-and-compare object pose (DeepIM, CosyPose, MegaPose): the object-level analogue.

**Other ways to refine 3DFM output.**
- GeoPilot (2612.22227): feeds the current geometry back into a frozen π³ / VGGT via 3D RoPE; gains < 1 AUC@3, so no
  baseline needed. Uses the DA3-style HiRoom / ETH3D / DTU / ScanNet++ protocol of LoopVGGT, same as ours.
- PosePlaner (2610.34845): flow-matching pose refiner on plane correspondences, two-view, 128 GPU-days of training.
- DeepBA (2611.18256, TUM, Cremers): GNN that amortises BA from 2D matches from a cold start; weak at tight
  thresholds (ETH3D RRA@3 33.8). Cite as learned BA; TUM-local, may come up in discussion.
- AdaVGGT (2612.03732), Test3R, TTT3R: test-time adaptation of the network.
- Solv3R (2611.02857), DéjàView: looped 3DFMs (our initialisations).

**Dense geometry after SfM (relevant for our F1 limit).** GGPT's point transformer, Refin3R (2611.23051, 2D + 3D
branch, A6000 0.9 s for 16 views), Scaffold3D (2611.41905, NeurIPS 2026), DeCo (2612.24222, training-free depth basis
correction). They all take an SfM scaffold (GGPT's RoMa v2 pipeline) and densify it; GMR's free BA points are such a
scaffold. If we claim recon, these are the comparison; their metric is point AUC@1/5/10 cm on ScanNet++ / ETH3D / T&T
with 4-16 views, not TSDF F1.

**Benchmark / analysis.** Meza et al., Benchmarking Efficient & Effective Camera Pose Estimation Strategies for NVS
(2603.20428, CTU): FF + triangulation + BA is a good efficiency / quality trade-off (Keystone builds on it).

## 4. Benchmarks and protocols the competitors use

| benchmark (GT) | EPO | Keystone | LoopMap | BLASt3R | GGPT / Refin3R | DeepBA | ours |
|---|---|---|---|---|---|---|---|
| ETH3D (laser) | AUC@1/3/30 | AUC@1/3/5, distorted + undistorted, abs. recall | yes | mAA@30 | AUC@1/5/10 cm points, 4-16 views | RRA/RTA@3-10 | DA3 bench subset, AUC@3/30 |
| DTU (robot arm) | AUC@1/3 | – | yes | – | – | yes | DTU-64 |
| ScanNet++ (COLMAP GT) | AUC@3/5 | – | yes | – | points | – | DA3 bench subset |
| Tanks & Temples | AUC@3/5 | – | – | mAA@30 | points | – | – |
| Mip-NeRF 360 | AUC@3/5 + NVS | – | NVS | – | – | yes | – |
| IMC2021 | – | yes | – | – | – | yes | – |
| 7-Scenes | AUC@3/5 (COLMAP GT) | – | yes | – | – | – | KinectFusion GT (+ pseudo-GT check) |
| HiRoom | – | – | – | – | – | – | yes (GeoPilot too) |
| sequences / large (ETH3D-SLAM, Zip-NeRF, LaMAR, Aachen) | yes | yes | yes | yes | – | – | – |

**Common ground: ETH3D and DTU at AUC@1.** EPO, Keystone and DeepBA all report it, GGPT too; our DA3-benchmark AUC@3 is
saturated there (99-100) and doesn't separate methods. Minimum for any GMR paper: our 81 scenes (with AUC@1 next to
AUC@3) plus the EPO / Keystone ETH3D + DTU protocol, all methods on one GPU with end-to-end time.

## 5. What to do with this (suggested order)

1. EPO on our 81 scenes (DéjàView, DA3-SMALL starts) and GMR on EPO's ETH3D / DTU protocol: the decision experiment.
2. LoopMap alone and LoopMap + GMR (weights public).
3. COLMAP or GLOMAP on LoMa matches; Keystone (code or a documented re-implementation).
4. Check our RoMa v2 + BA against GGPT's recipe; VGGT + BA from Antonin's track BA.
5. Optional: BLASt3R if released; dense-geometry comparison (Refin3R / GGPT) only if the paper claims recon.
6. Update the prior-work table in `knowledge/ideas/guided-match-refinement.md` with this list.
