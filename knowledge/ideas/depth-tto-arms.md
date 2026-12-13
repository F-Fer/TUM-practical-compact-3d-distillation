# Depth-only TTO arms on DA3 and Solv3R

Status: **tested; Chamfer gains from more cells and from sparse-anchored per-frame scale, F1 flat or slightly lower** (2026-11-24) · Area: TTO, depth · Owner: Antonin · Updated 2026-11-24

**Answer:** after the photometric TTO the cameras are no longer the F1 bottleneck ([init-error-recovery](init-error-recovery.md): GT cameras add at most 3.4 F1), so depth was the next target. Of the depth arms tried, only a finer log-depth grid optimised with the poses helps, and it helps DTU-49 Chamfer (-8 to -18 %), not F1. Pixel filters are neutral or negative, and per-pixel depth refinement with frozen cameras clearly hurts. The benchmark's TSDF fusion uses every depth pixel (zeros are skipped) and ignores the confidence, which is why filters could matter and don't.

## Evidence

All on the 22 dev scenes' F1 sets (HiRoom 10, 7-Scenes 2, ScanNet++ 3, ETH3D 3 = 18 scenes) and DTU-49 Chamfer (4 scenes), the photometric TTO T = 25 as base, RTX 5090, single seed, arms chosen and judged on the same dev scenes (no held-out check yet). F1 / Chamfer (mm) as base → arm:

| model | base | conf filter 5 % | consistency filter (0.01, 2 views) | per-pixel refinement (prior 1, TV 1) | polish, 16 cells, cameras frozen | 12 cells + poses | 16 cells + poses |
|---|---|---|---|---|---|---|---|
| DA3-S | 46.7 / 3.43 | 47.4 / 3.42 | 46.5 / 3.51 | 43.7 / 2.88 | 43.6 / 3.39 | 45.7 / 3.00 | 47.5 / 2.88 |
| DA3-B | 63.0 / 2.32 | 63.5 / 2.32 | 62.7 / 2.37 | 57.6 / 2.45 | 57.8 / 2.32 | 63.8 / 2.15 | 61.4 / 1.90 |
| DA3-L-1.1 | 70.6 / 1.84 | 71.2 / 1.84 | 70.3 / 1.84 | 64.5 / 2.32 | 69.9 / 1.78 | 70.1 / 1.72 | 70.0 / 1.69 |
| Solv3R C = 8 | 64.0 / 1.98 | 63.9 / 1.98 | 63.5 / 2.02 | 58.3 / 2.30 | 59.4 / 1.92 | 64.0 / 2.05 | 63.4 / 1.86 |
| Solv3R C = 16 | 68.5 / 1.95 | 68.3 / 1.95 | 68.1 / 1.97 | 62.8 / 2.26 | 68.4 / 1.80 | 68.5 / 1.81 | 68.9 / 1.79 |

Other arms of the same job (all in `results/depth_arms/summary.json`): confidence filter 20 % -2 to -7 F1; consistency filters 0.01 with 3 / 4 views and 0.03 with 2 views neutral to -1.5; per-pixel refinement with the default prior -9 to -13 F1, with prior 5 or fewer visits -8 to -4; refinement + consistency filter no better. 24 cells (with poses) and 32 cells (polish) ran out of memory on 7-Scenes / ScanNet++ / DTU even on the 32 GB GPU (the dense LM allocates 11-14 GB), so they have no complete result.

## Sparse-anchored correction (SwiftNDC-style, 2026-11-24)

RoMa fast tracks (cached), triangulated with the frozen TTO cameras (>= 3 views, median reprojection error < 2 px), then a smooth per-frame correction of the TTO depth fitted to the triangulated depths (`scripts/sparse_depth_fit.py`, job `slurm_sparse_depth.sh`). 18 F1 scenes + 4 DTU-49 scenes, base = the T = 25 photometric TTO rerun in this job (F1 differs from the table above by up to 0.5 because the base was regenerated). F1 / Chamfer mm, base → arm; DA3-S, DA3-B, DA3-L, Solv3R C = 8 and C = 16 (last column):

| arm | DA3-S | DA3-B | DA3-L | Solv3R C=8 | Solv3R C=16 |
|---|---|---|---|---|---|
| base | 46.2 / 3.14 | 62.4 / 2.25 | 70.6 / 1.88 | 64.2 / 1.96 | 68.3 / 1.89 |
| one scale per frame | 45.3 / 2.75 | 61.0 / 1.79 | 69.1 / 1.56 | 62.2 / 1.56 | 67.9 / 1.45 |
| 2 x 2 grid | 46.3 / 2.90 | 60.0 / 1.90 | 68.1 / 1.62 | 60.8 / 1.62 | 67.2 / 1.49 |
| 4 x 4 grid | 46.1 / 2.92 | 60.7 / 1.87 | 67.9 / 1.58 | 61.6 / 1.55 | 67.3 / 1.46 |
| 8 x 8 grid | 45.5 / 3.16 | 60.9 / 1.96 | 68.3 / 1.61 | 62.3 / 1.60 | 68.0 / 1.47 |
| 4 x 4, ridge 100 | 45.5 / 2.88 | 61.1 / 1.86 | 68.9 / 1.57 | 62.3 / 1.55 | 67.9 / 1.46 |

Chamfer improves 12-21 % on all four models with the simplest correction (a scale per frame), F1 loses 0.9-2.0 (SMALL 2 x 2 grid: +0.1). Grids add nothing over the per-frame scale. So what the anchors fix is the per-frame depth scale against the (TTO) cameras, as the failure analysis suggested (depth-pose scale mismatch, +22 F1 DTU oracle), not the smooth shape; it trades a little F1 for Chamfer. Not yet combined with the 16-cell joint arm.

## Reading

- The refinement hurts because photometric evidence at the pixel level pulls depth away from DA3's accurate smooth surface (accuracy gets worse first); more prior or smoothing shrinks the loss but never turns it positive. Consistent with [depth-parametrisation](depth-parametrisation.md) (free depth loses) and with the failure analysis (the smooth error is what matters, outliers only 1-3 points).
- Chamfer gains with 12-16 cells are consistent over five models (SMALL 3.43 → 2.88, BASE 2.32 → 1.90, LARGE 1.84 → 1.69, C = 8 1.98 → 1.86, C = 16 1.95 → 1.79), F1 moves by -1.6 to +0.8. It costs more memory and time (dense LM).

## Literature (searched 2026-11-24, abstracts and search summaries only, nothing read in full)

| paper | what it does to depth | signal | relevance |
|---|---|---|---|
| [SwiftNDC](https://arxiv.org/html/2602.22565) (2602.22565) | scene-specific neural depth-correction field on feed-forward (VGGT) depth, per pixel | sparse SfM points, not photometric | the closest match: a smooth correction anchored to sparse triangulated points; our photometric pixel-level refinement is the opposite design and lost |
| [Free Geometry](https://arxiv.org/abs/2604.14048) (2604.14048) | LoRA test-time adaptation of DA3 and VGGT | self-supervision without 3D ground truth | reports +3.7 % pose and +2.9 % point-map accuracy on DA3 / VGGT, under 2 min per dataset; a weights arm like TCO / Self-Geometry in [latent-tto-literature](latent-tto-literature.md) |
| [CAPA](https://arxiv.org/abs/2602.14751) (2602.14751) | depth completion as test-time adaptation of a frozen model | sparse depth available at test time | sparse anchors again |
| [Selfi](https://arxiv.org/abs/2512.08930) (2512.08930) | lightweight adapter trained with a reprojection consistency loss, VGGT's own output as pseudo ground truth | reprojection | trained once, not per scene |
| [MVS-TTA](https://arxiv.org/html/2511.18120v1) (2511.18120) | test-time adaptation of multi-view stereo | cross-view photometric consistency | photometric, with network weights, not per-pixel depth |

**Reading:** the depth refinements that work in the literature are anchored to sparse geometric points (SfM / tracks / given depth) or adapt weights; none optimises per-pixel depth against photometric error, which is what our refinement did and why it lost. We have the sparse anchors: the track BA (RoMa tracks + pycolmap, [track-ba](track-ba.md)). Untested here: a smooth per-frame correction fitted to the triangulated track points (SwiftNDC-style), and a LoRA on the depth head with the TTO output as pseudo ground truth (Free Geometry-like).

## Open

- Confirm the 16-cell Chamfer gain on held-out scenes and with a second seed; the full DTU-49 set (22 scenes) instead of the 4 dev scenes.
- 24+ cells need a block-wise depth solve (not the dense LM); a smooth correction shared across frames (not tried).
- Network-space depth (depth-head fine-tuning) stays at its earlier result: better on LARGE, 8x slower.

Related: [depth-parametrisation](depth-parametrisation.md), [depth-prior](depth-prior.md), [da3-failure-modes](da3-failure-modes.md), [init-error-recovery](init-error-recovery.md)

## Combination: 16 cells with the poses + sparse per-frame scale (2026-11-25)

Setting: tum2, all 18 F1 scenes and DTU-49 (4 scenes), single run, base = the TTO of the same job family (`slurm_depth_combo.sh`, `results/depth_arms/<model>/g16_sparse_frame`). Change of F1 (points, mean over the 18 scenes) / Chamfer (%):

| Model | 16 cells | sparse scale | both |
|---|---|---|---|
| DA3-S | +1.9 / −8 | −0.7 / −12 | +0.6 / −27 |
| DA3-B | 0.0 / −15 | −0.7 / −20 | +0.1 / −28 |
| DA3-L | −0.3 / −10 | −1.7 / −17 | −2.0 / −23 |
| Solv3R C=8 | −0.2 / −5 | −1.9 / −20 | −2.4 / −19 |
| Solv3R C=16 | +0.6 / −5 | −0.1 / −23 | −1.4 / −23 |

Answer: the combination helps small DA3 models (Chamfer −27/−28 % at flat F1); for DA3-L and Solv3R it is no better than the sparse scale alone and costs 1.4–2.4 F1. Caveat: 4 DTU scenes, one run, no held-out check.
