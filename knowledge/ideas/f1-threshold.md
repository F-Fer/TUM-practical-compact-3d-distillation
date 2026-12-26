# Does the recon F1 plateau of the GMR versions come from the threshold, and what limits F1 after GMR?
Status: **answered: mostly no, the plateau is depth** · Area: evaluation, GMR, depth · Updated 2026-12-21

**Answer (Solv3R C = 16, 68 recon scenes, seed 0, `results/gmr/f1_sweep.md`):** partly. At the benchmark threshold
(indoor 5 cm, ETH3D 25 cm) fast / base / precise all have F1 74.6-74.9. At 0.4x (2 cm / 10 cm) they separate, but only
slightly (49.4 / 50.3 / 50.4; 0.2x: 25.4 / 26.4 / 26.6). The **gain of GMR over its start grows at tighter
thresholds**: Solv3R alone → base +5.5 F1 at 1x (69.4 → 74.9), +12.7 at 0.4x (37.6 → 50.3), +10.3 at 0.2x
(16.1 → 26.4). Photometric TTO and RoMa v2 + BA stay 6-7 behind base at 0.4x (43.7, 43.2). Above 1x everything
saturates (2x 85-86.5, 4x 93-94), so loose thresholds hide the differences. **The plateau comes from depth, not from the
cameras.** After GMR base, GT cameras add +0.4 F1 (74.9 → 75.3; 0.4x +2.7), GT depth on our cameras adds +7.1
(→ 82.0; 0.4x +18.6), and both give 93.6. Before GMR, GT cameras added +4.4 and GT depth +10.9. Without 7-Scenes
(HiRoom / ScanNet++ / ETH3D) the split is clearer: base 82.5, +GT cameras 83.2, +GT depth 92.7, ceiling 94.2; at 0.4x
59.0 / 62.4 / 84.3 / 89.5. So GMR's cameras are as good as GT for TSDF F1 on these three sets, which is why precise's
better cameras (AUC@1 58 → 60) don't raise F1. Better depth maps are the lever. Precision and recall are balanced on
average (base P 76.4 / R 74.3), but ScanNet++ is recall-limited (84 / 73), and its ceiling is coverage: GT cameras +
GT depth reach only 86.5 (R 81.4), because 100 frames don't see the whole GT mesh.

## Evidence
| date | setting (model, set, seeds, baseline) | change | result | source (report §, run names) |
|---|---|---|---|---|
| 12-20 | smoke test: 1 scene per set (HiRoom 828738/08, chess, ScanNet++ 09c1414f1b, courtyard), 4 variants | `scripts/f1_sweep.py`: records eval3d's two NN distance arrays (runtime patch of `nn_correspondance`), GT depth swapped in before TSDF (`fuse_depth_to_tsdf`, `lpba_depth_oracle.gt_depth`) | the sweep's F1 at the default threshold equals the evaluator's for all 16 (scene, variant) pairs; GT cameras + GT depth 99.9 / 97.1 / 81.7 / 100.0; ETH3D oracle fusion ≤ 78 s and 14 GB RAM per scene | job 6703, `jobs/gmr/f1sweep_smoke_6703.log` |
| 12-21 | Solv3R C = 16, 68 recon scenes (HiRoom, 7-Scenes, ScanNet++, ETH3D), seed 0; start, photometric TTO, GMR turbo / fast / base / precise; DéjàView GMR base and RoMa v2 + BA turbo from DéjàView as references | threshold sweep 0.2x-4x the benchmark threshold and 1-20 cm absolute, P / R apart (`variant=ours`) | F1 at 0.2x / 0.4x / 1x / 2x / 4x: start 16.1 / 37.6 / 69.4 / 85.0 / 93.2; photometric 21.1 / 43.7 / 71.9 / 85.5 / 93.5; turbo 24.3 / 47.1 / 73.0 / 85.9 / 93.6; fast 25.4 / 49.4 / 74.9 / 86.4 / 93.4; base 26.4 / 50.3 / 74.9 / 86.5 / 93.6; precise 26.6 / 50.4 / 74.6 / 86.0 / 93.2; DéjàView base 26.5 / 50.6 / 74.7; RoMa + BA 20.8 / 43.2 / 69.5. The bench F1 of every run reproduced (69.4 ... 74.6) | job 6705, `solv3r_C16{,_pba}`, `solv3r_C16/gmrv_all/r_*`, `dvlt/gmrv_all/s_dg8`, `dvlt/roma/turbo_q8k` (`metric_results/f1sweep_ours_*.json`) |
| 12-21 | same, start and GMR base | oracles: GT cameras + our depth (`gtcam`, = recon_posed), our cameras + GT depth on the same pixels (`gtdepth`), both (`gtall`) | 4-set F1 at 1x (0.4x): start 69.4 (37.6), +GT cam 73.8 (48.0), +GT depth 80.3 (52.2); base 74.9 (50.3), +GT cam 75.3 (53.0), +GT depth 82.0 (68.9); both 93.6 (88.4). Per set at 1x, base / +GT cam / +GT depth / both: HiRoom 85.2 / 86.1 / 97.4 / 99.9, 7-Scenes 52.2 / 51.8 / 49.7 / 91.8, ScanNet++ 77.8 / 77.9 / 86.3 / 86.5, ETH3D 84.4 / 85.5 / 94.4 / 96.1. GMR's depth is also better than the start's under GT cameras (75.3 vs 73.8; ETH3D 85.5 vs 79.1) | jobs 6706, 6707 (`f1sweep_{gtcam,gtdepth,gtall}_*.json`, clouds `exports/fuse_<variant>/pcd.ply`) |

## Notes
- **7-Scenes:** F1 there measures agreement with the KinectFusion poses and mesh. With our cameras, GT depth doesn't
  help (base 49.7, start 59.2) and every variant stays at 22-28 at 0.4x; only GT cameras + GT depth reach 85-92. GMR
  lowers 7-Scenes F1 (54.5 → 52.2), like its 7-Scenes AUC@3 (pseudo-GT, see `evaluation.md`). Report the mean without
  7-Scenes (HiRoom / ScanNet++ / ETH3D; not the "3 sets" of `evaluation.md`, which drop ETH3D) next to the 4-set mean.
- **ScanNet++** is downsampled to 2 cm, so absolute thresholds below 2 cm say little there. Its GT-depth oracles use the
  rendered mesh depth (`render_depth`), and its ceiling is recall/coverage (86.5).
- `gtdepth` keeps our cameras' Sim(3) alignment and intrinsics and uses GT depth only where our masked depth is > 0. It
  is therefore the camera error seen through a perfect depth, not a full reconstruction oracle.
- The 11-23 depth ceilings on DA3-SMALL B′ ([shared-depth-field](shared-depth-field.md)) went the other way (cameras the
  limit). After GMR, cameras are no longer the limit.
- One seed. The F1 seed noise of the 4-set mean is ±0.5-1 (`evaluation.md`), so fast / base / precise are equal at 1x.
  The 0.4x order fast < base ≈ precise is ~1 point, also within noise.

## Open / don't repeat
- Which non-oracle depth closes part of the +7 (+10 on 3 sets): a dense depth refinement on GMR's fixed cameras (plane
  sweep / MVS now has good cameras; it only helped with GT cameras before, [shared-depth-field](shared-depth-field.md)),
  depth from GMR's dense matches (triangulated warp), or a larger model's depth with GMR's cameras.
- For the paper: report F1 at 1x and 0.4x (or a curve) with P / R, and the oracle split as the "why F1 plateaus" figure.
- Don't rerun the oracles for the other versions: the cameras of fast / precise give the same F1 as base's at 1x.

Related: [gmr-solv3r](gmr-solv3r.md), [guided-match-refinement](guided-match-refinement.md),
[depth-bottleneck](depth-bottleneck.md), [shared-depth-field](shared-depth-field.md)
