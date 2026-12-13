# Init error recovery and failure detection of the photometric TTO

Status: **partly** (2026-11-23: recovery curve on all 22 dev scenes and the camera / depth split of F1 on all 18 F1 scenes) · Area: TTO, matched compute · Owner: Antonin · Updated 2026-11-23

**Answer:** the photometric TTO (defaults, T = 25) corrects rotation errors of a few degrees and no more, whatever the model. Perturbing every camera of the start by 5° loses
about two thirds of the AUC@3, 10° leaves AUC@3 at ~2 and AUC@30 at ~60 for all models, 20° AUC@30 ~15. So a stronger model helps through its smaller start error, not through
a wider basin, which answers the "which errors can optimisation correct" half of milestone 4. The TTO's own signals (final loss, loss drop, outliers, LM stop) do not flag its
failures; DA3's depth confidence of the start does. After the TTO, GT cameras add at most 3.4 F1 points to the TTO depth, so the remaining F1 gap sits in depth.

## Evidence

| date | setting | change | result | source |
|---|---|---|---|---|
| 2026-11-23 | all 22 dev scenes, 2 seeds per angle, photometric TTO T = 25 (DA3-S / B / L-1.1 and DéjàView on tum2 (5090), π³ on tum1) | random rotation of exactly 0 / 2 / 5 / 10 / 20 / 40° about every camera's centre, then TTO | AUC@3 after TTO at 0° / 2° / 5° / 10° (start without TTO): DA3-S 46.1 / 40.2 / 14.4 / 2.3 (14.4), DA3-B 64.8 / 55.2 / 17.9 / 1.8 (26.3), DA3-L 76.1 / 64.7 / 19.6 / 2.2 (51.6), DéjàView 76.0 / 69.8 / 21.2 / 2.2 (60.6), π³ 74.7 / 65.2 / 22.5 / 1.9 (45.8). AUC@30 at 0° / 2° / 5° / 10° / 20° / 40°: 87-97 / 86-96 / 79-87 / 58-65 / 14-16 / ~1, all models alike. Even 2° costs the good models 6-12 points of AUC@3 and 5° two thirds of it. On 13 scenes (HiRoom, DTU-64, ETH3D; VGGT and Solv3R C = 8 only exist there, tum1 ran out of GPU memory on the 100-frame scenes) VGGT and Solv3R behave the same: 65.7 / 62.6 / 23.0 / 3.7 and 72.0 / 68.4 / 28.2 / 3.3 | `results/solv3r/study/init_*.jsonl`, `scripts/tto_init_error.py`, `scripts/slurm_tto_init_split.sh`, `results/figures/tto_init_error.png` |
| 2026-11-23 | camera vs depth share of the recon F1 gap, 18 scenes (HiRoom 10, 7-Scenes 2, ScanNet++ 3, ETH3D 3), recon_unposed, tum2 5090, TTO = photometric T = 25 | arms: feed-forward start; TTO; TTO depth + GT extrinsics and focal; feed-forward depth + GT extrinsics and focal | F1 (start / TTO / TTO depth + GT cameras / start depth + GT cameras): DA3-S 27.5 / 51.8 / 54.3 / 40.7, DA3-B 39.7 / 66.7 / 65.6 / 48.5, DA3-L 63.4 / 77.9 / 79.7 / 67.9, DéjàView 64.8 / 75.1 / 78.5 / 73.4. After the TTO the cameras are no longer the bottleneck: swapping in GT cameras changes F1 by -1.1 to +3.4, so the remaining gap to a good reconstruction is depth (and the evaluation), while before the TTO GT cameras give +4.5 to +13 on the feed-forward depth and the TTO gives +10 to +24. 7-Scenes (2 scenes) goes down with the TTO for DA3-L (67.2 → 59.5) and DéjàView (65.3 → 57.3) while GT cameras on the start depth do not help there either (62.7 / 64.1) | `results/tto_split/<model>/<arm>/<dataset>_recon_unposed.json`, `scripts/tto_f1_split.py`, `scripts/slurm_f1_start.sh` |
| 2026-11-23 | DA3-S / B / L-1.1 / G-1.1, 22 dev scenes (88 scene-model pairs), `pho_it50` runs | which per-scene signal predicts a bad result (AUC@30 < 80: 6 cases, AUC@3 < 20: 9) | TTO-side signals, ranked within each model: photometric loss after 0.71 AUROC (AUC@30) / 0.47 (AUC@3), loss ratio 0.45 / 0.27, outlier fraction 0.73 / 0.51, LM stop 0.49 / 0.50, Spearman with the error ~0 (-0.16 to +0.09). DA3 depth confidence of the start (mean over the scene, 66 pairs without GIANT, 5 and 8 bad): AUROC 0.93 / 0.90, Spearman +0.38 to +0.40. Reference, not available at test time: AUC of the start 0.97 / 0.95. Few failing scenes, indicative only | `results/pba` per-scene JSONs on tum2 (`pho_it50`), analysis in the session scratchpad |

## Caveats

- The perturbation is isotropic and independent per camera, harder than a real error (which is correlated across views); the thresholds are an upper bound on what a real start can lose.
- The earlier basin tests (SMALL, 5° / 15°) are in [optimizer-adam-lm-hybrid](optimizer-adam-lm-hybrid.md); they agree on the 5° level.

Related: [matched-compute](matched-compute.md), [gross-failures-and-reference-view](gross-failures-and-reference-view.md), [da3-failure-modes](da3-failure-modes.md), [solv3r](solv3r.md)
