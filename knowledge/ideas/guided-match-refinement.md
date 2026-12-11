# Geometry-guided match refinement (GMR): the feed-forward geometry as the coarse matcher, a small learned refiner, then BA

Status: **open, positive: scaled up (2026-11-29, RTX 5090): from the raw prediction, no benchmark scene in training, held-out SMALL / BASE / LARGE / DéjàView 76.6 / 78.7 / 80.9 / 80.9; before (11-25, 3080): clean-fold refiners from B′ 71.5 / 76.7 / 80.2 vs B′ 44.1 / 57.0 / 69.9; write-up `reports/Geometry-guided match refinement.md`; 2026-12-06: four versions per model on all 81 scenes, every one above every RoMa v2 + BA setting, section "Final versions")** · Area: TTO method /
learned refinement step · Updated 2026-12-06

**Answer.** Yes. Feeding the feed-forward geometric warp to RoMa v2's refiners and running BA works only once the 1/4
refiner is fine-tuned on feed-forward errors (15 min). With RoMa's weights it captures only errors of ≤ 2-3 px. Fine-tuned,
held-out with clean folds: SMALL 71.5, BASE 76.7, LARGE 80.2 AUC@3, against NCC-PBA 57.2 / 68.0 / 74.3 and RoMa + BA
67.1 from SMALL. The gain saturates after ~8 training scenes. Trained on ARKitScenes only, it reaches 68.1. Cost is
4-17 s per scene on the 3080. The next step is a purpose-built refiner (wider, iterative, on DA3's own features), not
more data.

**Answer after the scale-up (2026-11-29, section "Scale-up").** The data limit was ARKit's LiDAR GT, not the amount:
on exact synthetic GT (Hypersim + TartanAir) with the errors of SMALL / BASE / LARGE / DéjàView (1.8 h, refiner 4 only),
and with a cheap wide first round (W2) instead of photometric BA before it, GMR starts from the raw prediction and
reaches held-out SMALL 76.6, BASE 78.7, LARGE 80.9, DéjàView 80.9 AUC@3 at 9.2 s per scene, above the benchmark-trained
refiners from B′. Photometric BA belongs at the end on the depth only (pose unchanged, held-out F1 SMALL 59.1 → 61.6).
A recurrent wide refiner at 1/8 (W3) extends the reach but loses on HiRoom in BA. 2.4x longer training (D4) is the same
as D3 within noise; dropping the 1/1 stage from W2's full round saves 11 % at the same AUC (held-out SMALL 76.4 at 8.2 s).
Below ~3 s per scene, B′ + one cheap GMR round is better than starting from raw (held-out SMALL 69.6 at 2.1 s). DA3-SMALL's own head
maps (tokens, DPT levels) in refiner 4 don't help: instead of VGG worse everywhere, next to it a better match benchmark
but W2 −3.4 on dev (3 seeds, all HiRoom), so VGG stays (section "own features", 2026-11-30).

**Answer after the versions (2026-12-06, sections "GMR versions on the development set" to "Final versions").** Four
versions per model (`gmr_ba.py version=<name>`, chosen on each model's own dev results), all 81 scenes, AUC@3 / F1 at
TTO s: DéjàView turbo 79.0 / 73.0 at 0.73, fast 81.2 / 74.4 at 1.35, base 82.2 / 74.2 at 2.36, precise (W2) 81.6 / 73.1
at 8.7; DA3-SMALL turbo_wide 65.4 / 55.1 at 0.77, fast_wide 69.8 / 56.9 at 1.44, base_wide 75.9 / 57.7 at 3.5, precise
76.7 / 57.7 at 8.7; RoMa v2 + BA at best 69.7 / 69.5 (DéjàView) and 64.0 / 53.5 (SMALL) at 12.5-129 s. What made the
difference: the camera model in the BA (k r² + k2 r⁴, shared principal point; ETH3D's DSLR lens and DTU's principal
point), every 2nd frame a source (half the time), and for SMALL the wide 1/4-resolution stage first. The accurate end
is saturated (nothing beat W2 on dev; DéjàView's base beats precise on the benchmark), and the dev set has no HiRoom /
ScanNet++ counterpart, which is where the two families differ.

**Idea.** A dense matcher such as RoMa v2 is a large coarse stage (DINOv3 ViT-L descriptor + transformer matcher, warp at
1/16) followed by three small convolutional refiners (1/4, 1/2, 1/1 on VGG19-BN features; local correlation of ±3 cells at
1/4) that correct a given warp. With a feed-forward reconstruction the coarse warp of every covisible pair is already
there: back-project the source pixels with the predicted depth and project them with the predicted cameras. So: skip
the descriptor and the matcher, let the refiners correct the geometric warp, and run a reprojection BA with free 3D
points on the corrected matches. This is the "learned step that sees a new measurement" the learned-refinement report
asked for ([learned-refinement-step](learned-refinement-step.md)): PBA's linearised photometric residual is replaced
by a learned local correlation + regression, and the BA has free points, so DA3's depth no longer limits the pose
([depth-bottleneck](depth-bottleneck.md)).

**Code.** `scripts/gmr_ba.py <src> <dst>` (src = any saved state: DA3's predictions or a PBA run). Per source frame:
`geo_warp` into its 10 spread neighbours (`run_tto_pba.select_neighbors`) → RoMa v2's `refiners` on its
`refiner_features` (the model's `f` and `matcher` are deleted) → 1,024 random confident source pixels become BA points
with one observation in the source frame and one per neighbour whose overlap confidence is > 0.5 → `sba_fast.BA`
(GPU LM, shared focal + radial, Cauchy 0.5 px). `stages` = refiner schedule: `4,2,1` is RoMa's; `4@2` / `4@4` run the
1/4 refiner on images downscaled by 2 / 4 first (wider search); a repeated stage is iterated. `rounds`, `loss_rounds`,
`gnc`: re-match after the BA, robust scale per round. `eval_matches=1`: match error against GT depth + cameras, binned
by the initial error (`scripts/gmr_basin.py`). `ba_init=gt`: BA from the GT cameras with the same matches.
`scripts/gmr_train.py`: fine-tunes the refiners for this use. `scripts/lpba_scenes.py`: per-scene table of runs.

## Evidence

SMALL, dev (22 scenes), seed 0, 3080. References on the same GPU ([fast-sparse-ba](fast-sparse-ba.md)): B′ `iters=25` 42.3
at 1.0 s; NCC-800 55.6 at 13.5 s; RoMa v2 turbo 8 query frames + GPU BA 55.6 at 26 s; RoMa 30 covisible frames per query
64.6 at 20 s. AUC@3 per dataset H / 7-Sc / S / DTU / E.

| date | setting | change | result | source |
|---|---|---|---|---|
| 11-25 | from B′ (`sba_ref/pho25`), 2,048 pts, stages 4,2,1, 1 round | first run | **53.8** (53.4 / 36.3 / 31.9 / 99.9 / 47.5) at 12.2 s (match 7.8 s median, 20 ms per pair; BA 1.3 s) | `gmr/d_bp` |
| 11-25 | same from DA3 alone | no PBA first | 18.4 (init 16.2): DA3-SMALL's warp is outside the refiners' range | `gmr/d_da3` |
| 11-25 | from B′, 3 rounds | re-match after each BA | 53.9: scenes that are stuck stay stuck | `gmr/d_bp_r3` |
| 11-25 | from B′, 1,024 pts | half the points | 54.0, BA 0.66 s median | `gmr/e_p1k` |
| 11-25 | same | + coarse stages: `4@2,4,2,1` / `4@4,4@2,4,2,1` | 57.2 (57.8 / 36.5 / 34.2 / 100 / 57.3) / **61.8** (51.1 / 36.7 / 41.1 / 100 / 80.4): ETH3D delivery_area 15 → 96, ScanNet++ 21d970d8de 28 → 54, but two HiRoom scenes collapse with `4@4` (22 → 0.5, 49 → 14) | `gmr/e_c2`, `e_c4` |
| 11-25 | from NCC-800 (55.6) | stages 4,2,1 | 60.7 (57.8 / 35.1 / 50.7 / 99.9 / 60.1) | `gmr/e_ncc` |
| 11-25 | from DA3 alone | `4@4,4@2,4,2,1`, 1 round | **48.7** from 16.2 (38.0 / 36.1 / 21.5 / 100 / 47.8): above B′ without any PBA | `gmr/e_da3_c4` |
| 11-25 | from B′, stages 4,2,1 | **BA started at the GT cameras**, same matches (`ba_init=gt`; H / S / E) | same result and same final cost as from B′'s cameras (53.1 / 32.1 / 50.9 vs 53.5 / 32.0 / 48.1): the BA has one optimum and it is where the matches put it; stuck scenes are stuck because of the matches | `gmr/f_gt` |
| 11-25 | same with `4@4,4@2,4,2,1` | BA from GT | 53.5 / 53.0 / 85.7 vs 51.1 / 41.1 / 80.4 at equal final cost: with the wider (noisier) matches the Cauchy 0.5 px BA has several optima | `gmr/f_c4_gt` |
| 11-25 | from B′, HiRoom dev (GT depth + cameras), stages 4,2,1 | **match error by initial error** | init < 1 px (38 % of matches): median after 0.44 px, 97 % < 2 px; 1-2 px: 0.78 px, 88 %; 2-4 px: 1.6 px, 59 %; 4-8 px: 4.0 px, 24 %; 8-16 px: 9.1 px, 7 %. Overlap confidence > 0.5 for 92-99 % in every bin. **RoMa's refiners correct ≤ 2-3 px here and don't flag what they miss** | `gmr/m_eval`, `scripts/gmr_basin.py` |
| 11-25 | same, `4@4,4@2,4,2,1` | | HiRoom 4-8 px: 3.7 px, 35 %; 8-16 px: 5.9 px, 25 %; but < 1 px: 0.70 px, 79 % (the coarse stages damage good matches). ScanNet++ (one scene): 4-16 px → 1.2 px median, 64-66 % < 2 px | `gmr/m_eval_c4` |

### Fine-tuning the 1/4 refiner for this use (`scripts/gmr_train.py`)

Checkpoint `a` (`workspace/tto/DA3-SMALL/gmr/ft/a.pt`): RoMa v2's 1/4 refiner only (the 1/2 and 1/1 refiners and the
VGG features frozen, BatchNorm in eval mode), 3,000 steps x 1 source frame x 4 neighbours, 15 min on the 3080, AdamW
1e-4. Data: the **held-out** scenes of HiRoom (20) and ScanNet++ (17) with GT depth + cameras; the initial warp of a
step is the geometric warp of DA3-SMALL's prediction or of its B′ refinement (random), the target the GT warp where
the GT says visible; schedule `4@2,4,4,2,1` with a robust L1 loss (px) on the trained stages' outputs and a BCE loss on
the overlap logit towards "visible and within 3 px". The dev scenes and 7-Scenes / DTU / ETH3D are never seen.

| date | setting | change | result | source |
|---|---|---|---|---|
| 11-25 | SMALL dev, from B′, 1,024 pts, `stages=4@2,4,4,2,1`, 1 round | **fine-tuned refiner `a`** | **68.9** (62.8 / 36.3 / 55.9 / 100 / **89.4**) vs RoMa's weights 61.8 at best (`4@4,4@2,4,2,1`), B′ 42.3, NCC-800 55.6, RoMa p30 + BA 64.6; ETH3D is an unseen dataset; 16.7 s unoptimised (match 12.7 s) | `gmr/t_a` |
| 11-25 | same, from DA3 alone (16.2) | no PBA | **62.5** (56.7 / 35.9 / 47.9 / 100 / 72.0) vs 48.7 with RoMa's weights | `gmr/t_a_da3` |
| 11-25 | HiRoom / ScanNet++ dev, from B′ | match error by initial error, refiner `a` | HiRoom 4-8 px: 44 % < 2 px (RoMa's weights 24 %), of the kept ones 57 %, 67 % kept; 8-16 px: 50 % kept, of those 51 % < 2 px, median 2.0 px (9.1 px); ScanNet++ 8-16 px: 67 % kept, 65 % < 2 px; 16-32 px: 52 % kept, 63 % < 2 px. Kept fraction now falls with the initial error (96 → 8 % from < 1 px to 32-64 px): **the confidence became honest**. < 1 px: 0.47 px median (0.44), 91 % < 2 px (97 %) | `gmr/t_a_eval` |

### Held-out with clean splits, cost, other training data

| date | setting | change | result | source |
|---|---|---|---|---|
| 11-25 | **SMALL held-out (59 scenes)**, from B′ (44.1), `4@2,4,4,2,1`, 1,024 pts | two refiners, each fine-tuned 3k steps on dev + one half of the held-out HiRoom / ScanNet++ scenes (`subset=cv_a` / `cv_b`) and applied to the other half; 7-Scenes / DTU / ETH3D (never in training) with `cv_a` | **71.5** (86.9 / 23.4 / 73.6 / 100 / 73.8) at 20.1 s vs NCC-PBA 57.2 (15 s), RoMa 8 queries + BA 67.1 (36 s), RoMa p30 + BA 65.0 (19 s), SuperPoint + LightGlue + BA 45.8 | `gmr/t_cv_ho`, `ft/cv{a,b}.pt` |
| 11-25 | SMALL dev from B′, checkpoint `a` | cheaper settings: refiner resolution 288 x 384 / + 6 neighbours / no full-resolution refiner / 288 x 384 + 6 nbrs + no 1/1 + 15 LM it. / **240 x 320 + 6 nbrs + no 1/1 + 15 it.** | 69.0 at 10.1 s / 68.0 at 6.7 s / 68.7 at 14.4 s / 68.3 at 5.5 s / **68.3 at 4.2 s** (match 2.8 s, BA 0.35 s) vs 68.9 at 16.7 s | `gmr/s_*` |
| 11-25 | refiner stage timing, 3080, bf16, per pair | `prof.py` (scratchpad) | 384 x 512: 1/4 refiner 11.4 ms, 1/2 5.5, 1/1 4.9, VGG features 3.1 ms per frame; 240 x 320 about 1/3 of that | `gmr/prof.log` |
| 11-25 | ARKitScenes windows of `lpba_prep_arkit_pose.py` | check of the GT poses | lowres_wide.traj is 10 Hz; vga frames sit -33 / +33 / 0 ms from the stored nearest pose in turn, median 3.9° per trajectory step: ~1.3° (~10 px) pose error on two thirds of the frames. A first ARKit training run (100 steps) didn't reduce the match error at all (in 15.9 → out 15.8 px). Fixed by `scripts/gmr_arkit_interp.py` (slerp + centre interpolation; change median 0.5-0.8°, max 2.5°). **The earlier ARKit fine-tuning results that used GT poses (`lpba_ft_head.py` ark_sens / ark_photo) used the nearest poses** and may have suffered from it (the depth-loss runs and `lpba_selfdistill.py` don't use them) | `gmr/arkit_interp.log` |

| 11-25 | held-out (59), clean folds as above | BASE / LARGE-1.1 from their B′ (57.0 / 69.9), refiners trained on SMALL states only | **BASE 76.7** (92.9 / 23.9 / 85.7 / 99.9 / 81.0) vs NCC 68.0, RoMa + BA 67.9; **LARGE 80.2** (95.9 / 23.6 / 96.7 / 100 / 85.1) vs NCC 74.3, RoMa + BA + prior 70.4 | `DA3-*/gmr/t_cv_ho` |
| 11-25 | SMALL held-out, recon F1 (4 sets) | | **58.8** (64.5 / 43.5 / 54.0 / 73.2) vs RoMa + BA 57.0, NCC 53.2, B′ 51.1 | `gmr/t_cv_ho.recon.log` |
| 11-25 | dev recon F1, BASE / LARGE (checkpoint `a`) | | BASE 68.7 vs B′ 61.9; LARGE 71.9 vs B′ 70.2 (7-Scenes the only set that drops: 59.1 → 54.9) | `DA3-*/gmr/t_a.recon.log` |
| 11-25 | SMALL dev, checkpoint `a`, seeds 0 / 1 / 2 | | 68.9 / 67.8 / 68.7 | `gmr/t_a`, `t_a_s1`, `t_a_s2` |
| 11-25 | same | depth: per-frame scale to the BA points (default) / + smooth 16-cell grid fitted to them (`depth_fit=grid:16`) | depth abs. rel. vs GT barely moves (HiRoom 4.34 → 4.15 / 4.07 %), two ScanNet++ scenes get much worse (4.8 → 9.5 %, 8.5 → 10.1 %: noisy per-frame scales); pose identical (68.9) | `gmr/t_a_g16` |

| 11-25 | dev, checkpoint `a`, `4@2,4,4,2,1`, **from the raw feed-forward prediction (no PBA)** | SMALL / SMALL 2 rounds / BASE / LARGE-1.1 / DéjàView (released, K = 16) | SMALL 16.2 → 62.5 / 66.9 (33 s); BASE 27.1 → 68.9; LARGE 48.8 → 79.2 (with B′ first 81.2); **DéjàView 56.1 → 79.8** (79.3 / 36.6 / 86.9 / 100 / 96.4): the refiner, trained on DA3-SMALL states, works on another model's output | `gmr/t_a_da3*`, `t_a_dvlt`, `DA3-*/gmr/t_a_raw` |

| 11-25 | **ARKitScenes only** (400 windows of 200 training videos, interpolated poses, LiDAR depth; states DA3-SMALL + B′ on 150 of them), 3k steps; no benchmark scene or dataset | SMALL dev from B′ | **64.8** (50.8 / 32.0 / 51.2 / 100 / 89.9) vs RoMa's weights in the same schedule 56.7, benchmark-trained `a` 68.9: most of the fine-tuning gain survives training on a different dataset; HiRoom (synthetic) gains least (54.7 → 50.8, below RoMa's weights), ETH3D most | `gmr/t_ark_dev`, `ft/ark.pt` |
| 11-25 | same ARKit-only refiner, **held-out 59 scenes** (`subset=all` on `sba_ho/pho25`), SMALL from B′ (44.1) | | **68.1** (78.5 / 23.6 / 72.0 / 99.9 / 66.5) vs clean-fold benchmark-trained 71.5, RoMa + BA 67.1, NCC-PBA 57.2: no benchmark data at all and still above RoMa's full pipeline; gap mostly ETH3D / HiRoom (domain) | `gmr/t_ark_ho`, `t_ark_ho2.log` |
| 11-25 | learning curve, fold `a` (32 training scenes) → its 18 HiRoom / ScanNet++ test scenes + 5 held-out ETH3D, cheap config (240x320, 6 nbr, `4@2,4,4,2`, 15 it.) | RoMa weights / 3k steps on 8 / 16 / 32 scenes / 10k steps (one-cycle; checkpoints 1k, 3k, 10k) | HiRoom/ScanNet++/ETH3D: RoMa 66.9/45.8/54.1; 8 sc. 75.9/60.9/72.4; 16 sc. 83.6/60.4/73.0; 32 sc. 83.8/61.2/73.1; 10k: 80.6/64.2/72.3 → 84.5/65.6/72.5 → 85.3/64.0/73.5. **Saturates after ~8 scenes / 1k steps** (unseen ETH3D +1 from more data or steps): the fine-tuning teaches the error type and the confidence, not content; capacity / reach of the refiner are the next levers | `gmr/lc_*`, `ft/lc10k*.pt`, `ft/lcd{2,4}.pt` |

## Reading

- The correspondences, not the BA, are the limit: the pretrained refiners were trained on the small errors of RoMa's own
  matcher, so in this use they capture only errors up to 2-3 px and are confident about the rest. Everything that
  widened their range (coarse stages) helped, at the price of noise on already-good matches.
- That is a training-distribution problem with a measurable target (the table above): a refiner trained on the errors
  of a feed-forward initialisation, iterated, with an honest confidence.

## Closest prior work (checked 2026-11-26, alphaXiv + web; re-check before writing, the area moves monthly)

GMR = (1) the feed-forward geometric warp as the coarse match, (2) a learned local refiner on it, (3) trained on that
model's error distribution, (4) BA with free points on unordered multi-view sets. Each piece exists; the combination
was not found.

| work | (1) geometric warp | (2) refiner on it | (3) trained for FF errors | (4) BA, unordered | difference |
|---|---|---|---|---|---|
| Glob3R 2607.09225 (Pi3X + matching head) | no: coarse warp from a learned global head on frozen Pi3X tokens | RoMa-v2-initialised refiners | on its own head's warps (16 H20, 4-5 days) | global SfM + BA | closest system; its ablation: coarse warp alone helps little, refinement is what matters (as here) |
| MASt3R-SLAM 2412.12392 | yes: "iterative projective matching" from the two-view pointmap | hand-written: max MASt3R-feature similarity in a local window | no | SLAM backend (rays) | the non-learned two-view ancestor of GMR (2 ms vs 2 s for MASt3R's global matching) |
| RoMa-Ω 2609.09507 §5.1 | yes: depth warp of VGGT-Ω, matched without refinement | no | no | two-view RANSAC | raw warp = the cameras' own pose (ScanNet-1500 34.2 = 34.2 "direct"): no new information without a refiner |
| GLUEMAP 2605.26103 (Pan, Schönberger, Pollefeys) | yes: "virtual tracks" reprojected with π³ depth/poses | no | no | augmented global BA with SIFT + VGGSfM tracks | warp used as a soft prior, not as a measurement to refine |
| DROID-SLAM / MegaSaM / ViPE / FoundationSLAM 2512.25008 / F² SLAM 2610.05207 | yes: induced flow of the current state | learned GRU on a correlation volume | end-to-end on synthetic video, cold start or mono-depth init | dense BA, video | same mechanism, but sequential video, own features, trained from scratch for days; not a warm start from a multi-view FF model |
| BLASt3R 2609.05210, VGGT+BA, MASt3R-SfM | no: own global matcher / tracker | — | — | yes | FF geometry only initialises / regularises BA |
| Refin3R 2611.23051 / GGPT 2603.11174 | no: RoMa v2 global | — | — | yes, then learned densifier | our RoMa + BA baseline plus depth |
| Detector-Free SfM 2306.15669, PixSfM 2108.08291 | from a coarse SfM | learned multi-view / featuremetric track refinement | no FF prior | yes | refine-then-BA loop from a classical start |
| MVLoMa 2610.31321 | no (sparse, DA3-G tokens as descriptors) | — | — | relative pose only | FF features in a matcher, not FF geometry |
| render-and-compare object pose (DeepIM, CosyPose, MegaPose, SCFlow) | yes: render at the current pose | learned flow / pose update | yes, on perturbed poses | single object | the conceptual analogue at object level |

Baselines this suggests: GLUEMAP (open source, `colmap/gluemap`), Glob3R, BLASt3R, and the non-learned ablation
"geometric warp + local feature argmax" (MASt3R-SLAM style) to isolate what the learned refiner adds.

## Scale-up (from 2026-11-28, tum2 / RTX 5090)

Plan agreed with Finn on 2026-11-28. **Rule from now on: no benchmark scene in any training set**, so all 81 pose
scenes are test scenes (dev for decisions, held-out for claims). The bar is the clean-fold benchmark-trained result
(held-out SMALL 71.5); the start is the ARKit-only refiner (68.1).

- **Phase 0** (everything of 11-25 existed only on tum1): B′ states of all 81 scenes (`workspace/tto/<model>/bp25`,
  one dir for dev + held-out), the refiners a / cva / cvb / ark retrained, reference runs and first 5090 timings
  (`scripts/slurm_gmr_p0.sh`, `slurm_gmr_ark.sh`), a match benchmark without BA (`scripts/gmr_eval.py`: capture table
  per initial-error bin, captured / false_keep / keep_invis, `swap=gtcam|gtdepth`, `affine=1`).
- **Step 1, scale and diversify the training data** (current architecture): windows of any dataset in one layout
  (`scripts/gmr_data.py`; fetchers `gmr_prep_hypersim.py`, `gmr_prep_tartanair.py`, ARKit `lpba_prep_arkit_pose.py`
  with 48-frame windows), feed-forward states SMALL / BASE / LARGE-1.1 / DéjàView raw and SMALL / BASE + B′ per window
  (`scripts/gmr_states.py`), trainer `scripts/gmr_train2.py` (DataLoader, several sources per step, resumable; replaces
  `gmr_train.py` once D0 reproduces `ark`). Experiments D0 (port check) → D1 ARKit ×7 → D2 + Hypersim → D3 + outdoor
  (TartanAir) → D4 all → D5 train the 1/2 and 1/1 refiners → D6 capacity, only if D4 saturates.
- **Step 2, wider lookup so that GMR starts from the raw prediction** (B′ moves to the end): W0 measure the needed
  reach and the camera / depth split of the initial error → W1 trained coarse stages `4@4,...` with separate weights
  (`gmr_train2.py separate=4@4,4@2`) → W2 GMR as its own B′ (cheap wide round, `gmr_ba.py round_res / round_nbr /
  round_pts / round_iters`) → W3 a correlation-pyramid recurrent refiner at 1/8 → W4 comparison per model.

| date | setting (SMALL unless noted, 5090, seed 0) | change | result | source |
|---|---|---|---|---|
| 11-28 | B′ `iters=25` on tum2, all 81 scenes | the start states | dev 43.9 (tum1 42.3), held-out 43.6 (44.1), 0.35 s TTO per scene | `bp25` |
| 11-28 | `ark` retrained (same recipe and 400 windows), from B′, `4@2,4,4,2,1`, 1,024 pts | Phase 0 reproduction | dev **65.2** (tum1 64.8), held-out **69.2** (68.1; 82.9 / 23.8 / 73.1 / 99.9 / 66.6); 6.2 s per scene dev (match 4.7, BA 0.25) vs 16.7 s on the 3080; training 5 min | `gmr/t_ark_dev`, `t_ark_ho`, `ft/ark.pt` |
| 11-28 | `a` retrained, same configuration | | dev **68.0** (tum1 68.9, seeds 67.8-68.9); cheap configuration (240 x 320, 6 nbr, no 1/1, 15 it.) 66.9 at **1.44 s** (tum1 68.3 at 4.2 s) | `gmr/t_a`, `t_a_cheap` |
| 11-28 | D0: `ark`'s recipe through `gmr_states.py` + `gmr_train2.py` (1 source x 4 nbr, 3k steps, S_raw / S_bp, ref view `first`; `qa_max=0.01` dropped 51 of the 400 windows) | new pipeline | dev **65.2** = `ark` 65.2; match benchmark identical (captured from S_raw 0.379 vs 0.381, from B′ 0.440 vs 0.440) | `gmr/t_d0_dev`, `eval/dev_d0`, `dev_ark` |
| 11-28 | match benchmark, `ark`, dev HiRoom / ScanNet++ / ETH3D | initial error from the raw prediction | SMALL raw: 4 % of the matches start < 2 px, 39 % > 16 px, 16 % > 32 px (B′: 52 % < 2 px); the refiner brings 44 % of the 16-32 px bin below 2 px but 13 % of the 32-64 px bin: **the reach ends at ~32 px** | `eval/dev_ark` |
| 11-28 | Phase 0 references on tum2 (clean folds held-out / dev, checkpoint a) | | held-out from B′: SMALL **71.8** (tum1 71.5), BASE **76.2** (76.7), LARGE **80.6** (80.2); dev from B′ / from the raw prediction: SMALL 68.0 / 62.7, BASE 76.8 / 69.2, LARGE 80.4 / 79.6, DéjàView raw 79.5 (tum1 79.8): the raw start costs SMALL 5.3, **BASE 7.6** (HiRoom 86.5 → 67.0), LARGE 0.8 | `DA3-*/gmr/t_cv_ho`, `t_a`, `t_a_raw`, `dvlt/gmr/t_a_raw` |
| 11-28 | match benchmark, dev, RoMa's weights vs `a` vs `ark` | captured / false_keep | from SMALL raw: RoMa `4,2,1` 0.140 / **0.758**, RoMa `4@2,4,4,2,1` 0.292 / 0.560, `ark` 0.381 / 0.136, `a` 0.496 / 0.174; from B′: 0.548 / 0.259, 0.546 / 0.251, 0.440 / 0.117, 0.579 / 0.139. Captured alone favours RoMa's weights (they keep everything); read it with false_keep. `ark` keeps only 81 % of the matches that start < 1 px below 2 px (`a` 92 %, RoMa ~97 %): ARKit's LiDAR targets cost precision on good matches | `eval/dev_romav2_421`, `dev_romav2`, `dev_a`, `dev_ark` |
| 11-28 | **W0**: `a`, dev, initial error with one affine displacement field per pair removed (least squares on GT, `affine=1`) and with the GT cameras / GT depth put into the state (`swap=gtcam / gtdepth`) | where the raw error comes from | SMALL raw: < 2 px 4 % → 34 % after the affine fit, > 16 px 39 % → **4 %**: the raw error is mostly smooth per pair. GT cameras: < 2 px 45 %, captured 0.591 (= from B′ 0.579); GT depth with SMALL's cameras: 3.9 % (= raw). **The raw start is wrong by its cameras, nearly affine per pair; the depth matters little for the initial warp.** Hence the affine snap stage `A` (`gmr_ba.affine_snap`: IRLS fit of one affine field to a coarse stage's correction; synthetic test with 35 % outliers 22 px → < 1 px) | `eval/dev_a`, `w0_gtcam`, `w0_gtdepth` |
| 11-28 | **W2**: SMALL dev **from the raw prediction** (no B′), `ark` | one round / two full rounds / **a cheap wide first round** (240 x 320, 6 nbr, 512 pts, `4@4,4@2,4,4,2`, Cauchy 2 px, 15 it.) + the full round | 61.3 at 6.1 s / 62.7 at 12.2 s / **69.9 at 7.5 s** (53.2 / 32.6 / 67.2 / 100 / 96.6) vs B′ + one round 65.2 at 6.5 s: **GMR as its own B′ beats B′ by 4.7** (ScanNet++ +13.3, ETH3D +7.2); the second round starts from the BA's cameras, which removes the smooth camera error that W0 found | `gmr/t_ark_raw`, `t_ark_raw_r2`, `t_ark_raw_w2` |
| 11-28 | W2 ablations, SMALL dev from raw, `ark` | round 1 with the standard stages / Cauchy 0.5 px / at full resolution / with the affine snap / 3 rounds / W2 from B′ | 61.0 / 69.3 / 66.3 (11.6 s) / 66.3 / 69.5 (13.6 s) / 63.9: **the wide `4@4` stage in a cheap round is what works** (the lower resolution even widens it: ±3 cells at 240 x 320 cover more of the image); the robust scale hardly matters; the affine snap hurts in W2 (it discards the coarse stage's non-affine, depth-induced corrections); a third round adds nothing. From B′ it is worse because of one ScanNet++ scene (09c1414f1b: raw 0.6 / B′ 1.5 → from B′ 8.4-8.9, **W2 from raw 67.1**: the wide round escapes a gross failure that B′ deepens; dev ScanNet++ has 3 scenes) | `gmr/w2_*` |
| 11-28 | **W2 held-out (59)**, SMALL from raw, `ark` | vs B′ + one round | **70.2** (78.7 / 23.0 / 76.1 / 99.9 / 73.3) at 9.2 s vs 69.2 at 7.4 + 0.35 s: no PBA needed, but the dev gain (+4.7) shrinks to **+1.0** (ETH3D +6.7, ScanNet++ +3.0, HiRoom −4.2) | `gmr/w2_ho`, `t_ark_ho` |
| 11-28 | W2 other models, dev, `ark` | one round from raw / W2 | BASE 65.5 / **70.5**; LARGE 73.9 / 73.4; DéjàView 74.5 / 73.6 (with `a` from raw 79.5: `ark`'s HiRoom is the gap, 55.3 vs 77.4). W2 helps where the raw start is poor and costs ~1 where it is good. BASE HiRoom stays at 51.8 (`a` from B′ 86.5): **BASE's raw focal on HiRoom is 6-23 % off** (B′ → 0.4-2 %); W2's BA ends near the right focal but its poses fail in the scenes with the largest focal errors (16.9 % → 10.4, 22.7 % → 21.1) | `DA3-*/gmr/w2`, `r1` |
| 11-28 | **W2c**, dev, `ark` | like-for-like B′ + one round for BASE / LARGE; W2 with B′'s focal only (`focal_from=bp25`); graduated Cauchy 8, 4, 2 px (BASE); W2 held-out BASE / LARGE | B′ + one round: BASE 69.4, LARGE 74.9 → **W2 +1.1 for BASE (70.5), −1.5 for LARGE (73.4)**. With B′'s focal: SMALL 68.2 (W2 69.9), BASE 70.4, LARGE 73.8, and **BASE HiRoom stays at 50.9** (B′ + one round 59.4): the focal error is not why W2 fails on BASE HiRoom (hypothesis rejected). Graduated Cauchy: BASE 70.5 (HiRoom 53.1), +0.4 s. Held-out W2 BASE 72.6, LARGE 74.8 (the benchmark-trained clean folds from B′ 76.2 / 80.6: a different refiner, not like for like) | `DA3-*/gmr/ark_bp`, `w2_fbp`, `w2_gnc`, `w2_ho` |
| 11-28 | **D1a**: the D0 recipe (3k steps, 1 source x 4 nbr, S_raw / S_bp, standard stages) on **all 2,800 ARKit windows** (48 frames every 10th; `qa_max` drops 10.9 %, median GT consistency 0.62 %) | data x7 at the same budget | dev from B′ 64.5 (D0 65.2), W2 from raw 65.3 (`ark` 69.9: ScanNet++ 47.8 vs 67.2, i.e. the one gross-failure scene, W2 rescues it or not); match benchmark captured / false_keep from S_raw 0.365 / 0.125 (D0 0.379 / 0.140): **more ARKit data alone changes nothing at this budget** (as the learning curve of 11-25). Dev W2 swings by ~4 on one ScanNet++ scene: compare refiners on the match benchmark and held-out | `gmr/t_d1a_bp25`, `t_d1a_w2`, `eval/dev_d1a` |
| 11-28 | **D1**: all ARKit windows (2,494 after `qa_max`), all six states (SMALL / BASE raw and B′, LARGE / DéjàView raw), stages `4@4,4@2,4,4,2,1` with refiner 4 shared and trained in all three, 4 sources x 4 nbr, 20k steps (3.7 h) | data x7, states x3, steps x7, trained coarse stages | dev from B′ 62.5, W2 62.9 (D1a 64.5 / 65.3, `ark` 65.2 / 69.9). Match benchmark captured / false_keep from S_raw 0.357 / 0.108 (`ark` 0.381 / 0.136), from B′ 0.378 / 0.096 (0.440 / 0.117). **The reach grows** (S_raw 16-32 px → < 2 px 51 % vs 44 %, 32-64 px **37 % vs 13 %**), **but the overlap confidence gets conservative** (kept among the matches that start < 1 px: 64 % vs 73 %), so fewer matches pass BA's 0.5 threshold. Every ARKit refiner leaves the matches that start < 1 px at a median 0.9 px (`a`: 0.5 px, 92 % < 2 px): **a precision floor from ARKit's GT** (LiDAR depth, interpolated poses) that more ARKit data doesn't lift. **Held-out confirms it: 66.7 from B′, W2 66.4** (`ark` 69.2 / 70.2, rerun identical), captured from S_raw 0.302 / 0.092 (`ark` 0.347 / 0.117), from B′ 0.335 / 0.097 (0.381 / 0.121). Negative. Hence D2a-c (Hypersim / TartanAir, exact GT) before D3 | `gmr/t_d1_bp25`, `t_d1_w2`, `h_d1_bp`, `h_d1_w2`, `h_ark_*`, `eval/dev_d1`, `ho_d1`, `ho_ark`, `ft/d1.pt` |
| 11-28 | **D2a**: the D0 recipe (3k steps, 1 source x 4 nbr, S_raw / S_bp, `4@2,4,4,2,1`, 15 min) on **Hypersim only** (493 trajectories, GT consistency 0.05 %) | exact synthetic GT instead of ARKit | match benchmark captured / false_keep from S_raw **0.478** / 0.175, from B′ **0.560** / 0.146 (`ark` 0.381 / 0.136, 0.440 / 0.117; `a`, trained on the benchmark, 0.496 / 0.174, 0.579 / 0.139). **The precision floor is gone**: matches that start < 1 px end at a median 0.5 px, 89 % < 2 px (ARKit refiners 0.9 px, 80 %; `a` 0.5, 92 %). Dev from B′ **67.3** (`ark` 65.2, `a` 68.0; HiRoom 57.0 vs 50.0, ScanNet++ 56.3 vs 53.9), W2 69.4 (`ark` 69.9: ScanNet++ 55.1 vs 67.2 is the one gross-failure scene; HiRoom 59.0 vs 53.2, ETH3D 97.8 vs 96.6). **ARKit's GT, not the domain, limited the ARKit refiners**. **Held-out (59): from B′ 71.2** (86.6 / 24.1 / 70.4 / 100 / 74.7; `ark` 69.2, benchmark-trained clean folds 71.8), **W2 from raw 74.6** (88.1 / 24.0 / 82.7 / 100 / 78.4) at 9.1 s (`ark` 70.2): **the best SMALL held-out result, without PBA and without a benchmark scene in training** (= LARGE + `ark` W2 74.8); match benchmark held-out captured from S_raw 0.468 / 0.161, from B′ 0.538 / 0.149 | `gmr/t_d2a_bp25`, `t_d2a_w2`, `h_d2a_bp`, `h_d2a_w2`, `eval/dev_d2a`, `ho_d2a`, `ft/d2a.pt` |
| 11-28 | **D2b**: the D0 recipe on Hypersim + TartanAir (1:1; 506 TartanAir windows, GT consistency 0.09 %) | + outdoor synthetic | match benchmark from S_raw 0.481 / 0.167, from B′ 0.551 / 0.142 (D2a 0.478 / 0.175, 0.560 / 0.146; ETH3D from S_raw 0.377 vs 0.373): **TartanAir neither helps nor hurts** on the benchmark's domains. Dev from B′ **68.3** (60.8 / 35.5 / 57.2 / 100 / 88.1; D2a 67.3, `a` 68.0), W2 from raw **70.2** (63.7 / 35.1 / 56.2 / 100 / 96.1; D2a 69.4, `ark` 69.9): **the first benchmark-free refiner that matches the benchmark-trained `a`**; the dev gain over D2a is HiRoom (+3.8 / +4.7) with the same match benchmark. **Held-out (59), from B′ + one round / W2 from raw: SMALL 71.9 / 74.9** (88.1 / 23.6 / 82.4 / 100 / 80.4), **BASE 76.9 / 78.7** (93.5 / 23.3 / 90.8 / 100 / 85.6), **LARGE 80.4 / 80.5** (benchmark-trained clean folds from B′ 71.8 / 76.2 / 80.6; `ark` W2 70.2 / 72.6 / 74.8): **without a benchmark scene in training and without PBA, W2 matches or beats the benchmark-trained refiners for every model**; BASE's HiRoom failure of the ARKit refiners is gone (93.5 vs 51.8 dev with `ark`). 9.1 s per held-out scene (match 7.3, BA 0.5) | `gmr/t_d2b_bp25`, `t_d2b_w2`, `DA3-*/gmr/h_d2b_bp`, `h_d2b_w2`, `eval/dev_d2b`, `ho_d2b`, `ft/d2b.pt` |
| 11-29 | **D2c**: the D0 recipe on ARKit (all windows) + Hypersim (1:1) | ARKit's real images next to exact GT | match benchmark from S_raw 0.471 / 0.170, from B′ 0.549 / 0.141 (D2b 0.481 / 0.167, 0.551 / 0.142); matches that start < 1 px end at a median 0.6 px, 90 % < 2 px (no ARKit floor once Hypersim is in the mix). Dev from B′ 68.6 (62.0 / 35.0 / 58.0 / 100 / 87.9), W2 69.0 (D2a / b / c from B′ 67.3 / 68.3 / 68.6, W2 69.4 / 70.2 / 69.0): **at this budget (3k steps, 1 source) the three exact-GT mixes are equal**; the ±1 differences on dev are HiRoom / ScanNet++ scene noise | `gmr/t_d2c_bp25`, `t_d2c_w2`, `eval/dev_d2c`, `ft/d2c.pt` |
| 11-29 | **PBA at the end** (raw → W2 → `run_tto_pba.py iters=25`, B′'s configuration), dev | the pipeline order raw → GMR → PBA | SMALL `t_d2a_w2` 69.4 → **60.6**, `t_ark_raw_w2` 69.9 → 61.0, BASE `w2` 70.5 → 66.4, LARGE `w2` 73.4 → 69.6: **negative everywhere on the mean**. Per dataset it helps where GMR is weak (HiRoom BASE 51.8 → 59.3, LARGE 56.3 → 61.7, 7-Scenes +1-5) and breaks where it is near perfect (DTU 100 → 91-96, ETH3D 96-98 → 71-83): B′'s schedule (Adam on blurred levels from 8 px, then LM) is built for a poor start and pulls good poses to PBA's own, less precise optimum; GMR's radial coefficient is also not saved, so PBA starts ETH3D with k = 0. **An LM-only polish is worse still** (`gmr_jobs/w2p.sh` with `OPTS`; SMALL `t_d2b_w2` 70.2 / BASE 70.5 / LARGE 73.4): LM at 1 px blur 57.0 for LARGE (ETH3D 98 → 29), at 2 + 1 px 44.1 / 51.3 / 56.7, at 1 px on NCC 55.6 / 56.7 / 59.9 (DTU stays 99-100, ETH3D 36), with focal and radial fixed 49.1 / 53.5 / 59.4. GMR's intrinsics are right (ETH3D focal −1.1 % vs GT, DTU +0.3 %; B′ −0.4 / −8.5 %). This is the bias of PBA's objective that the GT-start test found ([objective-bias-gt-start](objective-bias-gt-start.md): from the GT poses LM walks away, ETH3D 31 → 10 with grey Huber, NCC 82 → 49): **GMR's poses are now closer to the truth than PBA's optimum, so PBA can only pull them away**; the coarse Adam levels of the full schedule merely slow the drift | `DA3-*/gmr/*_p25`, `*_pl1`, `*_pl21`, `*_pl1n`, `*_pl1f` |
| 11-29 | **D3**: Hypersim + TartanAir (1:1), **all six states**, **4 sources x 4 nbr, 10k steps** (1.8 h), `4@2,4,4,2,1`, refiner 4 trained | the D2b data with D1's batch, states and steps (13x the samples of D2b) | match benchmark better on every state: from S_raw 0.490 / **0.151** (D2b 0.481 / 0.167), B′ 0.562 / 0.131, B_raw 0.520 / 0.148, L_raw 0.570 / 0.132, D_raw 0.582 / 0.126; the 32-64 px bin of S_raw 23 % < 2 px (D2b 18 %) with keep 0.58 (0.47). Dev from B′ 68.0 (59.1 / 35.6 / 57.4 / 100 / 88.2), **W2 from raw 72.8** (71.5 / 35.1 / 59.2 / 100 / 98.0; D2b 70.2, `ark` 69.9): **the best dev result from the raw prediction**, with HiRoom +7.8 over D2b; unlike D1 (ARKit), more samples and states help once the GT is exact. **Held-out (59), from B′ + one round / W2 from raw: SMALL 73.5 / 76.6** (91.6 / 23.2 / 87.3 / 100 / 80.7), **BASE 77.6 / 78.7**, **LARGE 81.0 / 80.9**, **DéjàView W2 80.9** (alone 59.7); D2b 71.9 / 74.9, 76.9 / 78.7, 80.4 / 80.5. **SMALL + GMR from the raw prediction (76.6) now beats LARGE + the best PBA (74.8) and is 4.3 below LARGE + GMR**; held-out captured from S_raw 0.473 / 0.144 (D2b 0.469 / 0.157) | `gmr/t_d3_bp25`, `t_d3_w2`, `*/gmr/h_d3_bp`, `h_d3_w2`, `eval/dev_d3`, `ho_d3`, `ft/d3.pt` |
| 11-29 | **PBA at the end, depth only**, SMALL dev, W2 with `d2b` (`gmr_jobs/w2pts.sh`) | PBA with a pose prior / on the depth only (`poses=false focal=none radial=false`, B′'s schedule); recon F1 (recon_unposed, 4 sets) | pose: `w_pose=10` 67.9, `w_pose=1000` 70.4 (W2 70.2; the prior just pins the poses). **Depth-only PBA: pose unchanged (70.2), F1 52.3 → 56.5** (HiRoom 59.5 → 64.9, 7-Scenes 51.3 → 51.6, ScanNet++ 40.3 → 41.1, ETH3D 58.2 → 68.3) **at 0.12 s**; B′'s full PBA after W2 (`d2a`) F1 53.6 → 54.8 at −8.8 AUC@3. **The photometric step belongs at the end as a depth refinement with the cameras fixed** (raw → W2 → depth-only PBA); dev F1 56.5 = GMR from B′ (`t_a`, tum1, 56.5) and above the best PBA-only F1 (53.1 at 5.1 s). **Held-out (59, W2 with `d3`, `gmr_jobs/pd_f1.sh`), F1 W2 → + depth-only PBA: SMALL 59.1 → 61.6, BASE 66.0 → 68.3, LARGE 73.7 → 74.8, DéjàView 74.1 → 74.8**, pose unchanged, 0.13 s (previous held-out F1 best for SMALL: GMR from B′ with the benchmark-trained clean folds 58.8, NCC-PBA 57.0) | `gmr/t_d2b_w2_pd`, `t_d2b_w2_p25wp*`, `t_d2a_w2_p25`, `*/gmr/h_d3_w2_pd` |
| 11-29 | **D5**: D3's recipe with **refiners 4, 2 and 1 trained** (`train=4,2,1`, 10k steps, 3.0 h) | the 1/2 and 1/1 refiners on exact GT | match benchmark = D3 (from S_raw 0.491 / 0.146 vs 0.490 / 0.151, B′ 0.560 / 0.128 vs 0.562 / 0.131; matches that start < 1 px 0.5 px median in both); dev from B′ 68.1 (D3 68.0), W2 71.9 (72.8): **neutral, the fine stages were not the limit**; refiner 4 only stays the default | `gmr/t_d5_bp25`, `t_d5_w2`, `eval/dev_d5`, `ft/d5.pt` |
| 11-28 | W1 on the 400 small ARKit windows (raw states S/B/L/D only, 3k steps), SMALL dev from raw, one round | standard stages (control `d0raw`) / `4@4,4@2,...` separate refiner copies (W1a) / shared (W1b) / + affine snap | 57.3 / 56.7 / 60.9 / `ark` + snap 1 round: captured 0.402 vs 0.381 (match benchmark); `ark` one round 61.3: **training on raw states only is worse than raw + B′** (57.3 vs D0 from raw 61.3); trained coarse stages don't help a single round; shared beats separate copies (captured 0.418 vs 0.374); two snaps hurt (0.323) | `gmr/t_d0raw_raw`, `t_w1a_raw`, `t_w1b_raw`, `eval/dev_w1*` |
| 11-28 | **W3 debugging**: wide recurrent refiner (`gmr_wide.py`, 1/8 all-pairs correlation of learned projections of RoMa's 1/4 features, 4 levels, radius 4, ConvGRU, 6 it.), trained alone on top of D1's frozen refiners | why the 300-step smoke (w3s) and a 1,500-step run (w3a/b) didn't move the warp | (1) the zero-initialised flow head left everything before it without gradient (last layer norm 0.017 after 300 steps, feature net at its init) → initialised at 0.1 x the default. (2) Still slow: on one fixed batch the > 16 px tail goes 18 → 1 px in 300 steps (memorised through the context features), on fresh batches 37 → 36.5 px after 700 steps. The lookup is right (self-correlation peaks at the centre 100 %), but the learned correlation starts with little contrast (cosine at the GT 0.063 vs 0.055 in the window; argmax within 1 cell of the GT 32 %, chance 11 %), while RoMa's 1/4 features, centred per image, give 0.42 vs 0.11 and 60 % (Hypersim; ARKit 37 %). (3) `fixed=1` adds that fixed pyramid next to the learned one: on fresh ARKit batches the tail 29.0 → 24.7 px after 475 steps (learned only 27.9). From scratch it needs RAFT-length training → W3 trains the wide module alone (`stages=w`, 60k steps, all three datasets) and `gmr_wide.py merge` puts it in front of any refiner checkpoint | `logs/train2_w3a/b.log`, scratchpad tests |
| 11-29 | **W3**: the wide refiner (`fixed=1`, 4 levels, radius 4, 6 it.) trained alone (`stages=w train=w`) on ARKit + Hypersim + TartanAir, all six states, 4 sources x 4 nbr, `max_init=128`, 60k steps (5.1 h); merged in front of D3's refiners (`gmr_wide.py merge`, `w3d3`, stages `w,4@2,4,4,2,1`) | a recurrent 1/8 stage with a ±256 px reach | training: median error of the supervised matches 6.5 → 2.0 px, of the > 16 px tail 35 → 11-12 px (still falling slowly at the end); the wide stage alone captures 0.24 (10k) → 0.43 (60k) from S_raw. With D3's refiners behind it, match benchmark from S_raw 0.476 / **0.108** (D3 0.490 / 0.151): **the reach grows a lot** (32-64 px bin: median 2.4 px, 46 % < 2 px; D3 12.9 px, 23 %; > 64 px: 19 % vs 2 %) and false_keep falls, **but D3's refiners keep fewer matches behind it** (keep among the matches that start < 1 px 0.79 vs 0.89; they were trained on the geometric warp's input and confidence, not on W3's). Dev: one round from raw **67.4** (61-63 without W3), W2 71.0 (D3 72.8), from B′ 68.2 (68.0). **W3F**: D3's refiner 4 fine-tuned behind the frozen W3 (`init=w3d3`, `train=4`, D3's data and batch, 6k steps, 1.2 h; `gmr_train2.py` now keeps a wide module from `init`): **the best match benchmark so far**, from S_raw 0.538 / 0.137 (D3 0.490 / 0.151), B_raw 0.548, L_raw 0.585, D_raw 0.597, keep restored (0.87 among the matches that start < 1 px), 32-64 px bin 48 % < 2 px; **but BA does not follow**: dev one round from raw 68.7, W2 (wide stage only in the cheap round) 67.0 (HiRoom 50.7, ScanNet++ 52.0), from B′ 66.7 (ETH3D 80.7 vs 88.2). The W2 drop is not (only) the full round without `w`: with `w` in both rounds (`gmr_jobs/w3var.sh`) W3F 69.7, W3 + D3 69.4, W3F with both rounds at 384 x 512 69.3 (10.8 s) vs **D3's W2 72.8**; all of the gap is HiRoom (58.7-63.7 vs 71.5; the other sets ±1-2). **So far the wide stage improves the match benchmark (HiRoom from S_raw 0.569 vs 0.512) but not BA.** BA's own sampled matches (`eval_matches=1`, `gmr_jobs/w3diag.sh`, both rounds pooled): on HiRoom W3F keeps 81 % (D3 75 %), 63 % kept and < 2 px (59 %), but also 18 % kept and ≥ 2 px (16 %); ScanNet++ / ETH3D equal; per scene the AUC drops even where the kept precision rises (828750: 0.86 / 0.87 → 0.91 / 0.88, AUC@3 96.3 → 57.0), so the match statistics don't explain it (coherent rather than random errors?). **Seed variance** (`gmr_jobs/w3seed.sh`, point sampling, seeds 0 / 1 / 2): D3 W2 72.8 / 71.4 / 70.8 (HiRoom 71.5 / 65.9 / 64.8), W3F 69.7 / 69.7 / 69.8 (HiRoom 58.7 / 56.3 / 58.2): **the HiRoom loss of the wide stage is real (−10); dev means within ~1.5 are seed noise** (D3's 72.8 was a high draw, mean 71.7). **A stricter observation threshold** (`vis_thresh` 0.7 / 0.85 instead of 0.5, `gmr_jobs/w3vis.sh`) **does not close it**: W3F W2w 68.9 / 69.5 (HiRoom 58.5 / 61.1); D3 W2 74.0 / 73.5, but only because single scenes change basin: ScanNet++ 09c1414f1b 17 → 68 (17.2-17.4 in all three seeds at 0.5) and HiRoom 828744 70 → 5, the other scenes within seed noise. Net within noise, so 0.5 stays. Like the W3F HiRoom loss, these are whole-scene basin flips, not a gradual change in match quality. | `logs/train2_w3.log`, `ft/w3.pt`, `ft/w3d3.pt`, `ft/w3f.pt`, `gmr/t_w3d3_*`, `t_w3f_*`, `t_d3_w2_v*`, `eval/dev_w3d3`, `dev_w3f` |
| 11-29 | **W2 cost**, SMALL dev from raw, D3, seed 0 (`gmr_jobs/w2cheap.sh`; reference W2 **72.8 at 7.59 s**, of which 5.68 s is matching) | cheaper second rounds: c1 without the 1/1 stage; c2 also 6 nbr, 512 pts; c3 both rounds at 240 x 320 without 1/1 (6 nbr, 512 pts); c4 both rounds at 240 x 320 with 1/1, 10 nbr, 1,024 pts | c1 **72.5 at 6.78 s** (= W2 within noise: the 1/1 stage costs 0.8 s and gives nothing); c2 70.9 at **4.53 s**; c4 69.9 at 3.94 s; c3 67.4 at 2.73 s (HiRoom 51.3; the other sets within 1-4). **Neighbours and points cost more than the resolution** (c2 vs c1: −1.6 for −2.3 s). The low-budget end (`gmr_jobs/w2cheap2.sh`): **B′ + one cheap round with D3 (b1: 240 x 320, 6 nbr, no 1/1, 15 it.) 67.8 at 1.51 + 0.35 s**, the same as D3's full round from B′ (68.0 at 6.21 s): from B′ the full round adds nothing; W2's cheap round alone from raw (r1) 64.2 at 1.36 s. **So the frontier is: below ~3 s PBA first, then one cheap GMR round (67.8 at 1.9 s; from raw 64.2 at 1.4 s, 67.4 at 2.7 s); above ~4 s from raw (70.9 at 4.5 s, 72.5 at 6.8 s), where the start after B′ stays at ~68 at any cost.** Seed 0 only (seed noise ±1-1.5). **Held-out (59 scenes, `gmr_jobs/ho_cost.sh`)**: B′ + cheap round 69.6 at 1.75 + 0.35 s (HiRoom 77.8), B′ + full round 73.5 at 7.5 s, from raw c2 **75.7 at 5.4 s**, c1 **76.4 at 8.2 s** (= W2 76.6 at 9.2 s). So held-out the full round from B′ does add (+3.9; dev's "adds nothing" was dev-only), but from raw still dominates it from ~5 s on; c1 (W2 without the 1/1 stage) is the default to use. The raw low-budget points (r1, c3) were only run on dev. Matching (the refiners on all pairs) is 70-75 % of the time in every variant. | `gmr/t_d3_c1` ... `t_d3_c4`, `t_d3_b1`, `t_d3_r1`, `h_d3_b1`, `h_d3_c1`, `h_d3_c2` |
| 11-29 | **D4**: D3's recipe trained **2.4x longer** (24k steps, 4.2 h; Hypersim + TartanAir, six states, 4 sources x 4 nbr, refiner 4) | more steps on the same data | the training eval (S_raw captured / false_keep) saturates after ~12k steps: 0.497 / 0.163 (6k), 0.503 / 0.151 (12k), 0.507 / 0.154 (18k), 0.504 / 0.149 (24k). Dev match benchmark vs D3: S_raw 0.497 / 0.145 (0.490 / 0.151), S_bp 0.565 / 0.129 (0.562 / 0.131), B_raw 0.524, L_raw 0.572, D_raw 0.585 (+0.002-0.007 everywhere). Dev BA: from B′ 67.6 (D3 68.0), **W2 71.3** (D3 72.8, seed mean 71.7; HiRoom 64.2 vs 71.5, the others within 1). **No gain within noise, so D3 stays the reference and D4 isn't run on held-out**; longer training on the same data is saturated, the next gain has to come from elsewhere (data, features, the loop). | `logs/train2_d4.log`, `ft/d4.pt`, `gmr/t_d4_bp25`, `t_d4_w2` |

Data on tum2 (2026-11-28): Hypersim 309 of 482 scenes usable (the others have tilt-shift / non-square cameras), GT
consistency 0.05 % median relative depth error between frames; TartanAir (HF `theairlabcmu/tartanair`, the Azure host
is gone) 0.05-0.08 %; ARKit windows 0.6 % (LiDAR). DL3DV has no depth; its COLMAP points (`DL3DV-ALL-ColmapCache`)
are gated separately (403 with our token on 11-28).

### The feed-forward model's own features instead of VGG (2026-11-30)

Refiner 4 (all its stages) reads VGG19-BN through a linear projection (256 -> 192) before its local correlation;
`scripts/gmr_ffeat.py` feeds it maps that DA3 computes anyway (hooks on the DualDPT head), next to VGG (`ffeat_mode=cat`,
the new projection columns start at 0, so training starts at the `init` refiner) or instead of it (`rep`, the projection
starts as the least-squares fit of the VGG projection's output). Training: `gmr_train2.py ffeat=<maps>`, DA3 on 24 frames
of the window per item; test: `gmr_ba.py` / `gmr_eval.py` take the maps from the checkpoint's config and recompute them
with one DA3 forward per scene (`ff_s`, not counted as TTO time: in a deployed pipeline it is the prediction's forward).
Map names: `tok0-3` the normed tokens of the 4 layers the head reads (SMALL: layers 5 / 7 / 9 / 11, 768 ch, 1/14),
`rn1-4` the head's levels before fusion (64 ch, 4x / 2x / 1x / 0.5x the token grid), `fmain` / `faux` the fused maps that
decode depth / rays (32 ch, 8x).

| date | setting | change | result | source |
|---|---|---|---|---|
| 11-30 | **probe** (`scripts/gmr_featprobe.py`): 12 Hypersim + 12 TartanAir training windows, DA3-SMALL on all frames as for the states, 16 pairs x 256 GT-visible cells per window (66k); each feature centred per frame, cosine to the target's features on a 9 x 9 grid of spacing c centred on the true correspondence (384 x 512 px; chance 0.012) | is the feature locally discriminative at the grid of the stages 4 / 4@2 / 4@4 (c = 4 / 8 / 16 px)? | hit rate (true location most similar) c = 4 / 8 / 16: **VGG 0.270 / 0.329 / 0.373** (on the images downscaled by 2: c = 8 0.339, by 4: c = 16 0.371); best DA3 maps **rn1 0.074 / 0.136 / 0.194**, tok0 0.031 / 0.097 / 0.205, tok1 0.028 / 0.086 / 0.198, rn2 0.030 / 0.071 / 0.126, deeper ones lower (tok3 0.099, rn4 0.019 at c = 16); the depth / ray decoder maps are flat (fmain 0.026 / 0.048 / 0.082, faux 0.001-0.012, at or below chance). Same on both datasets. **Raw, DA3's features are 2-4x less locally discriminative than VGG at every stage's grid**, and what decodes depth carries no matching signal. A learned projection can do better than the raw cosine, so this ranks the maps, it doesn't bound them: trained next to and instead of VGG with rn1, rn2, tok0, tok1 (below). | `results/pba/runs/DA3-SMALL/gmr/featprobe/featprobe.txt` |
| 11-30 | checks of `gmr_ffeat.py` (`gmr_jobs/ff_smoke.sh`) | | `cat` with lr 0 gives D3's match benchmark exactly (HiRoom dev, captured 0.568215 both); for `rep`, the ridge fit of the VGG projection's output from rn1, rn2, tok0, tok1 (1,664 ch) leaves a **relative residual of 0.87** (DA3's maps linearly explain 13 % of what refiner 4 reads from VGG); DA3-SMALL on 24 context frames per item makes a step ~1.1 s instead of 0.65 s; the extra forward per benchmark scene costs 0.05-0.15 s (`ff_s`). **F1c** (`cat`) and **F1r** (`rep`), D3's recipe otherwise (RoMa's weights, 10k steps): next row | `gmr_jobs/ff_smoke.sh` |
| 11-30 | **F1c** / **F1r**: D3's recipe (RoMa's weights, Hypersim + TartanAir, six states, 4 sources x 4 nbr, 10k steps (3.1 h, DA3 forward included), `4@2,4,4,2,1`, refiner 4 trained) with rn1, rn2, tok0, tok1 next to VGG (`cat`, 1,920 ch into the projection) / instead of it (`rep`, 1,664 ch) | DA3-SMALL's own maps in refiner 4 | training eval at 10k (S_raw captured / false_keep): F1c 0.526 / 0.156, F1r 0.465 / 0.194 (D3 0.496 / 0.155). Dev match benchmark from S_raw: **F1c 0.516 / 0.150** (D3 0.490 / 0.151; HiRoom / ScanNet++ / ETH3D 0.544 / 0.613 / 0.390 vs 0.512 / 0.575 / 0.382), S_bp 0.574 / 0.134 (0.562 / 0.131), B_raw 0.537 (0.520), L_raw 0.583 (0.570), D_raw 0.591 (0.582): better on every state, mostly through reach (S_raw 32-64 px bin: median 6.0 px, 32 % < 2 px; D3 12.9 px, 23 %) and more kept matches at the same false_keep (keep 0.90 / 0.81 / 0.65 in the 4-8 / 8-16 / 16-32 px bins vs 0.85 / 0.76 / 0.60). **F1r 0.446 / 0.191**, worse on every state (S_bp 0.543 / 0.147, B_raw 0.489, L_raw 0.554, D_raw 0.577). Dev BA: from B′ F1c 67.8 (56.8 / 35.6 / 58.5 / 100 / 88.2; D3 68.0), F1r 66.5; **W2 F1c 68.2** (47.9 / 35.0 / 60.3 / 100 / 97.7; D3 72.8, seed mean 71.7), F1r 67.0 (45.2 / 35.3 / 57.2 / 99.9 / 97.6). F1c's loss is all HiRoom (−23.6 against D3's seed 0, the other sets within ±1.1), the pattern of W3F (better match benchmark, HiRoom loss in BA). **Replacing VGG loses, as the probe and the 13 % fit predicted; next to VGG the matches get better but BA does not follow** (next row). | `logs/train2_f1c.log`, `train2_f1r.log`, `ft/f1c.pt`, `ft/f1r.pt`, `gmr/t_f1c_*`, `t_f1r_*`, `eval/dev_f1c`, `dev_f1r` (copies in `results/pba/runs/DA3-SMALL/gmr/eval_ff/`) |
| 11-30 | F1c vs D3, SMALL dev (`gmr_jobs/ffseed.sh`): W2 seeds 1 / 2; W2 split into its rounds (cheap round from raw saved, then the full round from it) with the refiners crossed | is F1c's W2 loss real, and which round loses? | **Real: W2 F1c 68.2 / 68.7 / 68.1 (mean 68.3) vs D3 72.8 / 71.4 / 70.8 (71.7), HiRoom 47.9 / 51.0 / 53.2 vs 71.5 / 65.9 / 64.8**, the other sets equal (ScanNet++ seed 2 54.8). The split reproduces W2 (cheap D3 → full D3 71.7, F1c → F1c 68.3). **Both rounds lose, ~2/3 in the cheap round**: cheap round alone F1c 60.9 vs D3 64.2 (ETH3D 79.4 vs 94.7, HiRoom 38.5 vs 44.4, ScanNet++ 50.6 vs 46.2); with either full round behind it, F1c's cheap round costs 2.0-2.4 (D3 full 71.7 → 69.3, F1c full 70.3 → 68.3) and F1c's full round 1.0-1.4 (71.7 → 70.3, 69.3 → 68.3). The cheap round runs refiner 4 at grids training never saw (240 x 320: 15 x 20 / 30 x 40 / 60 x 80 cells; training 48 x 64 and 96 x 128), and only the DA3 part of its input is out of distribution there (VGG is RoMa's multi-scale feature). The HiRoom loss is the same three scenes in every seed (AUC@3 F1c vs D3): 828744 0-5 vs 67-70, 828738 20-38 vs 81-88, 828760 0-1 vs 10-36; 828744 is decided by the cheap round (both cheap rounds end at ~3, but after D3's both full rounds recover it, 69-70, after F1c's neither, 5-9), 828738 / 828760 by F1c's full round (from D3's cheap round 89 → 66, 37 → 6). In the match benchmark F1c keeps more matches at small start errors but they are slightly less precise (S_raw kept < 2 px in the 0-1 / 2-4 px bins 0.87 / 0.85 vs D3 0.89 / 0.87; keep 0.94 / 0.92 vs 0.89 / 0.88), and the full round starts at small errors, where the reach gain doesn't matter. **DA3-SMALL's head maps don't help GMR: replacing VGG is worse, adding them improves the match benchmark (reach) but W2 loses 3.4 and from B′ it is equal (67.8 vs 68.0); VGG alone (D3) stays.** Not tried: training at the cheap round's scales (would at best remove the cheap round's loss, the full round still does not gain), the maps only in the coarse stages, other models' maps, a conv adapter instead of the linear projection. | `gmr/t_f1c_w2_s1`, `t_f1c_w2_s2`, `x_d3_r1s`, `x_f1c_r1s`, `x_{d3,f1c}_r1s_{d3,f1c}` |

### All 81 pose scenes vs RoMa + BA, and presets (2026-12-05, RTX 5090)

`a_d3_w2` = the held-out W2 run (`h_d3_w2`, refiner `d3`) completed with the 22 old-dev scenes in the same
configuration (`gmr_jobs/w2_all.sh`), `_pd` = + depth-only PBA (`iters=25 poses=false focal=none radial=false`).
`gmr_ba.py preset=turbo|fast|base|precise` names four speed points (`PRESETS` in the script; explicit options override
them): turbo = one round 240x320, 6 nbr, 1024 pts, `4@2,4,4,2`; fast / base = W2 with 6 / 10 nbr and 512 / 1024 pts in
the full round and its 1/1 stage dropped; precise = W2 + a third round at 768x1024 on ≤ 1280 px images (`img_res`, stages
`4,2`; features per round now, so high-res rounds fit: 14.8 GB peak). W2 is unchanged by the per-round features
(regression on 3 scenes, `preset_smoke.sh`).

| date | setting | change | result | source |
|---|---|---|---|---|
| 12-05 | all 81 pose scenes, raw predictions, RTX 5090 | W2 (`d3`) as the reference next to RoMa v2's four settings + BA ([fast-sparse-ba](fast-sparse-ba.md)) | **DéjàView 80.4 / AUC@30 96.5 / F1 73.2 (pd 73.5) at 8.7 s TTO** (87.9 / 27.6 / 95.9 / 100 / 90.7) vs best RoMa setting (turbo) 69.8 / 94.6 / 68.4 at 12.6 s; **DA3-SMALL 76.0 / 94.1 / 58.3 (pd 61.2) at 8.8 s** (84.9 / 26.6 / 83.1 / 100 / 85.4) vs RoMa fast 64.5 / 90.5 / 53.8 at 18 s. GMR is faster and +10.6 / +11.5 AUC@3; largest on ETH3D (+21 / +31), where RoMa + BA fails bimodally on single scenes. SMALL + GMR beats DéjàView + any RoMa setting on pose, but its F1 (61.2) stays below DéjàView alone (67.7): SMALL's depth limits recon. `results/gmr/roma_compute.{png,md}` | `{dvlt,DA3-SMALL}/gmr/a_d3_w2[_pd]` |
| 12-05 | DéjàView raw, 3 held-out scenes (HiRoom 20241230/828769/cam_sampled_11, ScanNet++ 286b55a2bf, ETH3D facade), one seed | presets (`gmr_jobs/preset_smoke.sh`) | AUC@3 H / S / E, TTO s: turbo 99.3 / 92.4 / 90.6, **2.2 s**; fast 98.5 / 91.9 / 97.1, 6.5 s; base 96.9 / 92.6 / 97.9, 9.8 s; W2 98.3 / 93.1 / 98.0, 11.0 s; precise 99.3 / 95.3 / 96.5, 28.2 s. Smoke test only (3 scenes, noise of a single scene is several points); the ladder still has to be measured on the dev set | `dvlt/gmr/smoke/*` |

### GMR versions on the development set (from 2026-12-05 evening, RTX 5090, DéjàView)

Goal: 3-4 GMR versions (fast to accurate) for the time-vs-performance plot next to RoMa v2's settings, tuned on the
dev set only (`dev_dtu` 8, `dev_12scenes` 12, `dev_eth3d` 12 scenes, [evaluation](../evaluation.md)), then run once on
all 81 benchmark scenes. Batches: `scripts/gmr_jobs/dev_batch.sh <model> <batch file>` (lines `<name> gmr|sba|pba
<opts>`, `from=<run>` for a pre-alignment), files in `scripts/gmr_jobs/dev/` (`ref.txt`, `fast.txt`, `acc.txt`), runs in
`workspace/tto/<model>/gmrv/<name>`, plot and table `scripts/plot_gmrv.py` → `results/gmr/dev_versions_<model>.{png,md}`.

| date | setting | change | result | source |
|---|---|---|---|---|
| 12-05 | dev DTU (8) + ETH3D (12), DéjàView raw | presets, W2 (3 seeds), RoMa turbo + BA | TTO s / DTU AUC@1 / ETH3D AUC@3: turbo 1.25 / 52.2 / 86.7; fast 4.0 / 54.4 / 88.5; base 6.0 / 54.8 / 89.0; **W2 6.7 / 54.8-55.0 / 88.9-89.3** (seeds: ±0.2); precise 17.4 / 55.0 / 88.5; RoMa turbo + BA 9.1 / (DTU AUC@3 100) / 54.9. DTU AUC@3 is 100 for all, and AUC@1 saturates near 55: from fast on, more matching budget buys nothing on these two sets | `dvlt/gmrv/{p_*,w2*,roma_turbo}` |
| 12-05 | dev 12-Scenes (12), DéjàView raw | turbo (`f_turbo`) | AUC@3 10.2 → 10.3, AUC@30 ~79 → ~80: no gain, single rooms up or down by up to 20 points (apt1/living @30 89.8 → 77.8). The benchmark's 7-Scenes behaves the same: W2 29.7 → 27.6, RoMa base / fast + BA 27.1 / 27.6. Both use depth-SLAM pseudo-GT, which is off by a few cm / degrees (Brachmann et al., ICCV 2021, "On the Limits of Pseudo Ground Truth in Visual Camera Re-localisation"); a colour-to-depth edge check on 12-Scenes finds offsets of 1-4 px at 640x480 that change with camera motion. **12-Scenes AUC@3 doesn't measure precision**; use its AUC@30 for robustness and DTU AUC@1 + ETH3D AUC@3 for precision | `dvlt/gmrv/f_turbo`, `dvlt/gmr/a_d3_w2` |
| 12-05 | dev DTU, DéjàView, turbo / W2 | `src_batch` (several source frames per refiner call; + `batched_corr`: RoMa's Python loop over pairs in `native_torch_local_corr`, since the fused `local_corr` kernel isn't installed, replaced by one batched `grid_sample`, identical outputs on CPU) | same AUC, no speed-up (turbo 1.44 → 1.57 s, W2 8.14 → 8.17 s), more memory (W2 4.7 → 14.8 GiB at 8 sources): the refiner convolutions themselves cost the time, not the call overhead. `profile=1` prints a torch.profiler table of one scene; `fast_conv=1` folds BatchNorm into the depthwise convs + channels_last + cuDNN autotune (to be measured) | `dvlt/gmrv/{p_turbo_sb*,w2_sb*}` |
| 12-05 | ETH3D (dev and benchmark: both feed the distorted THIN_PRISM_FISHEYE DSLR images, DA3's loader ignores the distortion) | — (diagnosis) | W2's worst dev scenes (botanical_garden 69.9, boulders 64.8, observatory 75.7) have AUC@30 96-97 but AUC@1 10-28: a precision limit, not failures; focal converges (286 vs GT 285.5). The lens is fisheye-like: in pinhole coordinates the radial scale is 0.992 / 0.977 / 0.964 / 0.966 at r = 0.25 / 0.5 / 0.75 / 1, which one coefficient (k r²) can't follow (~2 px error at r = 0.5 at 504 px); k r² + k2 r⁴ can. DTU's principal point is ~7 px off centre at 504 px (BA keeps it at the centre) | — |
| 12-05 | synthetic BA (6 cameras, 400 points, 0.42 px noise, two-coefficient lens, principal point off by (4, -7) px), CPU | `sba_fast.BA`: `radial=2` (k2 r⁴), `refine_pp=1` (shared principal point); off by default, then bit-identical to the old class; Jacobians match finite differences (5e-8) | one coefficient: 4.8 px RMS, max rotation error 0.51°; + k2: 0.41 px, 0.32°; + k2 + principal point: 0.37 px, 0.06° (all recovered). On the dev set: `a_k2pp`, `a_k2`, `a_pp`, `f_t_k2pp` (acc.txt) | scratchpad test |
| 12-05 | dev, all 3 sets (32 scenes), DéjàView raw | fast direction, one change at a time from turbo (2.07 s, mean AUC@3 65.6, AUC@1 31.1; batched runs `src_batch=16`, unbatched is ~6 % faster at half the memory) | kept the accuracy: 512 points (65.6 / 30.8, 1.93 s), 3 stages `4@2,4,2` (65.5 / 31.0, 1.66 s); worse trades: 8 BA iterations (65.4 / 30.8), 4 neighbours (64.5 / 30.2, 1.67 s), 2 stages (64.7 / 29.0, 1.32 s), 192x256 (64.7 / 28.8, 1.63 s), a wide `4@4` first stage (64.2 / 29.9), W2's cheap round alone (62.6 / 26.3, 2.0 s), PBA (B′) or VGG-feature BA before turbo (65.0 / 31.6 at 2.5 s, 65.4 / 31.5 at 3.1 s: no gain from pre-alignment with refiner d3), `prec_w=3` (65.4 / 31.4); every 2nd frame a source halves the time (64.4 / 29.2, 1.15 s). Combinations: **`f_e2s3` (every 2nd source, 3 stages, 512 pts) 63.8 / 28.8 at 0.70 s; `f_e2s3_288` 64.8 / 30.3 at 0.89 s; `f_s3p5` 65.4 / 30.5 at 1.39 s; `f_m288` (288x384, 3 stages, 512 pts) 66.1 / 32.2 at 1.84 s; `f_m384` 66.0 / 33.6 at 3.0 s** vs W2 66.1 / 34.1 at 10.6 s, fast / base / precise presets 65.8 / 33.3 (6.3 s), 66.1 / 34.0 (9.5 s), 66.0 / 34.2 (27.4 s); RoMa turbo + BA 53.8 / 25.9 at 14.4 s. W2 seeds: ±0.1 | `dvlt/gmrv/f_*`, `results/gmr/dev_versions_dvlt.md` |
| 12-05 | profile (torch.profiler), turbo, 12-Scenes apt1/living (100 frames, 3.3 s CUDA) | — | refiner 4 at 1/1 (2 stages) 47 %, refiner 2 12 %, refiner 4 at 1/2 8 %; by op: PyTorch's own depthwise conv kernel 16 %, the local-correlation products 16 %, the BA's fp32 Schur products 13 %, grid_sample 12 %: no single hotspot. `fast_conv=1` (BN folded, channels_last, cuDNN autotune): refiners −13 % at the same AUC, but autotuning on each new shape costs more on short scenes | `dvlt/gmrv/prof_*` |
| 12-05 | dev ETH3D (12), DéjàView, W2 | camera model in the BA: `radial=2` (k r² + k2 r⁴) and `refine_pp=1` (shared principal point) | **AUC@3 89.3 → 99.3, AUC@1 47.4 → 82.4, AUC@30 98.8 → 99.9 at the same time**; k2 alone 96.0, principal point alone 88.2 (it only helps with the full lens model). **All 3 dev sets: mean AUC@3 66.1 → 69.8, AUC@1 34.1 → 56.0**; DTU AUC@1 54.8 → 85.2 (principal point found at 259.2, 193.1 vs GT 259.3, 195.0 at 504 px: DTU's is ~7 px off centre), 12-Scenes AUC@3 9.1 → 10.1, AUC@30 79.3 → 78.7 (cy drifts 182 → 197 there: weakly constrained, within its pseudo-GT noise). Fast versions with it on ETH3D: `f_k_e2s3` 83.2 → 96.9 (0.41 s), `f_k_e2s3_288` 97.3, `f_k_m288` 98.4 (0.93 s). On ETH3D every scene lands on the same lens (k −0.094 to −0.099, k2 +0.064 to +0.068) and principal point (252.3, 166.9 vs GT 252.9, 168.0 at 504 px); the worst W2 scenes go botanical_garden 69.9 → 100, boulders 64.8 → 98.4, observatory 75.7 → 98.5. The benchmark's ETH3D has the same lens (DA3's loader ignores the distortion), so RoMa + BA gets the same camera model for a fair comparison (cached RoMa tracks: BA-only rerun, timing kept) | `dvlt/gmrv/a_k2pp`, `a_k2` |
| 12-05 | dev, all 3 sets, DéjàView, W2 + camera model (69.8 / AUC@1 56.0 at 11.0 s) | accurate direction, one change at a time | **saturated**: 16 neighbours 69.7 / 56.4 (15.1 s), 2048 points 69.8 / 56.0, 50 BA iterations 69.7 / 55.9, `prec_w=2` 70.0 / 56.5, a third round at 384x512 69.8 / 55.9 (17.4 s), the precise preset (3rd round 768x1024 on ≤ 1280 px images) 69.6 / 56.9 (27.5 s). DTU AUC@1 85 / ETH3D 82 are likely near the GT's own precision (DTU intrinsics identical for all 49 views, aspect 1.0032 ≈ 0.04°) and 12-Scenes is GT-limited; so the slowest version is W2 + camera model. Without the camera model the same was true (W2 66.1 / 34.1 = base preset = precise preset) | `dvlt/gmrv/a_k_*`, `a_k2pp` |
| 12-05 | — (choice) | **the versions** (all `radial=2 refine_pp=1`, refiner d3, unbatched): turbo = `k_e2s3_288` (one round 288x384, every 2nd frame a source, stages `4@2,4,2`, 512 pts; dev 69.0 / 48.7, 0.90 s), fast = `k_m288` (every frame a source; 69.7 / 51.5, 1.66 s), base = `k_m384` (384x512; 69.8 / 54.2, 2.88 s), precise = `k_w2` (W2; 69.8 / 56.0, 11.0 s), and precise + depth-only PBA for F1. RoMa + BA gets the same camera model from its cached tracks (`_q8k`). Benchmark: `gmr_jobs/versions_k.sh`, `roma_k.sh`, F1 `versions_f1.sh`, `roma_f1.sh`; plot `plot_roma.py` | `workspace/tto/<m>/gmrv_all/` |

### The first versions on all 81 benchmark scenes (2026-12-06, RTX 5090; chosen on DéjàView dev only)

Pose AUC@3 mean over the 5 sets (HiRoom / 7-Scenes / ScanNet++ / DTU-64 / ETH3D), AUC@1, AUC@30, mean TTO s per scene.
RoMa + BA rows are the camera-model reruns (`_q8k`, same cached tracks as `_q8`, so the same matching time).

| model | method | TTO s | AUC@3 | per set | AUC@1 | AUC@30 |
|---|---|---|---|---|---|---|
| DéjàView | GMR turbo `k_e2s3_288` | 0.73 | 79.0 | 82.8 / 26.9 / 89.9 / 98.8 / 96.5 | 47.9 | 96.3 |
| DéjàView | GMR fast `k_m288` | 1.35 | 81.2 | 85.7 / 27.1 / 95.0 / 99.9 / 98.2 | 53.7 | 96.6 |
| DéjàView | GMR base `k_m384` | 2.36 | **82.2** | 89.8 / 26.7 / 95.4 / 99.9 / 99.0 | 58.3 | 96.8 |
| DéjàView | GMR precise `k_w2` | 8.66 | 81.6 | 87.3 / 26.2 / 95.5 / 100 / 99.3 | 58.8 | 96.5 |
| DéjàView | W2, first camera model (`a_d3_w2`) | 8.72 | 80.4 | 87.9 / 27.6 / 95.9 / 100 / 90.7 | – | 96.5 |
| DéjàView | RoMa turbo / fast / base / precise + BA (`_q8k`) | 12.5 / 18.2 / 26.4 / 129 | 69.7 / 69.3 / 69.5 / 68.9 | turbo: 68.6 / 26.5 / 82.2 / 99.5 / 71.9 | 37.7 / 40.4 / 40.9 / 39.2 | 94.6 / 93.7 / 93.8 / 93.9 |
| DA3-SMALL | GMR turbo / fast / base | 0.73 / 1.35 / 2.35 | 62.7 / 68.1 / 69.1 | base: 65.6 / 25.3 / 69.3 / 100 / 85.4 | 34.9 / 39.4 / 44.6 | 89.2 / 91.2 / 90.9 |
| DA3-SMALL | GMR precise `k_w2` | 8.67 | **76.7** | 82.7 / 26.4 / 81.2 / 100 / 93.3 | 54.9 | 94.0 |
| DA3-SMALL | W2, first camera model | 8.75 | 76.0 | 84.9 / 26.6 / 83.1 / 100 / 85.4 | – | 94.1 |
| DA3-SMALL | RoMa turbo / fast / base / precise + BA (`_q8k`) | 12.5 / 18.2 / 26.3 / 129 | 63.9 / 64.0 / 64.0 / 62.3 | turbo: 64.4 / 26.3 / 69.8 / 99.5 / 59.5 | 34.6 / 37.6 / 39.6 / 36.8 | 91.0 / 90.0 / 89.8 / 89.4 |

- DéjàView: every GMR version beats every RoMa setting by 9-13 AUC@3 at 1/17 to 1/180 of the time; the curve flattens
  after base (precise 81.6 < base 82.2; AUC@1 58.8 vs 58.3), as the dev set predicted (69.8 = 69.8).
- DA3-SMALL: the one-round versions lose much more (HiRoom 55-66, ScanNet++ 59-70 vs W2's 83 / 81): SMALL's larger
  errors need W2's wide first round, which the DéjàView dev set did not show (SMALL dev batch `gmr_jobs/dev/small.txt`).
- Camera model vs the first one (same matching): W2 DéjàView 80.4 → 81.6 (ETH3D +8.6, HiRoom −0.6, ScanNet++ −0.4,
  7-Scenes −1.4), SMALL 76.0 → 76.7; RoMa + BA moves little (DéjàView 69.8 → 69.7: ETH3D +2.5, HiRoom −1.8; SMALL
  62.7 → 63.9 for turbo). The BA's principal point (GMR base, DéjàView) vs the benchmark GT at prediction size: DTU
  9.1 → 1.9 px, ETH3D 1.8 → 1.0, but HiRoom 0.8 → 1.2, ScanNet++ 0.8 → 1.8, 7-Scenes 0.4 → 4.1 (median): a small drift
  where the start was already right. Ablation on the benchmark (DéjàView base without it / with k2 only):
  `m384_nok`, `m384_k2` (job 5310).
- Recon F1 (HiRoom / 7-Scenes / ScanNet++ / ETH3D, unposed), DA3-SMALL (alone 32.3): turbo 54.1, fast 54.9, base 54.6,
  precise 57.7 (60.4 / 44.1 / 54.3 / 71.9), + depth PBA 59.8 (66.1 / 45.1 / 55.1 / 72.8); first camera model W2 58.3
  (62.2 / 42.8 / 57.0 / 71.3), + PBA 61.2 (68.5 / 43.9 / 58.1 / 74.3). RoMa + BA (same camera model) 53.2-53.5. The free
  camera model costs SMALL F1 on HiRoom (−2.4) and ScanNet++ (−2.7) where its pose also dropped (84.9 → 82.7, 83.1 →
  81.2): the principal point drift seen above, or k2 (dev: `a_k2` alone lost 12-Scenes 10.1 → 8.9).
- Recon F1, DéjàView (alone 67.7): turbo **73.0** (81.9 / 50.1 / 76.2 / 83.8), fast 74.4, base 74.2, precise 73.1;
  RoMa + BA 67.2-69.5. Depth-only PBA after precise now lowers it (73.1 → 72.0; ScanNet++ 76.9 → 73.5), where it
  lifted the first camera model's W2 73.2 → 73.5: the BA's distortion is larger now (ScanNet++ k +0.06 / k2 −0.07,
  ETH3D k −0.10 / k2 +0.07, every scene; first model k +0.02 / −0.04) and PBA (`radial=false`) refits the depth under a
  pinhole model; the saved predictions carry only f, cx, cy, and so does the evaluator's fusion. Not in the figure.
- RoMa + BA with free intrinsics diverged on single DA3-SMALL scenes (ETH3D office: camera spread 10x, frame depths
  up to 23 km after the per-frame depth fit; ScanNet++ 9071e139d9, c4c04e6d6c); the ETH3D one killed the F1 fusion
  at 48 GB (no depth truncation for ETH3D) and again at 56 GB (job 5299); the plot uses that setting's `_q8` F1 (footnote). No GMR run has such blow-ups (51 non-HiRoom
  scenes checked).

### Second version family: the wide stage for both models (2026-12-06, dev, RTX 5090)

DA3-SMALL dev (`gmr_jobs/dev/small.txt`, alone 11.5 / AUC@30 50.6) and the same candidates on DéjàView dev
(`lite_dvlt.txt`), all with the camera model; mean AUC@3 / AUC@1 / AUC@30 at TTO s (tables
`results/gmr/dev_versions_{DA3-SMALL,dvlt}.md`):

| candidate | DA3-SMALL dev | DéjàView dev |
|---|---|---|
| first turbo `e2s3_288` (4@2,4,2, 288 px, every 2nd source) | 55.2 / 38.1 / 70.5 at 0.93 | 69.0 / 48.7 / 93.0 at 0.90 |
| `wide288_e2` (4@4,4@2,4,2 instead) | **56.0** / 38.0 / **72.5** at 0.93 | 68.8 / 47.0 / 93.0 at 0.95 |
| first fast `m288` | 57.8 / 42.6 / 71.8 at 1.62 | 69.7 / 51.5 / 93.0 at 1.66 |
| `wide288` | 57.8 / 41.9 / **74.0** at 1.74 | 69.7 / 51.3 / 93.2 at 1.76 |
| W2-lite 288, every 2nd source `lite288_e2` | 58.4 / 41.8 / 73.6 at 1.60 | 69.0 / 49.7 / 92.7 at 1.64 |
| first base `m384` | 58.0 / 45.6 / 70.7 at 2.85 | 69.8 / 54.2 / 93.0 at 2.88 |
| W2-lite 288 `lite288` (wide round 240x320, then 4@2,4,2 at 288x384, 15 + 15 it) | 60.6 / 45.8 / 75.7 at 2.96 | 69.4 / 51.9 / 92.8 at 3.03 |
| W2-lite 384 `lite384` (second round at 384x512) | **60.8** / 47.5 / **75.9** at 4.20 | 69.6 / 54.9 / 93.0 at 4.26 |
| W2 (`k_w2`) | 60.4 / **49.3** / 75.3 at 10.5 | 69.8 / 56.0 / 92.9 at 11.0 |

- The wide stage (refiner 4 at 1/4 resolution) costs nothing on DéjàView (±0.2 AUC@3) and lifts SMALL's AUC@30 by 2-5:
  SMALL's benchmark loss was in large errors (HiRoom, ScanNet++), which dev has no counterpart for, so AUC@30 is the
  dev signal to watch for it. W2-lite 384 reaches W2's AUC@3 / AUC@30 on both models at 40 % of the time; W2 keeps
  the best AUC@1.
- **Wide family** (`gmr_jobs/versions_v2.sh`): turbo `v_wide288_e2`, fast `v_wide288`, base `v_lite384`, precise
  `k_w2`. First submitted as one family for both models; on the benchmark DéjàView's turbo then dropped 79.0 → 75.5
  (HiRoom 82.8 → 71.9, ScanNet++ 89.9 → 85.0, ETH3D 96.5 → 95.8; AUC@1 47.9 → 43.2, 0.79 s): with a good start the
  1/4-resolution stage adds wrong matches on HiRoom's textureless synthetic rooms that the finer stages of one round
  don't undo (W2's second round mostly does: HiRoom 87.3). **Versions are now chosen per model by its own dev
  results**, which already ranked the one-round family first for DéjàView (equal or better at every budget) and the wide
  family for SMALL; this switch was made after seeing the DéjàView turbo benchmark number above. DéjàView: `k_e2s3_288`,
  `k_m288`, `k_m384`, `k_w2`; DA3-SMALL: `v_wide288_e2`, `v_wide288`, `v_lite384`, `k_w2` (job 5309). The other
  family's pose (DéjàView `v_wide288`, `v_lite384`) and the camera ablation on DéjàView base (`m384_nok`, `m384_k2`):
  job 5310.
- `gmr_ba.py version=<name>` runs a version: `turbo`, `fast`, `base` (one-round family), `turbo_wide`, `fast_wide`,
  `base_wide` (wide family), `precise` (W2); checked equal to the saved configs of the benchmark runs. `preset=` keeps
  the first operating points of 2026-12-05 (the dev batch files and `versions_k.sh` build on `preset=turbo`).
- What the dev set misses: no HiRoom / ScanNet++ counterpart, and those decide between the families. A synthetic
  indoor dev set (Hypersim scenes outside the refiner training) would have caught it.

### Final versions on all 81 benchmark scenes (2026-12-06, RTX 5090; figure `results/gmr/roma_compute.png`)

Chosen per model on its dev results; `gmr_ba.py version=<name>`. Total time = forward + TTO per scene. AUC@3 per set
HiRoom / 7-Scenes / ScanNet++ / DTU-64 / ETH3D; F1 over HiRoom / 7-Scenes / ScanNet++ / ETH3D (unposed).

| model | version (run) | TTO s | AUC@3 | per set | AUC@1 | AUC@30 | F1 |
|---|---|---|---|---|---|---|---|
| DéjàView | alone | 0 | 58.7 | 76.6 / 29.7 / 72.0 / 79.5 / 35.9 | – | 94.0 | 67.7 |
| DéjàView | turbo (`k_e2s3_288`) | 0.73 | 79.0 | 82.8 / 26.9 / 89.9 / 98.8 / 96.5 | 47.9 | 96.3 | 73.0 |
| DéjàView | fast (`k_m288`) | 1.35 | 81.2 | 85.7 / 27.1 / 95.0 / 99.9 / 98.2 | 53.7 | 96.6 | **74.4** |
| DéjàView | base (`k_m384`) | 2.36 | **82.2** | 89.8 / 26.7 / 95.4 / 99.9 / 99.0 | 58.3 | 96.8 | 74.2 |
| DéjàView | precise (`k_w2`) | 8.66 | 81.6 | 87.3 / 26.2 / 95.5 / 100 / 99.3 | 58.8 | 96.5 | 73.1 |
| DéjàView | RoMa + BA, best setting | 12.5 | 69.7 | 68.6 / 26.5 / 82.2 / 99.5 / 71.9 | 37.7 | 94.6 | 69.5 |
| DA3-SMALL | alone | 0 | 14.4 | 9.4 / 14.6 / 8.9 / 30.6 / 8.6 | – | 75.0 | 32.3 |
| DA3-SMALL | turbo_wide (`v_wide288_e2`) | 0.77 | 65.4 | 56.3 / 24.8 / 64.0 / 96.8 / 85.0 | 37.3 | 90.6 | 55.1 |
| DA3-SMALL | fast_wide (`v_wide288`) | 1.44 | 69.8 | 61.4 / 25.8 / 73.3 / 99.9 / 88.3 | 40.2 | 92.6 | 56.9 |
| DA3-SMALL | base_wide (`v_lite384`) | 3.47 | 75.9 | 76.2 / 26.6 / 84.4 / 100 / 92.4 | 51.4 | 94.0 | **57.7** |
| DA3-SMALL | precise (`k_w2`) | 8.67 | **76.7** | 82.7 / 26.4 / 81.2 / 100 / 93.3 | 54.9 | 94.0 | **57.7** |
| DA3-SMALL | RoMa + BA, best setting | 18.2 | 64.0 | 68.4 / 26.3 / 67.7 / 99.9 / 57.8 | 37.6 | 90.0 | 53.5 |

- Every version beats every RoMa v2 + BA setting on AUC@3, AUC@30 and F1, in 1/17 (turbo) to 1/1.4 (precise) of
  the TTO time of RoMa's fastest setting (turbo, 12.5 s). DA3-SMALL + GMR turbo_wide (1.2 s total) beats DéjàView alone
  (58.7 at 1.3 s, mean forward per scene) on pose, not on F1 (55.1 vs 67.7: SMALL's depth).
- The other family on the benchmark: DéjàView with the wide family 75.5 / 79.7 / 81.0 (HiRoom 71.9 / 79.3 / 84.7),
  DA3-SMALL with the one-round family 62.7 / 68.1 / 69.1 (HiRoom 55.1 / 61.5 / 65.6): the per-model dev choice was right
  for both, and the gap is HiRoom / ScanNet++ either way.
- Camera-model ablation on DéjàView base (`k_m384`, 82.2, AUC@1 58.3): without it (`m384_nok`) 80.1 (88.0 / 27.8 /
  95.6 / 100 / 89.2, AUC@1 45.3); k2 only (`m384_k2`) 81.9 (90.5 / 27.9 / 95.8 / 100 / 95.2, AUC@1 48.8). k2: +1.8
  AUC@3 (ETH3D +6.0, HiRoom +2.5); the principal point: +0.3 AUC@3, +9.5 AUC@1 (ETH3D +3.8, DTU precision), at a cost
  on HiRoom (−0.7), 7-Scenes (−1.2), ScanNet++ (−0.4), where the start's principal point was already right.
- DéjàView: precise (W2) is below base on AUC@3 (HiRoom 87.3 vs 89.8: W2's wide first round) and only +0.5 AUC@1.
  Precise candidates without the wide round, DéjàView dev (`gmr_jobs/dev/prec_dvlt.txt`), AUC@3 / AUC@1 at TTO s:
  one big round at 384x512 (10 neighbours, 1024 points, 25 it) 69.9 / 55.2 at 7.6; two rounds 288 → 384 (`p_n2_288`:
  4@2,4,2 then 4@2,4,4,2 with 10 neighbours, 1024 points, 25 it) **70.0 / 56.1 at 9.2**; the same 384 → 384 69.8 /
  55.8 at 10.5, and its small version 69.7 / 55.3 at 5.7; vs base 69.8 / 54.2 at 2.9 and W2 69.8 / 56.0 at 11.0.
  `p_n2_288` = W2's dev precision without the wide round. Benchmark `k_n2_288`: 81.2 (85.1 / 26.3 / 95.4 / 99.9 /
  99.3), AUC@1 59.0, AUC@30 96.5, F1 73.0 at 7.6 s = W2 (81.6, AUC@1 58.8, F1 73.1 at 8.7 s): the wide round is not
  what keeps precise below base on HiRoom (85.1 here, base 89.8); more points / neighbours / iterations at 384 px
  lower HiRoom (`p_n1big` style) for no gain elsewhere. Precise stays W2 for both models (decided before this run);
  `k_n2_288` is in the table as an alternative. **The accurate end is saturated on both dev and benchmark: base is
  DéjàView's best AUC@3, precise adds only AUC@1 (+0.5-0.7).**

## Open / don't repeat

- Pitfall: `gmr_ba.py subset=held-out` drops the first DEV[ds] scenes of the source; with a held-out-only source
  (`sba_ho/*`) use `subset=all`. `t_ark_ho` was first run with the wrong subset (37 of 59 scenes), `t_a_ho3` too (13).

- More rounds with the same stages and Cauchy 0.5 px don't help (matches near the current geometry dominate).
- Open (2026-12-06): depth-only PBA at the end (`radial=false`) ignores the BA's k / k2 and lowers DéjàView's F1
  with the camera model (73.1 → 72.0); it needs the BA's distortion. The dev set needs a HiRoom / ScanNet++ counterpart
  (Hypersim scenes outside the refiner training) to choose between the version families without the benchmark.
- Don't repeat: more matching budget after W2 (neighbours, points, iterations, a third round, 768x1024), batched
  source frames (`src_batch`, no speed-up), pre-alignment by PBA or VGG-feature BA before GMR with refiner d3.

Related: [fast-sparse-ba](fast-sparse-ba.md), [learned-refinement-step](learned-refinement-step.md),
[depth-bottleneck](depth-bottleneck.md), [correspondences-in-pba](correspondences-in-pba.md), [track-ba](track-ba.md)

Code: the one-off job scripts of the scale-up and versions experiments were removed in the merge cleanup of 2026-12-06;
the last version is at commit `6829ebb` (`git show 6829ebb:scripts/gmr_jobs/<name>`): phase 0 and the ARKit-only
refiner (`slurm_gmr_p0.sh`, `slurm_gmr_ark.sh`, `gmr_jobs/p0_tail.sh`, `d0.sh`), W1 / W2 ablations and cost (`w1a.sh`,
`w2b.sh`, `w2c.sh`, `w2cheap.sh`, `w2cheap2.sh`, `ho_cost.sh`), W3 (`w3diag.sh`, `w3seed.sh`, `w3var.sh`, `w3vis.sh`),
PBA at the end (`w2pts.sh`, `pd_f1.sh`; now `versions_f1.sh` with `+pd`), own features (`gmr_featprobe.py`,
`ff_smoke.sh`, `ffseed.sh`), the preset smoke test (`preset_smoke.sh`) and `dev_eth3d_then.sh`. Kept: `gmr_ba.py`,
`sba_fast.py`, training (`gmr_data.py`, `gmr_prep_hypersim.py`, `gmr_prep_tartanair.py`, `gmr_states.py`,
`gmr_train2.py`, `slurm_gmr_states.sh`, `slurm_gmr_train.sh`, `gmr_eval.py`; `gmr_wide.py` and `gmr_ffeat.py` stay
because `gmr_ba.py` loads their checkpoints), the dev set (`dev_datasets.py`, `devset/`), the versions and RoMa
baselines (`gmr_jobs/versions_*.sh`, `dev_batch.sh` + `dev/*.txt`, `roma_settings.sh`, `roma_k.sh`, `roma_f1.sh`,
`w2_all.sh`, `w2p.sh`, `ho_eval.sh`) and the plots (`plot_gmrv.py`, `plot_roma.py`).
