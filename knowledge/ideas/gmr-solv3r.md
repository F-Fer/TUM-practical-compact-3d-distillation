# GMR on Solv3R instead of DéjàView: does the start model change GMR?
Status: **answered: no; Solv3R replaces DéjàView as the main model (decision 2026-12-19)** · Area: GMR, start model · Updated 2026-12-20

**Answer:** with the current one-recipe versions (`gmr_ba.py`, 2026-12-13) Solv3R C = 16 + GMR equals DéjàView K = 12 + GMR
on all 81 pose scenes (seed 0): fast / base / precise within ±0.4 AUC@3 and AUC@1, F1 within ±0.3; turbo 1.4 AUC@3 behind
(HiRoom 78.6 vs 82.8, scenes of 10-23 frames; one seed). Solv3R alone: 58.3 AUC@3 / 11.2 AUC@1 / F1 69.4 (DéjàView 58.7 /
13.2 / 67.7). Solv3R's forward pass is 0.24 s slower (1.51 vs 1.27 s per scene), GMR's own time and memory are identical.
So GMR's result doesn't depend on which of the two (same family, Solv3R fine-tuned from DéjàView) gives the start, and the
work continues on Solv3R only (released weights and paper, cheaper keyframe path, see Antonin's `keyframe-localisation`).

## Evidence

| date | setting (model, set, seeds, baseline) | change | result | source |
|---|---|---|---|---|
| 2026-12-19 | Solv3R C = 16 (all views, camera head decode, `solv3r_keyframe.py full_calls=16`), all 81 pose scenes, RTX 5090 | model alone | AUC@3 58.3 (HiRoom 72.3, 7-Scenes 30.6, ScanNet++ 71.9, DTU-64 81.0, ETH3D 35.8), AUC@30 93.8, AUC@1 11.2; F1 69.4 (79.6 / 54.5 / 71.3 / 72.4 on HiRoom / 7-Scenes / ScanNet++ / ETH3D); forward 1.51 s per scene (encode 0.08, 16 calls 1.18, decode 0.25; CUDA-synced, images in memory) | job 6588 / 6589, `scripts/gmr_jobs/solv3r.sh`; `results/pba/runs/solv3r_C16/start/` |
| 2026-12-19 | same start | + photometric TTO T = 25 (`run_tto_pba.py` defaults, same call) | 71.7 AUC@3 / 95.3 AUC@30, F1 71.9 at 0.27 s TTO (1.78 s total): 10 AUC@3 below GMR fast at 1.1 s less | same, `start/solv3r_C16_pba` |
| 2026-12-19 | same start, seed 0; baseline DéjàView `r_turbo` / `r_fast` / `s_dg8` / `r_precise` (seed 0) | GMR versions turbo / fast / base / precise, refiner d3 | AUC@3 / AUC@1 / F1 / total s: **turbo 77.6 / 47.0 / 73.0 / 2.26** (DéjàView 79.0 / 47.9 / 73.0 / 2.04), **fast 81.3 / 54.1 / 74.9 / 2.88** (81.2 / 53.7 / 74.6 / 2.64), **base 82.1 / 58.0 / 74.9 / 3.88** (82.2 / 58.3 / 74.7 / 3.64), **precise 82.2 / 59.9 / 74.6 / 5.85** (82.2 / 59.7 / 74.6 / 5.63); GMR opt_s 0.75 / 1.37 / 2.37 / 4.34 s, peak 4.9-6.7 GiB, as for DéjàView | `workspace/tto/solv3r_C16/gmrv_all/r_*`, `results/pba/runs/solv3r_C16/gmrv_all/` |
| 2026-12-15 | Antonin, his clone (`~/TUM-dvlt`, uncommitted `gmr-bases.md`), the `gmr_ba.py` of before 2026-12-13 (no depth grid) | Solv3R C = 16 + GMR fast / base, LoopMap + GMR | Solv3R 81.3 / 82.1 AUC@3 vs his DéjàView 81.2 / 82.2; LoopMap (2 passes, 384 px, ~1B, noncommercial) 82.4 / 82.7, F1 +3.8 | superseded for Solv3R by the rows above (same start, bit-identical) |

Notes: the start predictions are bit-identical to Antonin's job 6244. The photometric TTO differs on a few scenes, because main's
`run_tto_pba.py` (border-confidence fallback) is newer than the copy he ran. Base / precise of DéjàView in `gmr_scaling.md`
are 3-seed means (82.4 / 82.2); compare the Solv3R seed-0 values with the DéjàView seed-0 runs above.

## Open / don't repeat
- turbo seeds 1 / 2 before quoting turbo on Solv3R (the −1.4 is one seed).
- Fewer calls (C = 8, 1.0 s less forward pass) + GMR: part of the init-quality ablation; would also close the 0.24 s gap.
- The saved predictions (start, `_pba`, the four versions) are the input for the F1 threshold sweep (PhD feedback 2026-12-17). Done 2026-12-21:
  [f1-threshold](f1-threshold.md).
- Don't rerun DéjàView arms for new experiments: Solv3R only.

Related: [guided-match-refinement](guided-match-refinement.md); Antonin's `solv3r`, `keyframe-localisation` (branch `keyframes`) and
`gmr-bases`, `dvlt-keyframes`, `keyframes-gmr`, `loopmap` (uncommitted in his clone as of 2026-12-20).
