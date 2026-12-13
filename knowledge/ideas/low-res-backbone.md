# Solv3R at a lower input resolution + photometric TTO

Status: **rejected** (2026-11-29) · Area: feed-forward compute knob, speed · Owner: Antonin · Updated 2026-11-29

**Answer:** Solv3R only works at its training size (long side 504). At 0.75 of it the start pose collapses (AUC@3 59 → 12 at C = 16) and the photometric TTO makes it worse instead of repairing it; at 0.5 nothing is left. The forward pass gets 2.5-7x cheaper (C = 16: 1.05 → 0.41 → 0.14 s) but the result is unusable. Not tested: other models (DA3 is trained with several resolutions), upscaling above 504.

## Evidence

| date | setting | change | result | source |
|---|---|---|---|---|
| 2026-11-29 | 22 dev scenes (pose), Solv3R, RTX 5090, camera head, one run, TTO = photometric T = 25; `low` = the TTO at the small size with the small images, `up` = the TTO at 504 on the bilinearly upsampled depth / confidence with scaled intrinsics | input scale 1.0 / 0.75 / 0.5 of the model size (multiples of 14), C = 8 and 16 | C = 16, AUC@3 / AUC@30: start 59.3 / 94.6, 11.7 / 75.9, 0.7 / 42.1; after the TTO (`low`) 77.6 / 96.8, **3.4 / 70.4, 0.2 / 35.1**; `up` 3.4 / 71.1, 0.2 / 37.2. C = 8: start 42.8, 11.2, 0.6; `low` 74.4, 3.3, 0.2. Forward (encode + calls) 1.05 / 0.41 / 0.14 s at C = 16, 0.56 / 0.23 / 0.08 s at C = 8; TTO 0.25 s at full size, 0.40 s at the small sizes (the same 25 iterations; the 0.25 s is without image loading). The TTO lowers AUC@30 at 0.75 (75.9 → 70.4), so the start is outside its basin | `results/solv3r/study/res_sweep.jsonl`, `scripts/solv3r_res_sweep.py`, `scripts/slurm_solv3r_res_sweep.sh` (job 4715) |

## Open / don't repeat

- Earlier resolution tests were on the TTO side only (2x, [resolution-and-pyramid](resolution-and-pyramid.md)); this is the first on the feed-forward side.
- A backbone that is trained for several resolutions (DA3: `process_res`) may behave differently; untested.

Related: [solv3r](solv3r.md), [resolution-and-pyramid](resolution-and-pyramid.md), [speed](speed.md)
