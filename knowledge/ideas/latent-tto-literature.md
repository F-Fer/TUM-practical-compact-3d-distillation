# Literature: latent / interleaved TTO for feed-forward and looped 3D models

Status: **reviewed** (2026-11-21; read by a web-reading subagent, how much of each paper was read is in the table; nothing was checked against our own code except where marked) ·
Area: TTO, looped models · Owner: Antonin · Updated 2026-11-21

**Answer:** no paper optimises the latent state of a feed-forward / looped 3D model with a photometric loss, and none compares optimising latents, outputs and weights.
What exists is (a) test-time adaptation of *weights* (LoRA on the decoder / attention) with self-supervised consistency losses, (b) test-time-trained fast weights inside the
architecture, (c) TTO inside a recurrent network that was *trained with* the optimiser in the loop (DROID-SLAM, BA-Net, DeepSFM), and (d) amortised or gated latent corrections
in LLM / recurrent-3D work. Solv3R is trained to *recover* from perturbed states (Gaussian noise, views reset to z0), so a correction written into the state is healed by design;
only a correction that changes the fixed point (x0, or the operator's weights) can persist. That matches what we measured ([solv3r](solv3r.md)).

## What the papers say

| paper | what is optimised / corrected | signal | cost | read | relevance to us |
|---|---|---|---|---|---|
| [Solv3R](https://arxiv.org/abs/2611.02857) (2611.02857) | nothing at test time; z' = T(z; z0), z0 re-injected at every call, learned constant gates, state rescaled to fixed RMS | training: perturb the state (noise, reset views to z0) before 8 differentiable calls | 13-32 calls to converge (mean 17.5) | abstract, Sec 1-4, App C.2-C.5 verbatim; Sec 5 and App A-B only as a summary | explains the healing of state write-backs; Sec 4 "Stability and correction" is an external-modification experiment (noise or reset at call 8, recovers) |
| [TCO: learning 3D reconstruction with priors in test time](https://arxiv.org/abs/2604.03878) (2604.03878) | LoRA (rank 4) on the shared decoder's qkv + FFN, heads frozen | photometric (2DGS rendering) + penalties on given pose / intrinsics / depth | 40 Adam steps, about 124x the forward time on VGGT (10 views) | first ~39k characters verbatim | closest to a weights arm; tuning only the heads is worse (ETH3D Acc 0.158 / 0.162 vs 0.114 decoder only); optimising the 2DGS outputs with VGGT frozen is much worse (0.895). Reports Acc / Comp / NC and ATE, no pose AUC, F1 or Chamfer |
| [Self-Geometry](https://arxiv.org/abs/2608.10708) (2608.10708) | LoRA on the attention QKV (+0.7 to +3.4 % parameters) of VGGT, π3, DA3 (S/B/L/G) | LightGlue pseudo-correspondences, reprojection + Sampson epipolar loss, gradient disentanglement | 50 AdamW steps; ETH3D per scene 0.49 min (DA3-S) to 3.29 min (VGGT) | first ~39k characters; supplement not read | needs correspondences (our setting avoids them); ETH3D AUC@3 VGGT 0.20 → 0.27, DA3-B HiRoom F1 0.23 → 0.43 |
| [VGG-T³](https://arxiv.org/abs/2602.23361) (2602.23361) | fast-weight MLPs replacing global attention, trained per input by a token-reconstruction loss | no geometry loss | 1-2 inner steps; 1k images in 58 s | first ~39k characters | architecture change, not a refinement of a given prediction; worse than VGGT in accuracy |
| [TTT3R](https://arxiv.org/abs/2509.26645) (2509.26645) | CUT3R's memory state as a fast weight: S ← S − β ⊙ ∇ℓ, per-token rate β from alignment confidence | state / observation alignment, no loss on geometry | training-free, 20 FPS | first ~39k characters; equations from a summary | a gated step on the state is the cheap way to correct a recurrent state; periodic reset still helps; "mitigates but does not resolve" forgetting |
| [Test3R](https://arxiv.org/abs/2506.13750) (2506.13750) | visual prompts of DUSt3R | cross-pair consistency of the pointmaps | per triplet | not re-read | already in our related work |
| [Amortized Latent Steering](https://arxiv.org/abs/2509.18116) (2509.18116) | one global vector (mean hidden state of correct minus incorrect generations), added when cos < τ | answer correctness on a calibration set | no backward passes | HTML page | the idea behind an amortised write-back; the evidence is thin (single runs, the α = 0 control is inconsistent with the baseline) |
| [Inner-loop inference](https://arxiv.org/abs/2602.14759) (2602.14759) | re-apply a block range R times, average the loop states (uniform works best) | none | training-free | HTML page | naive looping degrades; averaging the looped states stabilises it |
| [LTPO](https://arxiv.org/abs/2510.04182), [ReLAT](https://arxiv.org/abs/2606.06252) | latent thought vectors optimised at test time; a reconstruction signal closes the loop on a latent state | task reward / reconstruction | per query | search snippets only | LLM analogues of latent TTO |
| [DROID-SLAM](https://arxiv.org/abs/2108.10869), [BA-Net](https://arxiv.org/abs/1806.04807), [DeepSFM](https://arxiv.org/abs/1912.09697) | a recurrent update operator with a differentiable dense-BA / Gauss-Newton layer inside the loop, trained end to end | flow / feature-metric residuals | BA-Net fixes 5 iterations and predicts the LM damping | abstracts and secondary notes; no ablation checked | the optimiser in the loop is part of *training*; Solv3R was not trained with one, which is the likely reason an externally corrected state is not carried on. [Gurumurthy et al. CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Gurumurthy_From_Variance_to_Veracity_Unbundling_and_Mitigating_Gradient_Variance_in_CVPR_2024_paper.pdf) analyse why these layers train slowly |
| [DeepBA](https://arxiv.org/abs/2611.18256) (2611.18256) | a GNN on pairwise matches, 100 unrolled iterations, cold start | reprojection residuals | 3 s solve + matcher | the HTML page through a summariser, not the full text | cold start only, needs a matcher (eLoFTR); code not released as of 2026-11-21 |

Related 2026 work on recurrent 3D test-time training that I only saw as snippets: [Info3R](https://arxiv.org/abs/2609.21938), [ReCal3R](https://arxiv.org/abs/2607.05356).

## Gaps this leaves for us

- Latent vs output vs weights under one loss and one model: measured here (last evidence row); TCO's ablations compare weights vs heads vs 2DGS outputs only. Caveat: dev HiRoom only, one seed, Adam for the weight and latent arms.
- A persistent write-back (x0) next to the state write-back: measured in [solv3r](solv3r.md).
- Training with the optimiser in the loop (DROID-style) for a looped model: not done by anyone for DéjàView / Solv3R; it would need training data and compute we don't have.

## Evidence

| date | setting | change | result | source |
|---|---|---|---|---|
| 2026-11-21 | fixed-point acceleration of the Solv3R calls, 17 of 22 pose dev scenes (HiRoom 10, DTU-64 4, ETH3D 3; the 5 hundred-frame scenes ran out of memory), camera head AUC@3 after k calls | over-relaxation w = 1.2 / 1.5, Anderson m = 3 / 5 against plain | k = 8: plain 44.9, relax1.2 34.9, relax1.5 4.2, Anderson 44.1 / 44.0; k = 16: 60.0, 53.0, 15.8, 59.8 / 59.8 (AUC@30 k = 16: 94.7 / 93.1 / 82.7 / 95.0 / 94.8). The calls are a switch-on (AUC@3 0.4 → 10 → 33 → 45 at k = 2 / 4 / 6 / 8), not a geometric convergence: extrapolation gains nothing | `results/solv3r/study/accel.jsonl`, `scripts/solv3r_accel.py` |
| 2026-11-21 | the missing comparison, one model (Solv3R C = 8), one loss (feature-metric VGG), 10 HiRoom dev scenes, AUC@3 from 45.5 | what is optimised | state z (Adam / Gauss-Newton-CG) 47-54; explicit poses + focal + depth grid, Adam only 55-58; LoRA on the solver block 47-55; the output-space TTO (LM, depth grid, occlusion test, depth prior) 74.1 | the parametrisation does not decide it on pose; the loss ingredients and the LM solver do. F1 (HiRoom, same protocol): start 49.5, state Adam 57.2, LoRA 58.8, TTO 79.4, so the latent arms do gain in recon while the poses stay far from the TTO. Details: [solv3r](solv3r.md) | `results/solv3r/study/` |

Related: [solv3r](solv3r.md), [track-ba](track-ba.md), [dejaview-steps](dejaview-steps.md), [feature-metric-vgg](feature-metric-vgg.md)
