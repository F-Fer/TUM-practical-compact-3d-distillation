# Compact Feed-Forward 3D Reconstruction through Distillation and Test-Time Optimization

TUM, Practical Course: Generative AI - Project 07

## Setup

Requirements: an NVIDIA GPU (not on macOS), [uv](https://docs.astral.sh/uv/), and `unzip`. torch comes from one of three dependency groups in `pyproject.toml`: `cu121` (default, torch 2.5.1, driver ≥ 530), `cu128` (torch 2.7.0, needed for the RTX 5090 on the TUM cluster) and `mac`.

```sh
git clone --recurse-submodules git@github.com:F-Fer/TUM-practical-compact-3d-distillation.git
cd TUM-practical-compact-3d-distillation
scripts/setup_env.sh    # submodules + .venv with the torch group of this machine
```

The script picks `mac` on macOS (notebooks on saved predictions, no benchmark runs), `cu128` on the TUM cluster (tum2, RTX 5090) and `cu121` on the local RTX 3070/3080 machines (tum1); pass the group name to override it. It runs `uv sync --no-default-groups --group <group>`; never run a plain `uv sync` on tum2, it installs `cu121` and replaces the torch that works on the 5090. On the cluster also run:

```sh
echo 'export UV_NO_SYNC=1' >> ~/.bashrc         # otherwise `uv run` re-syncs the default cu121 group
ln -s $SCRATCH/workspace workspace              # benchmark data doesn't fit in the home quota
```

On the cluster, run everything as a SLURM job (the login node has no GPU), e.g.

```sh
sbatch --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=06:00:00 --output=$SCRATCH/bench_%j.log \
  --wrap "cd ~/TUM-practical-compact-3d-distillation && .venv/bin/python scripts/run_bench.py depth-anything/DA3-SMALL 'eval.modes=[pose]'"
```

Jobs are limited to 6 hours, so split long benchmarks by dataset or mode.

Third-party code lives in git submodules under `third_party/` and isn't modified; our code is in `scripts/`.

Don't upgrade `open3d` past 0.19.0. In 0.20.0, TSDF fusion produces empty meshes, and the reconstruction metrics silently drop to F1 ≈ 1%.

`pycolmap` is pinned to 3.10.0 because VGGT's bundle adjustment code uses its API, which was removed in 3.12. This breaks DA3's COLMAP export, which the benchmark doesn't use.

## DA3 benchmark

We evaluate pretrained [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) models ([arXiv:2511.10647](https://arxiv.org/abs/2511.10647)) on its benchmark (HiRoom, ETH3D, DTU, 7-Scenes, ScanNet++). This reproduces the paper's Table 2 (pose AUC@3/AUC@30) and Table 3 (reconstruction F1, or Chamfer distance on DTU, without and with ground-truth poses).

### Download the data

```sh
scripts/download_bench.sh                  # all six: hiroom 7scenes dtu64 dtu scannetpp eth3d
scripts/download_bench.sh hiroom dtu64     # or only some
```

The script downloads the Hugging Face dataset [`depth-anything/DA3-BENCH`](https://huggingface.co/datasets/depth-anything/DA3-BENCH) into `workspace/benchmark_dataset/`. All six are about 41 GB to download and 79 GB extracted. Datasets that are already extracted are skipped, so you can rerun it after an interruption.

### Run

```sh
# full benchmark (all datasets, modes pose, recon_unposed, recon_posed)
uv run scripts/run_bench.py depth-anything/DA3-SMALL

# a subset; extra arguments are passed to the DA3 evaluator as OmegaConf overrides
uv run scripts/run_bench.py depth-anything/DA3-SMALL "eval.datasets=[hiroom]" "eval.modes=[pose]"

# re-score stored predictions without running the model
uv run scripts/run_bench.py depth-anything/DA3-SMALL eval.eval_only=true
```

The models we use are `depth-anything/DA3-SMALL`, `depth-anything/DA3-BASE` and `depth-anything/DA3-LARGE-1.1`. They are downloaded from Hugging Face on first use. `run_bench.py` keeps the backbone's intermediate features in CPU memory (`scripts/da3_lowmem.py`, outputs unchanged), so DA3-LARGE-1.1 at 100 frames needs about 5.5 GiB of GPU memory instead of more than 10.

A full run of one model takes several hours, most of it scoring the reconstructions on the CPU. On a remote machine, start it in tmux so it keeps running after you disconnect:

```sh
tmux new -d -s bench "uv run scripts/run_bench.py depth-anything/DA3-SMALL 2>&1 | tee workspace/bench_small.log"
```

To benchmark several models one after another, use `scripts/run_bench_loop.sh`. It runs DA3-SMALL, DA3-BASE and DA3-LARGE-1.1 in turn and then prints the comparison with the paper. If one model fails, it continues with the next. Any arguments are passed to every run as evaluator overrides, and each model logs to `workspace/bench_<model>.log`.

```sh
scripts/run_bench_loop.sh "eval.datasets=[hiroom]"    # quick check of the whole loop
tmux new -d -s bench scripts/run_bench_loop.sh        # full benchmark of all models in the loop
```

### Other models: VGGT, π³, DéjàView

`run_bench.py` also runs three non-DA3 models on the same benchmark, through adapters in `scripts/baselines.py` that write the same `results.npz` files:

| Model id | Model | Params | License | Peak GPU memory at 100 frames |
|---|---|---|---|---|
| `facebook/VGGT-1B` | [VGGT](https://github.com/facebookresearch/vggt) | 1.26B | CC BY-NC 4.0 | 7.1 GiB |
| `yyfz233/Pi3` | [π³](https://github.com/yyfz/Pi3) | 959M | BSD-2 (academic use) | 7.5 GiB |
| `nvidia/dvlt` | [DéjàView](https://github.com/nv-tlabs/dvlt), K = 12 steps | 117M | NVIDIA, non-commercial | 3.9 GiB |

```sh
uv run scripts/run_bench.py nvidia/dvlt "eval.datasets=[hiroom]"
tmux new -d -s bench 'MODELS="nvidia/dvlt yyfz233/Pi3 facebook/VGGT-1B" scripts/run_bench_loop.sh'
```

- Each model gets its own preprocessing (VGGT: width 518; π³: about 255k pixels; DéjàView: longest side 504) and runs in bf16 autocast like DA3.
- The DA3 paper ran VGGT and π³ with DA3's preprocessing instead (longest side 504). `uv run scripts/run_bench.py --da3-preprocess facebook/VGGT-1B ...` does the same and writes to `workspace/evaluation/VGGT-1B_da3pre/`. With it, our pose AUC matches the paper's Table 2 within 0.6 points; with native preprocessing it is off by up to 3. We use it to check our adapters, not for our own comparisons.
- None of them takes camera poses as input. In "recon with GT pose" their depth maps are fused with the GT cameras, as for the baselines in the DA3 paper.
- To fit 100 frames into 10 GB, VGGT and π³ run their transformer weights in bf16 instead of fp32 (the heads stay fp32). On 24 frames this changes depth by about 0.1% on average and the extrinsics by at most 1e-3. VGGT also keeps its 4 intermediate layers in CPU memory (`scripts/vggt_lowmem.py`, outputs unchanged), and DéjàView decodes 8 frames at a time instead of 128 (outputs unchanged). VGGT and π³ don't fit at 100 frames on the 8 GB RTX 3070.
- π³ predicts no intrinsics; they are fitted to its local point map (principal point at the image center).
- DéjàView isn't installed as a package (its pins require numpy 2, DA3 requires numpy < 2); `baselines.py` imports it from `third_party/dvlt/src`.

`compare_paper.py` compares VGGT and π³ with their rows in the DA3 paper's Tables 2 and 3. DéjàView isn't in those tables, so only our numbers are shown.

To check on a tmux run, use `tmux attach -t bench` and detach with Ctrl-b d, or follow a log with `tail -f workspace/bench_DA3-BASE.log`.

### What is saved where

Each run writes to `workspace/evaluation/<model>/` (add `workspace.work_dir=<dir>` to choose another folder). `workspace/` is gitignored and exists only on the machine that ran the benchmark (for our runs: tum1). The predictions take about 16 GB per model.

| Path in `workspace/evaluation/<model>/` | Content |
|---|---|
| `model_results/<dataset>/<scene>/{unposed,posed}/exports/mini_npz/results.npz` | the model's output for one scene: `depth` and `conf` (`[N, H, W]`), `extrinsics` (`[N, 3, 4]`, world-to-camera) and `intrinsics` (`[N, 3, 3]`), all float32, N frames. `unposed` is the run without GT cameras, `posed` the one with. A TTO method can overwrite these files and rescore them with `eval.eval_only=true` |
| `model_results/.../exports/gt_meta.npz` | the ground-truth cameras (`extrinsics` `[N, 4, 4]`, `intrinsics`) and the paths of the N input images |
| `model_results/.../exports/fuse/pcd.ply` | the TSDF-fused point cloud that the recon metrics score (~27 MB per scene) |
| `metric_results/<dataset>_<mode>.json` | metrics per scene and their `mean`. Pose: `auc03`, `auc05`, `auc15`, `auc30`. Recon: `acc`, `comp`, `overall` (distances), `precision`, `recall`, `fscore` |
| `timings.jsonl` | one line per forward pass: scene, posed or not, number of frames, input size, forward time, peak GPU memory. After a rerun, keep only the latest line per scene (we keep the full history in `timings.all.jsonl`) |
| `runs.jsonl` | one line per finished `run_bench.py` call: host, GPU, versions, overrides, wall time. Runs that crashed have no line |

The console logs are `workspace/bench_<model>*.log`. The benchmark data itself is in `workspace/benchmark_dataset/` (see "Download the data").

`compare_paper.py --save` writes `results/da3_bench/<model>/`: the metric JSONs, `timings.jsonl`, `runs.jsonl` and `comparison.md` (our numbers next to the paper's). Only `comparison.md` is committed; the JSON/JSONL files stay on the machine that ran the benchmark (gitignored since 2026-11-10, earlier versions are in the git history). The predictions and point clouds are too large and aren't committed. To get them on another machine, rerun the benchmark.

### Compare with the paper

```sh
uv run scripts/compare_paper.py            # print ours vs. paper for every run in workspace/evaluation/
uv run scripts/compare_paper.py --save     # also copy metrics, timings and comparison.md to results/da3_bench/<model>/
```

Commit the `comparison.md` files; they are our record of the baseline numbers.

### Visualize reconstructions

`scripts/visualize.py` renders the saved predictions of one scene for several models. It needs a finished benchmark run of each model (`workspace/evaluation/<model>/`), but no GPU and no model inference. It supports HiRoom and DTU.

```sh
# input views, GT, and DA3-SMALL / DA3-LARGE-1.1 in image colours and coloured by error
uv run scripts/visualize.py hiroom 20241230/828770/cam_sampled_06 --models DA3-SMALL DA3-LARGE-1.1 --color both
# all six models (default), coloured by error
uv run scripts/visualize.py dtu scan24 --color error
```

It writes two PNGs to `results/figures/`.

| Option | Meaning |
|---|---|
| `--models` | run directory names in `workspace/evaluation/` (default: `DA3-SMALL DA3-BASE DA3-LARGE-1.1 VGGT-1B Pi3 dvlt`) |
| `--color rgb` | image colours (DTU clouds have none and are coloured by height) |
| `--color error` | each point coloured by the distance to the nearest GT point: grey is correct, red is ≥ 10 cm (HiRoom) or ≥ 5 mm (DTU) |
| `--color both` | one column per model: image colours above, error below; the first column is the input views above the GT |
| `--mode posed` | the clouds fused with the GT cameras instead of the predicted ones (default `unposed`) |
| `--elev`, `--dist` | viewpoint: elevation in degrees (default 35) and distance factor (default 1) |
| `--point-size` | rendered point size in pixels (default 2) |

### What the benchmark measures

Each scene is evaluated in three modes:

- **Pose** (paper Table 2): the model gets only the images and predicts a camera per frame. After alignment to the ground truth, the relative pose errors between frames are scored as AUC@3° (strict) and AUC@30° (loose), in %.
- **Recon without GT pose** (Table 3): the predicted depth maps and cameras are fused into a mesh (TSDF fusion) and compared with the ground-truth scan. The score is the F1 score in % (precision: are the predicted points close to the true surface; recall: is the true surface covered). DTU reports the Chamfer distance in mm instead (lower is better). This tests depth and cameras together.
- **Recon with GT pose** (Table 3): the same, but the ground-truth cameras are given to the model as input and used for fusion, so it mostly tests the depth maps.

| Dataset | What it is | Scenes, frames per scene | Modes |
|---|---|---|---|
| HiRoom | high-resolution indoor rooms | 30, 10–23 | all three |
| ETH3D | high-resolution multi-view stereo (DSLR, indoor and outdoor, laser-scanned ground truth) | 11, 14–76 | all three |
| DTU | small objects in a lab, robot-arm camera, structured-light scans | DTU-64: 13 scenes for pose; DTU-49: 22 × 49 views for recon | pose / recon |
| 7-Scenes | Microsoft's Kinect RGB-D indoor scenes, made for camera relocalization | 7, 100 | all three |
| ScanNet++ | high-quality indoor scans (laser scanner, DSLR, iPhone), recalibrated by the DA3 authors | 20, 100 | all three |

At most 100 frames per scene are used. One model is 206 forward passes (103 scenes, each without and with GT pose).

### Our results

We ran the full benchmark for DA3-SMALL, DA3-BASE and DA3-LARGE-1.1 (October 2026, RTX 3080). Per-dataset numbers next to the paper's are in `results/da3_bench/<model>/comparison.md`. Most metrics are within ±1.5 points (pose) and ±3 F1 (recon) of the paper, and larger models are better: LARGE-1.1 > BASE > SMALL on every dataset and mode, except 7-Scenes recon with GT pose, where BASE (49.8 F1) beats LARGE-1.1 (48.2). The larger differences are:

- **ScanNet++ pose is lower for all three models**: SMALL AUC@30 −3.6, BASE AUC@3 −4.9 and AUC@30 −2.6, LARGE-1.1 AUC@3 −3.6. Because all sizes are affected, this probably comes from the data or the evaluation, not from one checkpoint. Not investigated yet.
- **LARGE-1.1 differs in both directions**: DTU pose AUC@3 +7.7, ETH3D pose AUC@3 +2.6, 7-Scenes recon without GT pose −5.9 F1.
- Smaller ones inside the tolerance, e.g. BASE HiRoom recon without GT pose −2.5 F1 and SMALL ETH3D recon without GT pose −2.6 F1.

### Why our numbers don't match the paper exactly

- **The released code and data aren't exactly what the paper used.** The DA3 repo's own expected DA3-GIANT results (`docs/BENCHMARK.md` in the submodule) already differ from the paper by up to about 3 F1, so even the authors' setup doesn't reproduce the paper exactly. The ScanNet++ data, for example, was recalibrated.
- **Checkpoints:** the `-1.1` checkpoints were retrained after a training bug fix, and the paper's LARGE numbers come from the deprecated `DA3-LARGE`. On DTU-64 pose, `DA3-LARGE` gives AUC@3 70.16 against the paper's 70.20 (LARGE-1.1: 77.89), which explains the largest LARGE-1.1 deviation. We didn't rerun the other datasets with `DA3-LARGE` in full.
- **Hardware and library versions:** inference runs in bf16, and a different GPU or different CUDA/cuDNN kernels change the depth maps slightly. The RANSAC alignment and TSDF fusion can amplify such small changes into visible metric differences, especially AUC@3 and F1 on scenes where the result is borderline.

Our own changes don't cause the differences. The pipeline is deterministic on our machine (repeated forward passes are bit-identical), the evaluation uses fixed seeds (42), and our patches (parallel KDTree queries, one fusion worker, `scripts/da3_lowmem.py`) were checked to give identical outputs.

## Test-time optimization (TTO)

What has been tried, what worked and how well: [`knowledge/README.md`](knowledge/README.md) (one file per idea, the current best results and the open questions; `knowledge/runs.csv` indexes every scored run).

We refine the saved DA3 predictions (cameras and depth) without training and score them with the benchmark's metrics on a dev subset of 22 scenes (HiRoom 10, 7-Scenes 2, ScanNet++ 3, DTU-64 4, ETH3D 3), one seed. A method reads `workspace/evaluation/<model>/` and writes a run directory in the same layout; `scripts/eval_tto.py` and `scripts/eval_recon_aligned.py` score it, `scripts/compare_tto.py` and `scripts/tracks_table.py` tabulate runs.

Since 2026-12-05 all 81 benchmark pose scenes are the test set, and decisions are made on a development set outside the benchmark: 8 DTU scans, the 12 ETH3D high-res test scenes and one scan of each 12-Scenes room (`scripts/dev_datasets.py`, registered by `run_bench.py` as `dev_dtu`, `dev_eth3d`, `dev_12scenes`; download `scripts/devset/download.sh`; details in [`knowledge/evaluation.md`](knowledge/evaluation.md)).

- **Photometric BA** (`scripts/run_tto_pba.py`, reports in `results/pba/`): poses, one shared focal length, a coarse depth grid and a radial lens coefficient optimised on grey-image (default) or VGG-feature (`features=vgg`) consistency between frames, Adam on blurred images then Levenberg-Marquardt; `subset=dev` runs the dev scenes.
- **Track-based BA** (`scripts/run_tto_ba.py`): RoMa v2 or VGGSfM tracks, then pycolmap BA with a Cauchy loss. Configurations are named in `scripts/tto_configs.sh`; `camera=radial` models lens distortion (needed on ETH3D) and `depth_fit=grid` refits the depth to the BA points. Using the BA's cameras, a depth-only polish (`run_tto_pba.py init_from=<run> poses=false focal=none`) refines only the depth.
- **Geometry-guided match refinement (GMR)** (`scripts/gmr_ba.py`, [knowledge](knowledge/ideas/guided-match-refinement.md)): the feed-forward depth and cameras give the warp between every covisible pair, RoMa v2's convolutional refiners (the 1/4 refiner fine-tuned on feed-forward errors, Hypersim + TartanAir, `scripts/gmr_train2.py`) correct it, and a GPU Levenberg-Marquardt BA with free points (`scripts/sba_fast.py`; shared focal, k r² + k2 r⁴, shared principal point) solves the cameras. `version=turbo|fast|base` (one round) and `turbo_wide|fast_wide|base_wide` (a 1/4-resolution stage first, for the less accurate DA3-SMALL) and `precise` (two rounds, W2) are the operating points of the time-vs-performance plot `results/gmr/roma_compute.png`.
- **Baselines from scratch / with global SfM** (knowledge: [COLMAP](knowledge/ideas/colmap-baseline.md), [GLUEMAP](knowledge/ideas/gluemap-baseline.md), [Glob3R](knowledge/ideas/glob3r-baseline.md)): COLMAP 4.2 (`scripts/colmap_sfm.py`, GPU SIFT, exhaustive matching, incremental and global mapper), GLUEMAP (`scripts/gluemap_run.py`, its Pi3 or our models as the backbone) and Glob3R (`scripts/glob3r_run.py`, its released unordered preset), each in its own environment (`.venv-colmap-cuda`, `scripts/setup_gluemap.sh`, `scripts/setup_glob3r.sh`; the last two need `git submodule update --init --recursive third_party/gluemap third_party/Glob3R`). `scripts/colmap_score.py` scores all three with the evaluator's pose errors; a pair with an unregistered frame counts as a failure.
- **BA iterations** (own solver, `scripts/ba_lm.py` with `run_tto_ba_iterations.py`, `run_tto_ba_truncated.py`, `ba_iteration_curves.py`): pycolmap can't cap the iterations or expose them, so we re-solve the dumped BA problem with the same objective, optionally with a prior on DA3's poses.

```sh
scripts/run_tto_dev.sh DA3-SMALL              # dev-subset runs (Slurm: scripts/slurm_dev_tto.sh)
sbatch scripts/slurm_time_tracks.sh DA3-SMALL # best track configs, timed on the RTX 5090 (submit from the repo root)
sbatch scripts/slurm_time_vggsfm.sh DA3-SMALL # VGGSfM + BA, timed on the RTX 5090
# GMR from DéjàView's saved predictions, all 81 pose scenes (save=1: predictions in the evaluator's layout, for recon F1)
.venv/bin/python scripts/gmr_ba.py workspace/evaluation/dvlt workspace/tto/dvlt/gmr_base version=base subset=all save=1
bash scripts/gmr_jobs/versions_k.sh dvlt      # the four DéjàView versions + recon F1 (Slurm line in the script header)
bash scripts/gmr_jobs/versions_v2.sh DA3-SMALL
# baselines on all 81 pose scenes (resumable per scene; Slurm logs in $SCRATCH/jobs/<name>/)
sbatch scripts/slurm_colmap.sh hiroom,7scenes,scannetpp,dtu64,eth3d
sbatch scripts/slurm_gluemap.sh hiroom,7scenes,scannetpp,dtu64,eth3d [model=dvlt]
sbatch scripts/slurm_glob3r.sh default hiroom,7scenes,scannetpp,dtu64,eth3d
.venv/bin/python scripts/plot_roma.py           # results/gmr/roma_compute.{png,md}
```

### Results

Pose AUC@3 (mean over the five datasets) / raw recon F1 (HiRoom, 7-Scenes, ScanNet++):

| Model | DA3 alone | photometric polish | tracks + radial BA + depth-only polish | tracks + radial BA + full polish |
|---|---|---|---|---|
| SMALL | 16.2 / 31.2 | 29.9 / 47.5 | **54.1** / 46.6 | 46.6 / **53.5** |
| BASE | 27.1 / 45.2 | 43.2 / **60.6** | **54.3** / 48.5 | 49.6 / 59.3 |
| LARGE-1.1 | 48.8 / 65.7 | 58.4 / 70.7 | 57.4 / 62.2 | 55.2 / 70.2 |

- Track-based BA mainly helps the small models' poses; for LARGE-1.1 the photometric polish alone is as good at about 1/20 of the cost.
- Per scene on the RTX 5090: RoMa tracks + radial BA about 37 s, polish about 1 s, VGGSfM + BA 92-110 s.
- Every pycolmap BA stops at COLMAP's limit of 100 iterations ("No convergence"). SMALL reaches 95 % of its AUC@3 gain after about 10 iterations. LARGE-1.1 gains most within 2-3 iterations and then often drifts back; a prior on DA3's poses (weight 100, 25 iterations) gives the best LARGE-1.1 poses (61.0). Plots are generated into `results/figures/` (gitignored).

GMR on all 81 pose scenes (RTX 5090, AUC@3 mean over the five datasets / recon F1 over four, at TTO seconds per scene; versions chosen on a separate development set, `results/gmr/roma_compute.md`):

| Model | alone | GMR turbo | GMR fast | GMR base | GMR precise | RoMa v2 + BA, best setting |
|---|---|---|---|---|---|---|
| DéjàView | 58.7 / 67.7 | 79.0 / 73.0 at 0.7 s | 81.2 / **74.4** at 1.4 s | **82.2** / 74.2 at 2.4 s | 81.6 / 73.1 at 8.7 s | 69.7 / 69.5 at 12.5 s |
| DA3-SMALL | 14.4 / 32.3 | 65.4 / 55.1 at 0.8 s | 69.8 / 56.9 at 1.4 s | 75.9 / **57.7** at 3.5 s | **76.7** / **57.7** at 8.7 s | 64.0 / 53.5 at 18.2 s |

Against the SfM baselines (all 81 pose scenes, RTX 5090, total time per scene = forward pass + optimisation, image loading excluded for every method; same frames, GT and scorer for all; `results/gmr/roma_compute.md`, fairness check in [`knowledge/evaluation.md`](knowledge/evaluation.md)):

| Method | AUC@3 | AUC@30 | recon F1 | s per scene |
|---|---|---|---|---|
| COLMAP incremental / global | 63.8 / 58.7 | 79.5 / 77.7 | – | 25.1 / 22.2 |
| RoMa v2 + BA from DéjàView (turbo) | 69.7 | 94.6 | 69.5 | 13.7 |
| Glob3R (its Pi3X) | 69.2 | 92.3 | 71.8 | 18.0 |
| GLUEMAP with its Pi3 / with DéjàView | 71.5 / 73.1 | 94.7 / 94.6 | – | 302 / 291 |
| GMR from DéjàView, turbo / fast / base | 79.0 / 81.2 / **82.2** | 96.3 / 96.6 / **96.8** | 73.0 / **74.4** / 74.2 | 2.0 / 2.6 / 3.6 |

## References

- **VGGT: Visual Geometry Grounded Transformer** (Wang et al., CVPR 2025): [arXiv:2503.11651](https://arxiv.org/abs/2503.11651), [code](https://github.com/facebookresearch/vggt)
- **DéjàView: Looping Transformers for Multi-View 3D Reconstruction** (NVIDIA): [arXiv:2605.30215](https://arxiv.org/abs/2605.30215)
- **Course kickoff slides** ("Generative AI: From Diffusion to World Models", WS 2026/27): available from the course page

### Distillation
- **OTT3R: Multi-View 3D Reconstruction and Fast Dataset Generation at 1% Compute** (Leblanc et al., 2026): [arXiv:2609.36374](https://arxiv.org/abs/2609.36374)
- **Multi-View 3D Reconstruction using Knowledge Distillation** (Dutt et al., 2026): [arXiv:2412.02039](https://arxiv.org/abs/2412.02039)
- **A survey on knowledge distillation: Recent advancements** (Moslemi et al., 2024): [doi.org/10.1016/j.mlwa.2024.100605](https://doi.org/10.1016/j.mlwa.2024.100605)

### Test-Time Optimization
- **BA-T** (2026): [arXiv:2606.03287](https://arxiv.org/abs/2606.03287), a trained two-view latent BA layer; we used its idea of a cross-view correspondence term, not the model
- **RoMa v2** (dense matcher used for the tracks): [arXiv:2511.15706](https://arxiv.org/abs/2511.15706)
- **Test3R** (Yuan et al., 2025): [arXiv:2506.13750](https://arxiv.org/abs/2506.13750)

### Datasets

### Metrics

