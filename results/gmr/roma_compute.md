# RoMa v2 + BA settings vs GMR, all 81 pose scenes (RTX 5090)

"(1 radial)": the BA's first camera model (one radial coefficient, principal point fixed); the others refine k r^2 + k2 r^4 and the shared principal point (radial=2 refine_pp=1).

GMR: the versions chosen per model on its dev results (DéjàView: one round of refiners 4@2, 4, 2; DA3-SMALL: the wide family, refiner 4 at 1/4 resolution first; precise = W2 for both); the other family is listed under its own name.

Total time = the model's forward pass + TTO per scene, mean over the 81 scenes (forward: each scene's time in the benchmark run, mean 1.27 s for DéjàView, 0.44 s for DA3-SMALL). Image loading is excluded for every method: GMR, RoMa + BA, the forward passes and Glob3R are timed after the images are loaded; from COLMAP's and GLUEMAP's wall times the decoding of the scene's images, timed with their readers (scripts/time_image_loading.py), is subtracted per scene: mean 1.33 s (COLMAP's grey reader) and 0.97 s (PIL, GLUEMAP's); GMR's reader (cv2) takes 0.86 s. AUC over 5 sets (HiRoom, 7-Scenes, ScanNet++, DTU-64, ETH3D), recon F1 (unposed) over 4 (no DTU). Per-set AUC@3 in the last columns.

COLMAP 4.2 from scratch (no model): SIFT and exhaustive matching on the GPU, mapping on 16 CPU cores, one shared RADIAL camera per scene, otherwise COLMAP's defaults (principal point fixed; "pp refined": refined in the mappers' BA); time = SIFT + matching + mapping without the image decoding (its reader runs alongside the GPU SIFT, so this is a lower bound).

GLUEMAP (CVPR 2026, global SfM on a feed-forward model; its defaults, SIMPLE_PINHOLE camera, except a RADIAL camera on ETH3D's raw fisheye DSLR images, as for COLMAP; SIMPLE_PINHOLE gave Pi3 15.0 AUC@3 there): with its own backbone Pi3 and with DéjàView / DA3-SMALL in its place (the same start as GMR); time = its whole pipeline per scene (retrieval, Doppelgangers++ pair check, the backbone on local stars + VGGSfM tracking, global SfM, BA) without one decoding of the images (its stages decode them more than once).

Glob3R (NeurIPS 2026; frozen Pi3X + its trained dense matching head, keyframe tracks, rotation averaging, global positioning, BA with one shared SIMPLE_RADIAL camera): its released unordered configuration on every set; time = its whole pipeline per scene without model and image loading; F1 from its per-frame depth (the Pi3X point map's z, rescaled per camera to the final BA, as its dense export).

| model | method | setting | total s | TTO s | AUC@3 | AUC@30 | F1 | hiroom | 7scenes | scannetpp | dtu64 | eth3d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA3-SMALL | feed-forward | alone | 0.44 | 0.00 | 14.4 | 75.0 | 32.3 | 9.4 | 14.6 | 8.9 | 30.6 | 8.6 |
| DA3-SMALL | RoMa + BA (1 radial) | turbo | 12.57 | 12.13 | 62.7 | 91.2 | 54.6 | 66.1 | 27.0 | 72.7 | 99.9 | 47.9 |
| DA3-SMALL | RoMa + BA (1 radial) | fast | 18.53 | 18.09 | 64.5 | 90.5 | 53.8 | 68.8 | 27.2 | 73.6 | 100.0 | 53.1 |
| DA3-SMALL | RoMa + BA (1 radial) | base | 26.68 | 26.24 | 64.4 | 90.5 | 54.7 | 70.1 | 26.9 | 71.3 | 100.0 | 53.4 |
| DA3-SMALL | RoMa + BA (1 radial) | precise | 129.60 | 129.17 | 64.0 | 90.1 | 53.8 | 68.3 | 27.0 | 70.0 | 100.0 | 54.5 |
| DA3-SMALL | RoMa + BA | turbo | 12.90 | 12.46 | 63.9 | 91.0 | 54.6 | 64.4 | 26.3 | 69.8 | 99.5 | 59.5 |
| DA3-SMALL | RoMa + BA | fast | 18.59 | 18.15 | 64.0 | 90.0 | 53.5 | 68.4 | 26.3 | 67.7 | 99.9 | 57.8 |
| DA3-SMALL | RoMa + BA | base | 26.77 | 26.33 | 64.0 | 89.8 | 53.3 | 69.9 | 26.2 | 65.9 | 99.8 | 58.1 |
| DA3-SMALL | RoMa + BA | precise | 129.69 | 129.25 | 62.3 | 89.4 | 53.2 | 67.4 | 26.2 | 62.7 | 99.7 | 55.7 |
| DA3-SMALL | GMR (1 radial) | W2 | 9.19 | 8.75 | 76.0 | 94.1 | 58.3 | 84.9 | 26.6 | 83.1 | 100.0 | 85.4 |
| DA3-SMALL | GMR (1 radial) | W2 + depth PBA | 9.31 | 8.88 | 76.0 | 94.1 | 61.2 | 84.9 | 26.6 | 83.1 | 100.0 | 85.4 |
| DA3-SMALL | GMR (one-round family) | turbo | 1.17 | 0.73 | 62.7 | 89.2 | 54.1 | 55.1 | 24.8 | 59.3 | 96.8 | 77.5 |
| DA3-SMALL | GMR (one-round family) | fast | 1.79 | 1.35 | 68.1 | 91.2 | 54.9 | 61.5 | 25.7 | 69.8 | 99.9 | 83.5 |
| DA3-SMALL | GMR (one-round family) | base | 2.79 | 2.35 | 69.1 | 90.9 | 54.6 | 65.6 | 25.3 | 69.3 | 100.0 | 85.4 |
| DA3-SMALL | GMR | turbo | 1.21 | 0.77 | 65.4 | 90.6 | 55.1 | 56.3 | 24.8 | 64.0 | 96.8 | 85.0 |
| DA3-SMALL | GMR | fast | 1.88 | 1.44 | 69.8 | 92.6 | 56.9 | 61.4 | 25.8 | 73.3 | 99.9 | 88.3 |
| DA3-SMALL | GMR | base | 3.91 | 3.47 | 75.9 | 94.0 | 57.7 | 76.2 | 26.6 | 84.4 | 100.0 | 92.4 |
| DA3-SMALL | GMR | precise | 9.11 | 8.67 | 76.7 | 94.0 | 57.7 | 82.7 | 26.4 | 81.2 | 100.0 | 93.3 |
| DA3-SMALL | GMR | precise + depth PBA | 9.25 | 8.81 | 76.7 | 94.0 | 59.8 | 82.7 | 26.4 | 81.2 | 100.0 | 93.3 |
| DéjàView | feed-forward | alone | 1.27 | 0.00 | 58.7 | 94.0 | 67.7 | 76.6 | 29.7 | 72.0 | 79.5 | 35.9 |
| DéjàView | RoMa + BA (1 radial) | turbo | 13.86 | 12.59 | 69.8 | 94.6 | 68.4 | 70.4 | 27.6 | 81.7 | 100.0 | 69.4 |
| DéjàView | RoMa + BA (1 radial) | fast | 19.33 | 18.06 | 69.1 | 93.4 | 68.4 | 73.7 | 27.6 | 83.5 | 100.0 | 60.5 |
| DéjàView | RoMa + BA (1 radial) | base | 27.77 | 26.49 | 69.3 | 93.9 | 68.4 | 74.4 | 27.1 | 84.1 | 100.0 | 61.1 |
| DéjàView | RoMa + BA (1 radial) | precise | 130.48 | 129.21 | 68.2 | 93.6 | 67.6 | 73.2 | 27.1 | 83.9 | 100.0 | 57.0 |
| DéjàView | RoMa + BA | turbo | 13.72 | 12.45 | 69.7 | 94.6 | 69.5 | 68.6 | 26.5 | 82.2 | 99.5 | 71.9 |
| DéjàView | RoMa + BA | fast | 19.46 | 18.19 | 69.3 | 93.7 | 67.2 | 72.5 | 26.3 | 84.5 | 99.9 | 63.1 |
| DéjàView | RoMa + BA | base | 27.62 | 26.35 | 69.5 | 93.8 | 67.7 | 73.7 | 26.1 | 85.2 | 99.8 | 62.4 |
| DéjàView | RoMa + BA | precise | 130.52 | 129.25 | 68.9 | 93.9 | 68.5 | 74.1 | 26.2 | 84.2 | 99.7 | 60.5 |
| DéjàView | GMR (1 radial) | W2 | 9.99 | 8.72 | 80.4 | 96.5 | 73.2 | 87.9 | 27.6 | 95.9 | 100.0 | 90.7 |
| DéjàView | GMR (1 radial) | W2 + depth PBA | 10.12 | 8.85 | 80.4 | 96.5 | 73.5 | 87.9 | 27.6 | 95.9 | 100.0 | 90.7 |
| DéjàView | GMR (wide family) | turbo | 2.06 | 0.79 | 75.5 | 95.7 | – | 71.9 | 26.8 | 85.0 | 98.0 | 95.8 |
| DéjàView | GMR (wide family) | fast | 2.70 | 1.43 | 79.7 | 96.5 | – | 79.3 | 27.1 | 94.2 | 99.9 | 97.9 |
| DéjàView | GMR (wide family) | base | 4.74 | 3.47 | 81.0 | 96.6 | – | 84.7 | 26.2 | 95.1 | 99.9 | 99.0 |
| DéjàView | GMR | turbo | 2.00 | 0.73 | 79.0 | 96.3 | 73.0 | 82.8 | 26.9 | 89.9 | 98.8 | 96.5 |
| DéjàView | GMR | fast | 2.62 | 1.35 | 81.2 | 96.6 | 74.4 | 85.7 | 27.1 | 95.0 | 99.9 | 98.2 |
| DéjàView | GMR | base | 3.63 | 2.36 | 82.2 | 96.8 | 74.2 | 89.8 | 26.7 | 95.4 | 99.9 | 99.0 |
| DéjàView | GMR | precise | 9.93 | 8.66 | 81.6 | 96.5 | 73.1 | 87.3 | 26.2 | 95.5 | 100.0 | 99.3 |
| DéjàView | GMR | precise + depth PBA | 10.06 | 8.79 | 81.6 | 96.5 | 72.0 | 87.3 | 26.2 | 95.5 | 100.0 | 99.3 |
| DéjàView | GMR (alternative) | precise, no wide round | 8.83 | 7.56 | 81.2 | 96.5 | 73.0 | 85.1 | 26.3 | 95.4 | 99.9 | 99.3 |
| – | COLMAP | incremental | 25.07 | 25.07 | 63.8 | 79.5 | – | 40.7 | 24.0 | 60.6 | 99.9 | 94.0 |
| – | COLMAP | global | 22.20 | 22.20 | 58.7 | 77.7 | – | 41.7 | 27.3 | 45.5 | 100.0 | 79.3 |
| – | COLMAP | incremental, pp refined | 25.89 | 25.89 | 63.6 | 79.2 | – | 40.7 | 23.6 | 59.5 | 97.0 | 97.3 |
| – | COLMAP | global, pp refined | 22.46 | 22.46 | 58.6 | 77.0 | – | 41.5 | 26.3 | 45.9 | 97.5 | 81.9 |
| Pi3 | GLUEMAP |  | 302.15 | 302.15 | 71.5 | 94.7 | – | 70.4 | 25.8 | 75.0 | 99.9 | 86.4 |
| DéjàView | GLUEMAP |  | 291.34 | 291.34 | 73.1 | 94.6 | – | 75.1 | 27.4 | 76.7 | 100.0 | 86.1 |
| DA3-SMALL | GLUEMAP |  | 274.13 | 274.13 | 64.5 | 90.2 | – | 51.1 | 24.4 | 69.1 | 99.9 | 77.6 |
| Pi3X | Glob3R |  | 17.99 | 17.99 | 69.2 | 92.3 | 71.8 | 70.6 | 31.0 | 77.3 | 96.7 | 70.6 |

- DA3-SMALL RoMa + BA turbo: F1 of the `turbo_q8` run (one radial coefficient); the `_q8k` BA diverged on ETH3D office (depths up to 23 km) and its fusion was killed at 56 GB RAM.
- COLMAP incremental: frames registered (%) hiroom 72.2, 7scenes 99.6, scannetpp 80.2, dtu64 100.0, eth3d 98.9; a pair with an unregistered frame counts as a failure.
- COLMAP global: frames registered (%) hiroom 89.0, 7scenes 100.0, scannetpp 99.4, dtu64 100.0, eth3d 99.7; a pair with an unregistered frame counts as a failure.
- COLMAP incremental, pp refined: frames registered (%) hiroom 72.4, 7scenes 99.6, scannetpp 80.2, dtu64 100.0, eth3d 98.9; a pair with an unregistered frame counts as a failure.
- COLMAP global, pp refined: frames registered (%) hiroom 89.0, 7scenes 100.0, scannetpp 99.4, dtu64 100.0, eth3d 99.7; a pair with an unregistered frame counts as a failure.
- GLUEMAP with Pi3 (its default): frames registered (%) hiroom 100.0, 7scenes 100.0, scannetpp 100.0, dtu64 100.0, eth3d 100.0; time = the whole pipeline with the backbone's forward passes, one decoding of the images subtracted.
- GLUEMAP with DéjàView: frames registered (%) hiroom 100.0, 7scenes 100.0, scannetpp 100.0, dtu64 100.0, eth3d 100.0; time = the whole pipeline with the backbone's forward passes, one decoding of the images subtracted.
- GLUEMAP with DA3-SMALL: frames registered (%) hiroom 100.0, 7scenes 100.0, scannetpp 100.0, dtu64 100.0, eth3d 100.0; time = the whole pipeline with the backbone's forward passes, one decoding of the images subtracted.
- Glob3R with Pi3X (its default): frames registered (%) hiroom 100.0, 7scenes 100.0, scannetpp 100.0, dtu64 100.0, eth3d 100.0; time = the whole pipeline without model and image loading.
