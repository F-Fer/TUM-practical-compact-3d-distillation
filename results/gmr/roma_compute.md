# RoMa v2 + BA settings vs GMR, all 81 pose scenes (RTX 5090)

Total time = feed-forward forward pass + TTO per scene (mean); AUC over 5 sets (HiRoom, 7-Scenes, ScanNet++, DTU-64, ETH3D), recon F1 (unposed) over 4 (no DTU). Per-set AUC@3 in the last columns.

| model | method | setting | total s | TTO s | AUC@3 | AUC@30 | F1 | hiroom | 7scenes | scannetpp | dtu64 | eth3d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA3-SMALL | feed-forward | alone | 0.37 | 0.00 | 14.4 | 75.0 | 32.3 | 9.4 | 14.6 | 8.9 | 30.6 | 8.6 |
| DA3-SMALL | RoMa + BA | turbo | 12.50 | 12.13 | 62.7 | 91.2 | 54.6 | 66.1 | 27.0 | 72.7 | 99.9 | 47.9 |
| DA3-SMALL | RoMa + BA | fast | 18.46 | 18.09 | 64.5 | 90.5 | 53.8 | 68.8 | 27.2 | 73.6 | 100.0 | 53.1 |
| DA3-SMALL | RoMa + BA | base | 26.61 | 26.24 | 64.4 | 90.5 | 54.7 | 70.1 | 26.9 | 71.3 | 100.0 | 53.4 |
| DA3-SMALL | RoMa + BA | precise | 129.54 | 129.17 | 64.0 | 90.1 | 53.8 | 68.3 | 27.0 | 70.0 | 100.0 | 54.5 |
| DA3-SMALL | GMR | W2 | 9.12 | 8.75 | 76.0 | 94.1 | 58.3 | 84.9 | 26.6 | 83.1 | 100.0 | 85.4 |
| DA3-SMALL | GMR | W2 + depth PBA | 9.25 | 8.88 | 76.0 | 94.1 | 61.2 | 84.9 | 26.6 | 83.1 | 100.0 | 85.4 |
| DéjàView | feed-forward | alone | 0.96 | 0.00 | 58.7 | 94.0 | 67.7 | 76.6 | 29.7 | 72.0 | 79.5 | 35.9 |
| DéjàView | RoMa + BA | turbo | 13.55 | 12.59 | 69.8 | 94.6 | 68.4 | 70.4 | 27.6 | 81.7 | 100.0 | 69.4 |
| DéjàView | RoMa + BA | fast | 19.02 | 18.06 | 69.1 | 93.4 | 68.4 | 73.7 | 27.6 | 83.5 | 100.0 | 60.5 |
| DéjàView | RoMa + BA | base | 27.45 | 26.49 | 69.3 | 93.9 | 68.4 | 74.4 | 27.1 | 84.1 | 100.0 | 61.1 |
| DéjàView | RoMa + BA | precise | 130.17 | 129.21 | 68.2 | 93.6 | 67.6 | 73.2 | 27.1 | 83.9 | 100.0 | 57.0 |
| DéjàView | GMR | W2 | 9.68 | 8.72 | 80.4 | 96.5 | 73.2 | 87.9 | 27.6 | 95.9 | 100.0 | 90.7 |
| DéjàView | GMR | W2 + depth PBA | 9.81 | 8.85 | 80.4 | 96.5 | 73.5 | 87.9 | 27.6 | 95.9 | 100.0 | 90.7 |
