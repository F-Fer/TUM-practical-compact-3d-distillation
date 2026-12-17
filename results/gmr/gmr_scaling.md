| model | version | time per scene (s) | AUC@3 | AUC@1 | F1 |
|---|---|---|---|---|---|
| DéjàView | alone | 1.3 | 58.7 | 13.2 | 67.7 |
| DéjàView | turbo | 2.0 | 79.0 | 47.9 | 73.0 |
| DéjàView | fast | 2.6 | 81.2 | 53.7 | 74.6 |
| DéjàView | base | 3.6 | 82.4 | 58.5 | 74.7 |
| DéjàView | precise | 5.6 | 82.2 | 59.8 | 74.6 |
| DA3-SMALL | alone | 0.4 | 14.4 | 0.6 | 32.3 |
| DA3-SMALL | turbo | 1.2 | 65.4 | 37.3 | 55.9 |
| DA3-SMALL | fast | 1.9 | 69.8 | 40.2 | 57.7 |
| DA3-SMALL | base | 4.0 | 75.3 | 50.9 | 60.5 |
| DA3-SMALL | precise | 5.9 | 76.6 | 53.5 | 60.8 |

Time = forward pass + GMR, mean over the 81 scenes (RTX 5090, image loading excluded). AUC over 81 pose scenes, mean of 3 seeds for base / precise; F1 over 4 sets (seed 0).
