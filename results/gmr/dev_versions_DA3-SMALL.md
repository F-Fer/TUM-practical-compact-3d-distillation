# GMR versions on the dev set (DA3-SMALL; dev_dtu 8, dev_12scenes 12, dev_eth3d 12 scenes)

TTO s per scene (a run from a pre-alignment includes its time); AUC@3 / AUC@1 / AUC@30 means over the 3 dev sets; per-set AUC@3 and AUC@1 for DTU (AUC@3 saturates there).

| run | from | TTO s | AUC@3 | AUC@1 | AUC@30 | DTU @3 | DTU @1 | 12-Scenes @3 | ETH3D @3 | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|
| s_e2s3_288 |  | 0.93 | 55.2 | 38.1 | 70.5 | 97.8 | 71.2 | 4.7 | 63.3 | 4.9 |
| s_wide288_e2 |  | 0.93 | 56.0 | 38.0 | 72.5 | 97.4 | 68.2 | 6.1 | 64.6 | 4.9 |
| s_lite288_e2 |  | 1.60 | 58.4 | 41.8 | 73.6 | 99.7 | 74.5 | 6.1 | 69.2 | 4.9 |
| s_m288 |  | 1.62 | 57.8 | 42.6 | 71.8 | 100.0 | 78.2 | 5.0 | 68.3 | 4.9 |
| s_wide288 |  | 1.74 | 57.8 | 41.9 | 74.0 | 99.9 | 74.7 | 5.5 | 68.1 | 4.9 |
| s_m384 |  | 2.85 | 58.0 | 45.6 | 70.7 | 100.0 | 83.2 | 4.9 | 69.2 | 6.4 |
| s_lite288 |  | 2.96 | 60.6 | 45.8 | 75.7 | 100.0 | 79.6 | 6.5 | 75.2 | 4.9 |
| s_lite384 |  | 4.20 | 60.8 | 47.5 | 75.9 | 100.0 | 82.6 | 6.2 | 76.3 | 6.5 |
| s_w2 |  | 10.49 | 60.4 | 49.3 | 75.3 | 100.0 | 85.9 | 6.2 | 75.0 | 9.1 |

Feed-forward start: AUC@3 11.5 (DTU 26.5, 12-Scenes 1.0, ETH3D 7.0).
