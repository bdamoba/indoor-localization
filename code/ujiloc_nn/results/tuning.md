| Setting | Class error | Floor error | Mean position error | Median | Best epoch |
|---|---|---|---|---|---|
| base (DEFAULTS) | 1.86% | 1.86% | 9.59 m | 7.32 m | 46 |
| dropout 0.1 | 2.20% | 2.20% | 12.68 m | 10.28 m | 16 |
| dropout 0.2 | 3.77% | 3.77% | 15.50 m | 12.08 m | 11 |
| position loss weight 1 | 1.57% | 1.57% | 12.25 m | 9.77 m | 19 |
| position loss weight 3 | 1.59% | 1.59% | 10.54 m | 8.05 m | 38 |
| position loss weight 30 | 1.91% | 1.91% | 9.29 m | 6.81 m | 56 |
| weight decay 1e-5 | 1.93% | 1.93% | 9.69 m | 7.55 m | 46 |
| weight decay 1e-3 | 1.86% | 1.86% | 9.60 m | 7.55 m | 46 |
| no input masking | 2.10% | 2.10% | 10.06 m | 7.30 m | 34 |
| input masking 0.25 | 2.30% | 2.30% | 9.95 m | 8.22 m | 38 |
| per-AP z-score scaling | 4.62% | 4.62% | 15.86 m | 10.08 m | 41 |
| no pretraining (random init) | 1.66% | 1.66% | 9.17 m | 6.80 m | 46 |
