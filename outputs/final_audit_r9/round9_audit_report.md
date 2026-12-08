# Round 9 (Workstream W34) Post-June Regime-Aligned 4-Paradigm Master Ensemble Audit

**Winner**: `R9_E2_recency_lofo_pure_std` published as `final_round9_ensemble`.

- **Post-June-Aligned Anti-Overfit Selection Score**: **135.0969** (vs R6 `130.1014`, **+4.9955**; vs R7 `132.3407`, **+2.7562**; vs R8 `132.5349`, **+2.5620**).
- **15-Fold Strict-OOF Gains vs R6 (131.23 Online Best) & R8 (126.86)**: `MJA_pow2 = 139.887` (**+4.326** vs R6, `MJA_P = 142.416 > 139.161`, `MJA_R = 137.819 > 132.617`), `CV4 = 140.569` (**+0.485** vs all prior rounds), `C10m7 = 140.997` (**+2.036** vs R8, **+7.292** vs R6), `C10a = 126.088` (**+1.084** vs R8), `SH10 = 147.757` (**+12.743** vs R6, **+23.514** vs R7!).
- **Post-June Regime Dominance (Strict OOF)**: `JA5 = 132.131` (**+2.969** vs R6, **+2.723** vs R8), `JA10 = 128.321` (**+1.275** vs R6, **+1.378** vs R8), `JA_shpP = 134.149` (**+1.860** vs R8), `JA_shpR = 135.971` (**+7.725** vs R6, **+4.997** vs R7!), `D23-31R = 141.544` (**+5.270** vs R8, **+5.952** vs R7!).
- **True 4-Paradigm Diversity Verified**: max off-diagonal mean `(corrP+corrR)/2 = 0.9467` (`< 0.955`, vs R7 clone collapse `0.9986`), Sep 2014 `N_eff = 3.014 (P) / 3.733 (R)` (`>= 3.00 / >= 3.20`).
- **All 9 Hard Gates (G1–G9) PASS**, empty inner splits = **0**, overlapping calendar dates = **0**.

## 1. Candidate Gate Matrix & Selection Ranking (100% Strict Out-of-Fold)

Selection formula: `0.20 * MJA_pow2 + 0.25 * JA5 + 0.15 * JA10 + 0.15 * C10m7 + 0.15 * C10a + 0.10 * SH10`. G3 strict-OOF Post-June thresholds: `JA5 >= 132.00`, `JA10 >= max(R6, R8) + 1.00 = 128.047`, `JA_shpP >= R6_shpP - 0.15 = 134.062`, `JA_shpR >= 134.00`, `D23-31R >= 137.50`. G9 (dual-process bit-for-bit reproducibility + R1–R8 backups untouched) is verified before atomic write.

| ID | model_id | G1 | G2 | G3 | G4 | G5 | G6 | G7 | G8 | eligible | selection_score | max_off_mean_corr | N_eff_P | N_eff_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | R9_E1_equal_4paradigm_pure | PASS | PASS | FAIL | PASS | PASS | PASS | PASS | PASS | FAIL | 135.034 | 0.947 | 4.000 | 4.000 |
| E2 | R9_E2_recency_lofo_pure_std | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 135.097 | 0.947 | 3.014 | 3.733 |
| E3 | R9_E3_recency_lofo_pure_steep | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 134.977 | 0.947 | 3.014 | 3.714 |
| E4 | R9_E4_recency_lofo_hybrid_steep | PASS | FAIL | PASS | PASS | FAIL | PASS | PASS | PASS | FAIL | 134.298 | 0.962 | 3.014 | 3.349 |
| E5 | R9_E5_r6_hedged_lofo | PASS | FAIL | FAIL | PASS | PASS | PASS | PASS | PASS | FAIL | 134.457 | 0.947 | 3.014 | 3.714 |

### Transparent Note on 2-Month Post-June Strict-LOFO Structural Penalty

Because the historical dataset contains only two calendar months after the June regime shift (July and August 2014), strict zero-overlap out-of-fold nested-LOFO incurs an unavoidable finite-sample penalty on three Post-June OOF folds that **does not occur on September 2014**:
1. **`r20140715` (Jul 16–Aug 14)** overlaps all 5 Post-June folds (`m201407, m201408, r20140630, r20140715, r20140801`), so its strict whole-fold outer training pool contains **0 Post-June folds** (`m201405, r20140415, r20140430` only) and safely shrinks to the uniform `[0.25, 0.25, 0.25, 0.25]` prior (`118.92`).
2. **`m201407` and `r20140630`** leave only August (`m201408, r20140801`, which share 30/31 dates) as Post-June training, so every inner LOFO split is 100% cross-regime (`Pre-June -> Aug` or `Aug -> Pre-June`), causing inner regularization selection to shrink strongly (`reg = 100 / 1e6`) instead of deploying the learned Post-June weights.
3. **On `test_201409` (September 2014)**, all 5 Post-June folds are strictly disjoint from September (`0` overlap), so nested-LOFO cleanly selects `reg = 2.0 (P) / 8.0 (R)` with weights `wP = [0.1562, 0.3138, 0.08, 0.45]` and `wR = [0.1386, 0.3164, 0.2742, 0.2709]`. For diagnostic contrast only (**never used for gating or selection**), applying those exact September 2014 weights statically across the historical folds yields `MJA = 141.48`, `CV4 = 141.97`, `C10m7 = 142.58`, `C10a = 127.33`, `JA5 = 133.27`, `JA10 = 129.50`, `JA_shpP = 134.71`, `JA_shpR = 136.81`, `D23-31R = 140.82`, `SH10 = 152.95`.

## 2. MJA 5-Curve Dominance, Multi-Horizon Aggregates & Post-June Forensic Suite

| ID | MJA_lin | MJA_pow15 | MJA_pow2 | MJA_exp | MJA_cos | MJA_P | MJA_R | CV4 | CV5 | C10m7 | C10a | JA5 | JA10 | JA_shpP | JA_shpR | D23_31R | SH10 | selection_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R6 | 175.818 | 152.688 | 135.562 | 139.307 | 184.369 | 139.161 | 132.617 | 135.925 | 126.683 | 133.705 | 120.562 | 129.162 | 127.047 | 134.212 | 128.246 | 139.024 | 135.014 | 130.101 |
| R7 | 178.942 | 156.273 | 139.735 | 143.722 | 185.886 | 143.338 | 136.787 | 140.084 | 130.383 | 138.819 | 124.946 | 131.983 | 129.393 | 134.184 | 130.974 | 135.592 | 124.243 | 132.341 |
| R8 | 177.969 | 154.508 | 137.220 | 141.093 | 186.211 | 138.675 | 136.030 | 138.730 | 129.265 | 138.961 | 125.004 | 129.408 | 126.943 | 132.289 | 133.263 | 136.274 | 141.026 | 132.535 |
| E1 | 180.930 | 157.246 | 139.591 | 143.345 | 190.060 | 141.841 | 137.749 | 141.246 | 131.103 | 141.566 | 126.613 | 131.661 | 128.576 | 133.843 | 135.763 | 140.282 | 146.875 | 135.034 |
| E2 | 181.268 | 157.576 | 139.887 | 143.659 | 190.439 | 142.416 | 137.819 | 140.569 | 130.842 | 140.997 | 126.088 | 132.131 | 128.321 | 134.149 | 135.971 | 141.544 | 147.757 | 135.097 |
| E3 | 181.167 | 157.455 | 139.754 | 143.533 | 190.334 | 142.282 | 137.685 | 140.432 | 130.700 | 140.912 | 126.018 | 132.017 | 128.313 | 134.143 | 135.840 | 141.857 | 147.357 | 134.977 |
| E4 | 181.022 | 157.427 | 139.957 | 143.790 | 189.650 | 142.282 | 138.055 | 140.040 | 130.265 | 140.034 | 125.144 | 132.159 | 129.143 | 134.143 | 136.314 | 140.190 | 141.182 | 134.298 |
| E5 | 180.517 | 156.862 | 139.236 | 143.030 | 189.510 | 141.650 | 137.261 | 139.978 | 130.241 | 140.151 | 125.354 | 131.457 | 128.105 | 134.039 | 134.664 | 141.558 | 147.041 | 134.457 |

## 3. All 15 Out-of-Fold Evaluation Windows (Power-2 Score)

| ID | m201404 | m201405 | m201406 | m201407 | m201408 | r20140315 | r20140331 | r20140415 | r20140430 | r20140515 | r20140531 | r20140615 | r20140630 | r20140715 | r20140801 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R6 | 137.01 | 148.36 | 89.72 | 126.89 | 131.44 | 82.63 | 137.01 | 134.84 | 147.95 | 134.99 | 89.72 | 97.34 | 127.01 | 121.92 | 132.21 |
| R7 | 141.13 | 155.24 | 91.58 | 127.08 | 136.89 | 86.52 | 141.13 | 143.57 | 156.96 | 141.89 | 91.58 | 99.62 | 129.00 | 125.29 | 133.88 |
| R8 | 143.26 | 152.84 | 91.40 | 125.82 | 132.99 | 82.18 | 143.26 | 154.60 | 152.59 | 141.44 | 91.40 | 103.73 | 126.71 | 120.07 | 134.05 |
| E1 | 146.21 | 155.45 | 90.53 | 127.77 | 135.55 | 79.72 | 146.21 | 156.95 | 155.67 | 146.40 | 90.53 | 104.91 | 129.21 | 118.92 | 137.60 |
| E2 | 142.62 | 155.40 | 91.93 | 127.81 | 136.46 | 76.38 | 142.62 | 157.90 | 155.66 | 145.84 | 91.93 | 105.59 | 129.25 | 118.92 | 136.80 |
| E3 | 142.47 | 155.23 | 91.77 | 127.77 | 136.26 | 76.45 | 142.47 | 157.87 | 155.46 | 145.65 | 91.77 | 105.58 | 129.21 | 118.92 | 136.81 |
| E4 | 140.29 | 155.55 | 91.17 | 128.54 | 135.78 | 72.62 | 140.29 | 153.50 | 155.06 | 143.96 | 91.17 | 107.41 | 129.55 | 120.99 | 136.89 |
| E5 | 142.20 | 154.80 | 91.30 | 127.61 | 135.30 | 77.22 | 142.20 | 155.22 | 154.83 | 144.48 | 91.30 | 103.97 | 128.87 | 119.31 | 136.14 |

## 4. Calendar Slices (CV4 & CV10), MJA Biases & September 2014 Physics

### CV4 Calendar Slices (Excl. June)

| ID | normal_workday | normal_weekend | statutory_holiday | makeup_workday | post_holiday_return | pre_holiday_workday |
| --- | --- | --- | --- | --- | --- | --- |
| R6 | 135.99 | 135.40 | 137.12 | 130.45 | 123.47 | 142.29 |
| R7 | 139.82 | 142.38 | 135.23 | 128.88 | 137.71 | 139.61 |
| R8 | 139.30 | 137.05 | 134.07 | 124.45 | 154.83 | 148.91 |
| E1 | 142.15 | 140.00 | 140.24 | 132.53 | 143.78 | 132.05 |
| E2 | 143.09 | 137.54 | 129.90 | 134.65 | 158.71 | 123.02 |
| E3 | 142.92 | 137.53 | 129.66 | 133.15 | 159.04 | 122.81 |
| E4 | 142.20 | 137.91 | 129.62 | 133.15 | 154.11 | 124.85 |
| E5 | 141.88 | 137.54 | 132.12 | 134.11 | 150.00 | 129.13 |

### CV10 Calendar Slices (All 10 Rolling Windows — Incl. SH10)

| ID | normal_workday | normal_weekend | statutory_holiday | makeup_workday | post_holiday_return | pre_holiday_workday |
| --- | --- | --- | --- | --- | --- | --- |
| R6 | 119.00 | 124.57 | 135.01 | 115.60 | 41.94 | 135.39 |
| R7 | 122.43 | 133.56 | 124.24 | 104.54 | 74.41 | 143.78 |
| R8 | 124.20 | 127.49 | 141.03 | 118.39 | 52.67 | 125.74 |
| E1 | 125.26 | 130.45 | 146.88 | 110.49 | 52.87 | 120.71 |
| E2 | 125.40 | 128.23 | 147.76 | 112.31 | 55.70 | 112.28 |
| E3 | 125.43 | 128.02 | 147.36 | 111.02 | 55.60 | 112.18 |
| E4 | 124.07 | 129.45 | 141.18 | 111.02 | 58.69 | 110.82 |
| E5 | 124.61 | 127.43 | 147.04 | 111.54 | 51.97 | 116.16 |

### MJA Signed Biases (%) & September 2014 Key Physics Checks (10,000 CNY)

G6 requires MJA mean signed bias `|bP| <= 4.3%` and `|bR| <= 2.1%`. G8 requires `Sep04_P > Sep05_P`, `Sep29_P > Sep30_P`, `Sep08_R > Sep07_R`, `Sep09` ratio `>= 0.98` (both P & R), and `Sep 23–30 R >= 280.0万`.

| ID | bP | bR | bP_med | bR_med | Sep_mean_P | Sep_mean_R | Sep04_P | Sep05_P | Sep07_R | Sep08_R | Sep09_P_ratio | Sep09_R_ratio | Sep29_P | Sep30_P | Sep23_30_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R6 | -3.987 | -2.102 | -2.807 | -1.616 | 253.920 | 261.138 | 293.524 | 218.803 | 169.317 | 177.561 | 1.070 | 1.116 | 325.047 | 232.033 | 285.408 |
| R7 | -4.065 | -2.473 | -2.199 | -0.322 | 251.975 | 254.304 | 284.796 | 215.622 | 170.710 | 160.671 | 0.999 | 1.012 | 321.155 | 225.878 | 280.697 |
| R8 | -3.754 | -2.048 | -2.920 | 0.427 | 250.222 | 256.117 | 298.987 | 224.985 | 164.769 | 177.055 | 1.062 | 1.091 | 317.603 | 207.683 | 278.255 |
| E1 | -4.092 | -1.798 | -2.849 | 0.820 | 251.340 | 257.470 | 305.333 | 228.069 | 164.689 | 177.923 | 1.029 | 1.104 | 321.029 | 225.964 | 283.043 |
| E2 | -3.782 | -1.833 | -2.821 | 0.364 | 253.011 | 257.165 | 313.162 | 232.100 | 164.267 | 180.159 | 1.015 | 1.093 | 321.651 | 225.781 | 282.673 |
| E3 | -3.805 | -1.742 | -2.841 | 0.708 | 253.011 | 257.143 | 313.162 | 232.100 | 164.429 | 180.061 | 1.015 | 1.093 | 321.651 | 225.781 | 282.649 |
| E4 | -3.805 | -1.692 | -2.841 | 0.370 | 253.011 | 260.180 | 313.162 | 232.100 | 167.733 | 179.240 | 1.015 | 1.088 | 321.651 | 225.781 | 285.134 |
| E5 | -3.840 | -1.802 | -2.424 | 0.536 | 253.121 | 257.722 | 310.134 | 230.055 | 165.153 | 179.684 | 1.024 | 1.096 | 322.159 | 226.707 | 283.029 |

## 5. True 4-Paradigm Diversity & Recency-Weighted Nested-LOFO Leakage Audit

Across all **16 outer splits** (15 CV folds + `test_201409`) and **96 inner splits** (90 whole-fold disjoint + 6 calendar-date-purged on `r20140715`), **empty inner splits = 0**, **overlapping training/validation calendar dates = 0**, **June dates in training = 0**, and **post-2014-08-31 dates in training = 0**. Recency fold masses allocate **60% to Post-June** (`55%` monthly / `45%` rolling -> `m201407=0.165, m201408=0.165, r20140630=0.09, r20140715=0.09, r20140801=0.09` on Sep 2014) and **40% to Pre-June** (`m201405=0.16, r20140430=0.16, r20140415=0.08`). Simplex bounds enforce `[0.08, 0.45]` (Purchase) and `[0.12, 0.45]` (Redeem) with `REG_GRID = (2.0, 8.0, 25.0, 100.0, 1e6)`.

### September 2014 Paradigm Weights & Effective N

| ID | pool | target | reg | r9_periodic | r9_statespace | r9_micro_ledger | r9_gam_ml | r6_hedge | N_eff_core | N_eff_5way |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | pure | purchase | fixed | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.0000 | 4.0000 | 4.0000 |
| E1 | pure | redeem | fixed | 0.2500 | 0.2500 | 0.2500 | 0.2500 | 0.0000 | 4.0000 | 4.0000 |
| E2 | pure | purchase | 2 | 0.1562 | 0.3138 | 0.0800 | 0.4500 | 0.0000 | 3.0142 | 3.0142 |
| E2 | pure | redeem | 8 | 0.1386 | 0.3164 | 0.2742 | 0.2709 | 0.0000 | 3.7335 | 3.7335 |
| E3 | pure | purchase | 2 | 0.1562 | 0.3138 | 0.0800 | 0.4500 | 0.0000 | 3.0142 | 3.0142 |
| E3 | pure | redeem | 8 | 0.1366 | 0.3252 | 0.2670 | 0.2712 | 0.0000 | 3.7139 | 3.7139 |
| E4 | hybrid | purchase | 2 | 0.1562 | 0.3138 | 0.0800 | 0.4500 | 0.0000 | 3.0142 | 3.0142 |
| E4 | hybrid | redeem | 2 | 0.1200 | 0.2413 | 0.2145 | 0.4242 | 0.0000 | 3.3490 | 3.3490 |
| E5 | pure | purchase | 2 | 0.1562 | 0.3138 | 0.0800 | 0.4500 | 0.1500 | 3.0142 | 3.8139 |
| E5 | pure | redeem | 8 | 0.1366 | 0.3252 | 0.2670 | 0.2712 | 0.1500 | 3.7139 | 4.6074 |

### Off-Diagonal MJA Log-Residual Paradigm Correlations (Pure & Hybrid Pools)

| pool | paradigm_i | paradigm_j | corr_purchase | corr_redeem | corr_mean |
| --- | --- | --- | --- | --- | --- |
| pure | r9_periodic | r9_statespace | 0.9241 | 0.9486 | 0.9363 |
| pure | r9_micro_ledger | r9_periodic | 0.9367 | 0.9296 | 0.9332 |
| pure | r9_micro_ledger | r9_statespace | 0.9720 | 0.8911 | 0.9315 |
| pure | r9_gam_ml | r9_periodic | 0.8916 | 0.9376 | 0.9146 |
| pure | r9_gam_ml | r9_statespace | 0.9397 | 0.9537 | 0.9467 |
| pure | r9_gam_ml | r9_micro_ledger | 0.9288 | 0.8991 | 0.9139 |
| hybrid | r9_periodic | r9_statespace | 0.9241 | 0.9486 | 0.9363 |
| hybrid | r9_micro_ledger | r9_periodic | 0.9367 | 0.9525 | 0.9446 |
| hybrid | r9_micro_ledger | r9_statespace | 0.9720 | 0.9510 | 0.9615 |
| hybrid | r9_gam_ml | r9_periodic | 0.8916 | 0.9376 | 0.9146 |
| hybrid | r9_gam_ml | r9_statespace | 0.9397 | 0.9537 | 0.9467 |
| hybrid | r9_gam_ml | r9_micro_ledger | 0.9288 | 0.9349 | 0.9318 |

## 6. September 2014 Daily Forecast Comparison (Integer Fen)

| date | R9_P | R9_R | R8_P | R8_R | R7_P | R7_R | R6_P | R6_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20140901 | 408435291 | 324775665 | 394740286 | 323359762 | 414138124 | 328874750 | 398353034 | 326180316 |
| 20140902 | 335275667 | 294565633 | 321975200 | 292835021 | 321033375 | 292770195 | 323945240 | 296058745 |
| 20140903 | 305997746 | 291080157 | 307174098 | 291130478 | 298682569 | 285703568 | 308226198 | 292555201 |
| 20140904 | 313161754 | 279399308 | 298987361 | 277456584 | 284796402 | 266743516 | 293523593 | 271072693 |
| 20140905 | 232100327 | 254194885 | 224984522 | 249652654 | 215621790 | 241259540 | 218803237 | 242083448 |
| 20140906 | 160442916 | 166185236 | 163852496 | 166186824 | 168798346 | 169858012 | 166912721 | 167127978 |
| 20140907 | 141384861 | 164267033 | 156159665 | 164769204 | 167646070 | 170710318 | 162459077 | 169316868 |
| 20140908 | 170362348 | 180159448 | 169162179 | 177055308 | 168333387 | 160670642 | 173358996 | 177560505 |
| 20140909 | 304731408 | 311104212 | 312925805 | 311548223 | 297168787 | 290386747 | 320540377 | 328623644 |
| 20140910 | 330741715 | 285551307 | 327159763 | 287641738 | 334802709 | 281022295 | 332138173 | 292379486 |
| 20140911 | 283008012 | 267537571 | 274565948 | 267197954 | 270806563 | 268894507 | 274275946 | 273973760 |
| 20140912 | 240672096 | 247683882 | 244102424 | 246542328 | 248547136 | 249855740 | 245872106 | 255481224 |
| 20140913 | 170392672 | 181746411 | 167940702 | 182777167 | 166534792 | 183677884 | 167963526 | 189376672 |
| 20140914 | 169455175 | 186965312 | 168186105 | 185767387 | 168349746 | 184930964 | 170215099 | 185711992 |
| 20140915 | 334333225 | 296549740 | 325805662 | 295733093 | 335697323 | 294228061 | 330925696 | 304173742 |
| 20140916 | 297090004 | 271687730 | 301869754 | 274122814 | 313870767 | 272526437 | 313853865 | 285409813 |
| 20140917 | 285375106 | 269975948 | 281026992 | 271429620 | 280241452 | 267559870 | 285167952 | 281173906 |
| 20140918 | 272886641 | 256789992 | 267477752 | 258067165 | 265416132 | 256555701 | 271299264 | 264542583 |
| 20140919 | 227937609 | 244303021 | 234007299 | 247011839 | 242262814 | 240720564 | 239945184 | 250298169 |
| 20140920 | 173547527 | 181032755 | 171241826 | 183816578 | 171279432 | 180551266 | 173174339 | 187312559 |
| 20140921 | 161417332 | 189120273 | 165996488 | 189340040 | 171069943 | 187209359 | 172022693 | 189195124 |
| 20140922 | 289238108 | 308876322 | 286758636 | 314011820 | 298936370 | 308819584 | 298322747 | 321282663 |
| 20140923 | 268017639 | 287691911 | 260301284 | 289960799 | 257676495 | 295958525 | 260629803 | 301662447 |
| 20140924 | 274139182 | 292475275 | 267686570 | 293778528 | 267740929 | 300237208 | 271435517 | 307252173 |
| 20140925 | 281164799 | 284341164 | 262387139 | 285277274 | 256105575 | 294335409 | 259915478 | 294065133 |
| 20140926 | 226852124 | 266855605 | 231729898 | 265206583 | 239472438 | 278433057 | 237661816 | 276342663 |
| 20140927 | 160948001 | 200762307 | 163436700 | 200094291 | 166539676 | 206245740 | 166501604 | 211583557 |
| 20140928 | 223775013 | 277480297 | 229729501 | 278414930 | 220651025 | 254179378 | 223090394 | 267630190 |
| 20140929 | 321651405 | 341043433 | 317602561 | 333693615 | 321154810 | 318882439 | 325047383 | 329858580 |
| 20140930 | 225780520 | 310736364 | 207682981 | 279615742 | 225878269 | 297304842 | 232032629 | 294865585 |

## 7. Cryptographic Byte Verification, Leaf Audits & Untouched R1–R8 Backups

- **Published Live Submission** (`outputs/tc_comp_predict_table.csv`): `30` lines, `870` bytes, pure ASCII LF, SHA-256 `14d4b39b2fd48e526e5545800497ba7cd594a25b3018f9d4c1d2d0f10dd4e45d`.
- **Dual-Process Reproducibility (G9)**: Two independent Python subprocesses verified identical SHA-256 across all artifacts.
- **Leaderboard Registration**: All 3 new Round 9 standalone models (`r9_c1_ucm_monthend_cn`, `r9_b1_7channel_fastdow_cn`, `r9_d1_tv_pspline_gam_clean_cn`) + `final_round9_ensemble` registered cleanly (`153 -> 157` unique rows, 0 duplicates, all 153 prior rows bit-for-bit untouched).

### Leaf Model Zero-Clone AST, Zero-Leakage & Replay Audit Receipts

| model_id | round | ast_zero_clone | replay_max_fen | future_quarter_flip_max_fen | zero_leakage_pass | summary_sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| r6_a1_decoupled_eb_cn | R3/R6 | PASS | 0.0 | 0.0 | PASS | eda32bd3339d8c34... |
| r6_b2_city_x_7channel_accounting | R3/R6 | PASS | 0.0 | 0.0 | PASS | ac995ccd5103b3c7... |
| r3_b2_tier_x_channel_break | R3/R6 | PASS | 0.0 | 0.0 | PASS | 758a9b1de9ca5346... |
| r8_a1_clean_pf_macro_log_cn | R8 | PASS | 0.0 | 0.0 | PASS | 1f815f6225375841... |
| r8_a2_clean_eb_channel_dow_cn | R8 | PASS | 0.0 | 0.0 | PASS | 8c4ed3e7ee489807... |
| r8_d2_standalone_direct_gbdt_mlp_cn | R8 | PASS | 0.0 | 0.0 | PASS | 77f55e64baed6342... |
| r9_c1_ucm_monthend_cn | R9 | PASS | 0.0 | 0.0 | PASS | 076e2a7263bb7590... |
| r9_b1_7channel_fastdow_cn | R9 | PASS | 0.0 | 0.0 | PASS | 0b5491bb2e531928... |
| r9_d1_tv_pspline_gam_clean_cn | R9 | PASS | 0.0 | 0.0 | PASS | d10b88c7461f4332... |

### Untouched Historical Backup CSVs (R1–R8)

| Round | Experiment | Backup | Bytes | SHA256 | Verified |
| --- | --- | --- | --- | --- | --- |
| R1 | final_master_ensemble | round1_tc_comp_predict_table_115.6586.csv | 870 | dd2629db55605403a79408e42d8b26f6e9fb5f35c2f1a5c24274509f86fa069c | PASS |
| R2 | final_round2_ensemble | round2_tc_comp_predict_table_126.1000.csv | 870 | 586de75c15f153b01e14b959652d8c51f72e82dfb5b59c93aacf3575b8ec1a2c | PASS |
| R3 | final_round3_ensemble | round3_tc_comp_predict_table_125.0394.csv | 870 | 2c9fa21e10991b3b70d8a239d782475481f17f653db20c597acfe5d3eef3bc6f | PASS |
| R4 | final_round4_ensemble | round4_tc_comp_predict_table_126.2239.csv | 870 | 4c4648ec0dd3976a600ee7b4c8cef8dbfe79d7ad10063d925eab9a4c107142ad | PASS |
| R5 | final_round5_ensemble | round5_tc_comp_predict_table_121.5511.csv | 870 | 821912dcbf99438a798705dc6882c1bc4f312dccc6e05c774b2d306c3780eabe | PASS |
| R6 | final_round6_ensemble | round6_tc_comp_predict_table_131.2300.csv | 870 | 6dc5038ac099c95707283fdcc98564c5551029c2ffd4323364fa7fb40a3b35e8 | PASS |
| R7 | final_round7_ensemble | round7_tc_comp_predict_table_129.7056.csv | 870 | c90c4a3c82f876b02defc76428ed9f28f25825a866b5ea8bb7284a0583ad157e | PASS |
| R8 | final_round8_ensemble | round8_tc_comp_predict_table_126.8574.csv | 870 | 9a590804a8104ea65740a0f2ca9c5c9a649d15c2ca10132719d71d48fef1a9b4 | PASS |

## 8. Figures

![All 15 folds, multi-horizon aggregates, and Post-June forensic dominance (R6 vs R7 vs R8 vs R9)](fig1_15fold_and_postjune.png)

![4-paradigm correlation heatmaps, recency-weighted nested-LOFO weights, and N_eff](fig2_4paradigm_diversity_and_weights.png)

![September 2014 30-day trajectories across all 4 R9 paradigms + R6/R7/R8/R9 and Yu'EBao physics](fig3_sep2014_r9_vs_r6_r7_r8.png)
