# Round 7 (Wave W30) Final Master Ensemble Audit

**R7 (E2 winner)** publishes `R7_E2_mature_lofo_4paradigm` as `final_round7_ensemble`. Selection score = **133.311759** (vs R6 `129.275030`, **+4.0367**). `MJA_pow2 = 139.7346` (+4.1727 vs R6), `CV10_mature = 125.4617` (+3.8705 vs R6). All 7 hard gates PASS, empty inner splits = **0**.

## Candidate Selection

Candidates are eligible only when all seven gates (G1–G7) pass. Eligible candidates are ranked strictly by `0.55 * MJA_pow2 + 0.45 * CV10_mature`. All September checks use the final rounded integer-fen forecast.

| ID | model_id | G1 | G2 | G3 | G4 | G5 | G6 | G7 | eligible | selection_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | R7_E1_equal_4paradigm | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 133.099 |
| E2 | R7_E2_mature_lofo_4paradigm | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 133.312 |
| E3 | R7_E3_mature_lofo_4paradigm_steep | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 133.311 |
| E4 | R7_E4_5paradigm_orth_lofo | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 132.283 |
| E5 | R7_E5_r6_hedged_lofo | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 132.839 |

### G1 · MJA 5-Curve & Dual-Target Dominance

Requires `MJA_pow2 >= 138.50`, beating `final_round6_ensemble` on ALL 5 reward curves (`lin, pow15, pow2, exp, cos`), `MJA_P >= 141.0`, and `MJA_R >= 135.5`.

| ID | MJA_lin | MJA_pow15 | MJA_pow2 | MJA_exp | MJA_cos | MJA_P | MJA_R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 172.801 | 148.793 | 131.265 | 135.480 | 180.220 | 130.285 | 132.067 |
| R5 | 174.056 | 150.242 | 132.557 | 136.426 | 182.937 | 130.584 | 134.172 |
| R6 | 175.818 | 152.688 | 135.562 | 139.307 | 184.369 | 139.161 | 132.617 |
| E1 | 178.681 | 156.039 | 139.531 | 143.510 | 185.593 | 142.981 | 136.708 |
| E2 | 178.942 | 156.273 | 139.735 | 143.722 | 185.886 | 143.338 | 136.787 |
| E3 | 178.941 | 156.272 | 139.735 | 143.722 | 185.883 | 143.335 | 136.789 |
| E4 | 178.300 | 155.359 | 138.534 | 142.445 | 185.838 | 141.317 | 136.256 |
| E5 | 178.602 | 155.831 | 139.162 | 143.079 | 185.928 | 142.721 | 136.251 |

### G2–G4 · Mature Rolling, Stress/Mid-July Recovery, and Mature Months

G2 requires `CV10_mature >= 124.00`, `CV10_strict_noJune >= 135.00`, and `c10m_R >= 116.50`. G3 requires `r20140615 >= 98.50` and `r715_R >= 125.00`. G4 requires `m201405 >= 152.0`, `m201407 >= 126.886425` (full-precision R6), and `m201408 >= 134.5`.

| ID | CV10_mature | CV10_strict_noJune | c10m_R | r20140615 | r715_R | m201404 | m201405 | m201406 | m201407 | m201408 | CV4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 118.488 | 129.583 | 110.699 | 94.999 | 129.117 | 121.688 | 144.317 | 85.551 | 119.165 | 130.314 | 128.871 |
| R5 | 119.684 | 131.577 | 111.447 | 87.671 | 127.918 | 130.631 | 143.497 | 86.061 | 121.770 | 132.405 | 132.076 |
| R6 | 121.591 | 132.273 | 112.653 | 97.338 | 119.858 | 137.014 | 148.362 | 89.715 | 126.886 | 131.437 | 135.925 |
| E1 | 125.238 | 136.122 | 117.666 | 99.538 | 127.727 | 140.818 | 154.887 | 91.800 | 127.043 | 136.663 | 139.853 |
| E2 | 125.462 | 136.284 | 117.676 | 99.625 | 127.154 | 141.134 | 155.237 | 91.578 | 127.076 | 136.891 | 140.084 |
| E3 | 125.459 | 136.278 | 117.673 | 99.635 | 127.116 | 141.123 | 155.238 | 91.575 | 127.077 | 136.889 | 140.082 |
| E4 | 124.644 | 135.777 | 116.793 | 99.837 | 127.567 | 137.685 | 152.871 | 90.486 | 127.475 | 135.255 | 138.322 |
| E5 | 125.112 | 135.941 | 117.262 | 99.856 | 127.055 | 140.291 | 154.340 | 91.225 | 127.236 | 135.910 | 139.444 |

### G5 · CV4 Calendar Slices

CV4 pools April, May, July, and August (excluding June). Floors: `normal_workday >= 138.0`, `normal_weekend >= 139.0`, `statutory_holiday >= 130.0`, `makeup_workday >= 127.0`, `post_holiday_return >= 125.0`, `pre_holiday_workday >= 136.0`.

| ID | normal_workday | normal_weekend | statutory_holiday | makeup_workday | post_holiday_return | pre_holiday_workday |
| --- | --- | --- | --- | --- | --- | --- |
| R4 | 129.940 | 131.998 | 108.836 | 122.706 | 111.320 | 125.791 |
| R5 | 135.348 | 130.538 | 106.258 | 55.340 | 131.127 | 145.724 |
| R6 | 135.988 | 135.400 | 137.124 | 130.450 | 123.469 | 142.287 |
| E1 | 139.481 | 142.511 | 135.130 | 128.639 | 134.544 | 139.505 |
| E2 | 139.824 | 142.384 | 135.233 | 128.876 | 137.705 | 139.611 |
| E3 | 139.824 | 142.377 | 135.233 | 128.871 | 137.798 | 139.553 |
| E4 | 138.113 | 140.871 | 131.769 | 129.122 | 131.724 | 139.230 |
| E5 | 139.322 | 141.391 | 135.224 | 130.422 | 128.580 | 139.468 |

### G6 · MJA Bias & Targeted Structural Diagnostics

Requires both MJA signed median biases (`bias_P`, `bias_R`) within `[-3.0%, +1.0%]`, `DOM18_22_R >= 136.0`, and `Mon_P >= 125.0` (power-2 scores on pooled MJA). `Fri_P` and `Sat_R` are shown for context.

| ID | bias_P | bias_R | Mon_P | Fri_P | Sat_R | DOM18_22_R |
| --- | --- | --- | --- | --- | --- | --- |
| R4 | -1.950 | -2.328 | 91.501 | 113.622 | 158.534 | 121.844 |
| R5 | -2.401 | -1.781 | 100.369 | 127.755 | 157.170 | 131.237 |
| R6 | -2.807 | -1.616 | 111.693 | 141.405 | 164.522 | 123.192 |
| E1 | -2.381 | -0.339 | 132.448 | 167.943 | 171.004 | 141.921 |
| E2 | -2.199 | -0.322 | 133.683 | 166.092 | 171.448 | 142.364 |
| E3 | -2.200 | -0.323 | 133.654 | 166.083 | 171.409 | 142.362 |
| E4 | -2.587 | -0.360 | 127.590 | 156.851 | 170.405 | 139.768 |
| E5 | -2.108 | -0.445 | 130.101 | 161.894 | 171.313 | 139.978 |

### G7 · September 2014 Economic & Yu'EBao T+1 Physics

Amounts in 10,000 CNY (`1e6` fen) from the final rounded integer-fen forecast. Requires `09-04 P > 09-05 P`, `09-29 P > 09-30 P`, `09-28 R < 280`, `09-30 R >= 290`, `Sep mean P in [248, 258]`, and `Sep mean R in [250, 265]`.

| ID | Sep_mean_P | Sep_mean_R | Sep04_P | Sep05_P | Sep29_P | Sep30_P | Sep28_R | Sep30_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 248.445 | 262.453 | 295.599 | 218.435 | 334.714 | 212.604 | 272.699 | 286.206 |
| R5 | 248.482 | 261.133 | 281.544 | 230.824 | 334.840 | 227.769 | 290.127 | 269.592 |
| R6 | 253.920 | 261.138 | 293.524 | 218.803 | 325.047 | 232.033 | 267.630 | 294.866 |
| E1 | 252.497 | 254.272 | 286.377 | 216.672 | 322.594 | 227.286 | 254.048 | 297.477 |
| E2 | 251.975 | 254.304 | 284.796 | 215.622 | 321.155 | 225.878 | 254.179 | 297.305 |
| E3 | 251.973 | 254.304 | 284.788 | 215.619 | 321.142 | 225.870 | 254.179 | 297.305 |
| E4 | 251.883 | 254.812 | 285.540 | 215.967 | 321.801 | 225.603 | 253.845 | 295.490 |
| E5 | 252.256 | 255.303 | 286.082 | 216.094 | 321.725 | 226.784 | 256.153 | 296.938 |

## Zero-Empty-Split Nested-LOFO & Leakage Audit

The 8 strictly June-disjoint mature training folds (`MATURE_CLEAN_FOLDS`) are m201405, m201407, m201408, r20140415, r20140430, r20140630, r20140715, r20140801. Adding `r20140415` (Apr 16–May 15) stays 100% post-March mature and 100% June-disjoint, ensuring every outer and inner validation split has strictly non-empty calendar-date-disjoint training data.

Across all **16 outer folds** and **96 inner splits** (90 whole-fold disjoint + 6 calendar-date-purged on the 6 splits involving `r20140715`), **empty inner splits = 0**, **overlapping outer/inner calendar dates = 0**, **June dates in training = 0**, and **post-2014-08-31 dates in training = 0**. All weights and regularizations are fitted strictly before opening any `test_201409.csv` file.

Monthly and rolling suites receive `0.55 / 0.45` mass when both occur; each fold shares its mass equally across its days (and date-purged inner splits preserve exact per-day density normalized to unit mass). Inside every paradigm, member logs are averaged equally. Regularization `reg` is chosen from `(0.5, 2.0, 8.0, 25.0, 100.0, 1e6)` adding `reg * (L2 + KL(w || prior))` to negative training reward on a 300-point scale.

### September 2014 Paradigm Weights

| ID | target | reg | r7_periodic | r7_kalman_var | r7_micro_ledger | r7_gam_ml | legacy_orth | r6_hedge |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | purchase | fixed | 0.250000 | 0.250000 | 0.250000 | 0.250000 | 0.000000 | 0.000000 |
| E1 | redeem | fixed | 0.250000 | 0.250000 | 0.250000 | 0.250000 | 0.000000 | 0.000000 |
| E2 | purchase | 0.5 | 0.247056 | 0.182302 | 0.090642 | 0.480000 | 0.000000 | 0.000000 |
| E2 | redeem | 0.5 | 0.125452 | 0.244788 | 0.480000 | 0.149760 | 0.000000 | 0.000000 |
| E3 | purchase | 0.5 | 0.250509 | 0.183140 | 0.086351 | 0.480000 | 0.000000 | 0.000000 |
| E3 | redeem | 0.5 | 0.125444 | 0.244794 | 0.480000 | 0.149762 | 0.000000 | 0.000000 |
| E4 | purchase | 0.5 | 0.251271 | 0.174193 | 0.084536 | 0.450000 | 0.040000 | 0.000000 |
| E4 | redeem | 1e+06 | 0.220000 | 0.220000 | 0.220000 | 0.220000 | 0.120000 | 0.000000 |
| E5 | purchase | 0.5 | 0.250509 | 0.183140 | 0.086351 | 0.480000 | 0.000000 | 0.150000 |
| E5 | redeem | 0.5 | 0.125444 | 0.244794 | 0.480000 | 0.149762 | 0.000000 | 0.150000 |

## September 2014 Daily Forecast Comparison

Amounts are positive integer fen matching `outputs/tc_comp_predict_table.csv` exactly.

| date | R7_P | R7_R | R6_P | R6_R | R4_P | R4_R | R5_P | R5_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20140901 | 414138124 | 328874750 | 398353034 | 326180316 | 391539877 | 320342914 | 389692718 | 321660316 |
| 20140902 | 321033375 | 292770195 | 323945240 | 296058745 | 323632684 | 299677362 | 325436200 | 292577309 |
| 20140903 | 298682569 | 285703568 | 308226198 | 292555201 | 314286865 | 290091633 | 307820063 | 282814926 |
| 20140904 | 284796402 | 266743516 | 293523593 | 271072693 | 295598552 | 272974152 | 281543577 | 275712498 |
| 20140905 | 215621790 | 241259540 | 218803237 | 242083448 | 218435205 | 246469078 | 230823877 | 251496829 |
| 20140906 | 168798346 | 169858012 | 166912721 | 167127978 | 154966624 | 167318721 | 151985977 | 164497728 |
| 20140907 | 167646070 | 170710318 | 162459077 | 169316868 | 150542021 | 171440099 | 149628112 | 167441550 |
| 20140908 | 168333387 | 160670642 | 173358996 | 177560505 | 163638418 | 176003631 | 163385977 | 170009641 |
| 20140909 | 297168787 | 290386747 | 320540377 | 328623644 | 293243213 | 320618401 | 297484602 | 320614232 |
| 20140910 | 334802709 | 281022295 | 332138173 | 292379486 | 315564945 | 300642927 | 323147093 | 298926296 |
| 20140911 | 270806563 | 268894507 | 274275946 | 273973760 | 268334139 | 273429125 | 270566335 | 274250752 |
| 20140912 | 248547136 | 249855740 | 245872106 | 255481224 | 229761464 | 257598877 | 234885355 | 253782090 |
| 20140913 | 166534792 | 183677884 | 167963526 | 189376672 | 167419108 | 191051770 | 167347088 | 193609367 |
| 20140914 | 168349746 | 184930964 | 170215099 | 185711992 | 166096894 | 193234733 | 165300154 | 195298803 |
| 20140915 | 335697323 | 294228061 | 330925696 | 304173742 | 326924365 | 296524368 | 329923292 | 299473229 |
| 20140916 | 313870767 | 272526437 | 313853865 | 285409813 | 316175705 | 297939393 | 307348042 | 292115204 |
| 20140917 | 280241452 | 267559870 | 285167952 | 281173906 | 284690967 | 286547119 | 282433499 | 289456496 |
| 20140918 | 265416132 | 256555701 | 271299264 | 264542583 | 271495994 | 262386648 | 262261999 | 262003600 |
| 20140919 | 242262814 | 240720564 | 239945184 | 250298169 | 227964850 | 251361768 | 229245765 | 248334068 |
| 20140920 | 171279432 | 180551266 | 173174339 | 187312559 | 169847630 | 181136283 | 175021999 | 183470843 |
| 20140921 | 171069943 | 187209359 | 172022693 | 189195124 | 164222122 | 190845154 | 164272663 | 195473288 |
| 20140922 | 298936370 | 308819584 | 298322747 | 321282663 | 298982207 | 321005788 | 293396115 | 326817842 |
| 20140923 | 257676495 | 295958525 | 260629803 | 301662447 | 268949157 | 304168199 | 263946605 | 301823198 |
| 20140924 | 267740929 | 300237208 | 271435517 | 307252173 | 268827021 | 318901463 | 262134386 | 310768567 |
| 20140925 | 256105575 | 294335409 | 259915478 | 294065133 | 256535777 | 299050129 | 260284606 | 289962979 |
| 20140926 | 239472438 | 278433057 | 237661816 | 276342663 | 225267644 | 280567727 | 227298798 | 273309454 |
| 20140927 | 166539676 | 206245740 | 166501604 | 211583557 | 163426799 | 211341219 | 164675885 | 211004027 |
| 20140928 | 220651025 | 254179378 | 223090394 | 267630190 | 209651070 | 272698735 | 210574526 | 290127017 |
| 20140929 | 321154810 | 318882439 | 325047383 | 329858580 | 334713988 | 332004550 | 334839957 | 327576929 |
| 20140930 | 225878269 | 297304842 | 232032629 | 294865585 | 212604364 | 286206071 | 227769384 | 269592109 |

## Byte Verification & Replay Audit Receipts

Published submission SHA-256: `c90c4a3c82f876b02defc76428ed9f28f25825a866b5ea8bb7284a0583ad157e` (30 rows, 870 bytes, pure ASCII LF). Live file `outputs/tc_comp_predict_table.csv` SHA-256: `c90c4a3c82f876b02defc76428ed9f28f25825a866b5ea8bb7284a0583ad157e` (870 bytes). Two independent Python subprocesses confirmed bit-for-bit identical SHA-256 across all artifacts (0.00-fen difference).

### R7 Base Model Replay & Future-Q-End Audit Receipts

| model_id | m201408_replay_max_fen | test_201409_replay_max_fen | future_quarter_flip_max_fen | summary_sha256 |
| --- | --- | --- | --- | --- |
| r7_a1_decoupled_eb_v2 | 0.0 | 0.0 | 0.0 | 8016ed5b7fa53d8c... |
| r7_a2_decoupled_pf_macro_v2 | 0.0 | 0.0 | 0.0 | 80a5223e6acdaddf... |
| r7_c1_bivariate_ucm_var_cn | 0.0 | 0.0 | 0.0 | 2074ad705b6434eb... |
| r7_b1_6channel_decoupled_accounting | 0.0 | 0.0 | 0.0 | 349875f915b9acd8... |
| r7_b2_tier_turnover_decoupled | 0.0 | 0.0 | 0.0 | 147c4745452b2f77... |
| r7_d1_spline_gam_v2 | 0.0 | 0.0 | 0.0 | c569506170ab4881... |
| r7_d2_direct_metric_ml_v2 | 0.0 | 0.0 | 0.0 | 984a5642c6a9cf2f... |

### Reconstructed Historical Experiment Receipts (R1–R6, Zero Backup CSV I/O)

| Round | Experiment | Reconstructed SHA-256 |
| --- | --- | --- |
| R1 | final_master_ensemble | dd2629db55605403a79408e42d8b26f6e9fb5f35c2f1a5c24274509f86fa069c |
| R2 | final_round2_ensemble | 586de75c15f153b01e14b959652d8c51f72e82dfb5b59c93aacf3575b8ec1a2c |
| R3 | final_round3_ensemble | 2c9fa21e10991b3b70d8a239d782475481f17f653db20c597acfe5d3eef3bc6f |
| R4 | final_round4_ensemble | 4c4648ec0dd3976a600ee7b4c8cef8dbfe79d7ad10063d925eab9a4c107142ad |
| R5 | final_round5_ensemble | 821912dcbf99438a798705dc6882c1bc4f312dccc6e05c774b2d306c3780eabe |
| R6 | final_round6_ensemble | 6dc5038ac099c95707283fdcc98564c5551029c2ffd4323364fa7fb40a3b35e8 |

## Figures

![September 2014 forecasts vs R4/R5/R6](r7_sep2014_trajectory_vs_r4_r6.png)

![Mature CV and targeted structural gains](r7_mature_cv_and_slice_gains.png)

![August continuity and nested-LOFO paradigm weights](r7_paradigm_weights_and_aug_continuity.png)
