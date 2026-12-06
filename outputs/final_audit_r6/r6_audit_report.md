# Round 6 ensemble audit

**R6 (E4 winner)** publishes `R6_E4_mature_lofo_steep` as `final_round6_ensemble`. The selection score is 129.275030.

## Candidate selection

Candidates are eligible only when all seven gates pass. Ranking uses 55% MJA power 2 and 45% mature rolling power 2. All September checks use the final rounded forecast in fen.

| ID | model_id | G1 | G2 | G3 | G4 | G5 | G6 | G7 | eligible | selection_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | R6_E1_equal_4paradigm | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | FAIL | 128.773 |
| E2 | R6_E2_mature_lofo_4paradigm | PASS | PASS | PASS | FAIL | FAIL | PASS | PASS | FAIL | 129.233 |
| E3 | R6_E3_mature_lofo_post_routed | PASS | PASS | PASS | FAIL | PASS | PASS | PASS | FAIL | 129.239 |
| E4 | R6_E4_mature_lofo_steep | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | 129.275 |
| E5 | R6_E5_r4_anchored_post_routed | FAIL | PASS | PASS | FAIL | PASS | FAIL | PASS | FAIL | 128.219 |

### G1 · Mature monthly reward curves

MJA averages the May, July and August fold scores equally. Power 2 must reach 134.50. Each of the five curves must exceed its R4 score. P and R are target-specific power 2 scores.

| ID | MJA_lin | MJA_pow15 | MJA_pow2 | MJA_exp | MJA_cos | MJA_P | MJA_R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 172.801 | 148.793 | 131.265 | 135.480 | 180.220 | 130.285 | 132.067 |
| R5 | 174.056 | 150.242 | 132.557 | 136.426 | 182.937 | 130.584 | 134.172 |
| E1 | 175.744 | 152.335 | 134.952 | 138.732 | 184.601 | 137.145 | 133.158 |
| E2 | 175.754 | 152.608 | 135.463 | 139.206 | 184.339 | 138.960 | 132.602 |
| E3 | 175.776 | 152.632 | 135.494 | 139.241 | 184.340 | 139.028 | 132.602 |
| E4 | 175.818 | 152.688 | 135.562 | 139.307 | 184.369 | 139.161 | 132.617 |
| E5 | 175.009 | 151.615 | 134.227 | 137.947 | 184.035 | 136.239 | 132.582 |

### G2–G4 · Rolling validation, regime stress and mature months

The mature rolling mean must reach 120.50 and the five-fold noJune benchmark must reach 132.00. The June 15 origin must reach 96.00. Gate 4 requires a gain of at least 1.00 point over final_round4_ensemble in each mature month individually. The May, July and August floors use the full-precision R4 scores and round to 145.317, 120.165, 131.314, respectively.

| ID | CV10_mature | CV10_mature_noJune | CV10_strict_noJune | r20140615 | m201404 | m201405 | m201406 | m201407 | m201408 | CV4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 118.488 | 130.146 | 129.583 | 94.999 | 121.688 | 144.317 | 85.551 | 119.165 | 130.314 | 128.871 |
| R5 | 119.684 | 132.811 | 131.577 | 87.671 | 130.631 | 143.497 | 86.061 | 121.770 | 132.405 | 132.076 |
| E1 | 121.220 | 132.729 | 131.907 | 96.544 | 135.219 | 148.318 | 88.347 | 125.628 | 130.910 | 135.019 |
| E2 | 121.619 | 132.813 | 132.210 | 97.338 | 136.623 | 148.230 | 89.933 | 126.888 | 131.271 | 135.753 |
| E3 | 121.594 | 132.819 | 132.233 | 97.338 | 137.013 | 148.323 | 89.723 | 126.888 | 131.271 | 135.874 |
| E4 | 121.591 | 132.817 | 132.273 | 97.338 | 137.014 | 148.362 | 89.715 | 126.886 | 131.437 | 135.925 |
| E5 | 120.875 | 132.309 | 131.712 | 96.706 | 134.922 | 146.310 | 88.085 | 125.381 | 130.992 | 134.401 |

### G5 · CV4 calendar slices

CV4 contains April, May, July and August. Each slice pools its dates. In table order the gated floors are 134.5, 125, 125, 115 and 135. Normal workdays are also shown for context.

| ID | normal_weekend | statutory_holiday | makeup_workday | post_holiday_return | pre_holiday_workday | normal_workday |
| --- | --- | --- | --- | --- | --- | --- |
| R4 | 131.998 | 108.836 | 122.706 | 111.320 | 125.791 | 129.940 |
| R5 | 130.538 | 106.258 | 55.340 | 131.127 | 145.724 | 135.348 |
| E1 | 137.364 | 130.274 | 131.579 | 130.094 | 139.340 | 134.501 |
| E2 | 135.415 | 137.163 | 127.816 | 111.922 | 141.666 | 135.919 |
| E3 | 135.415 | 137.163 | 130.674 | 123.622 | 141.666 | 135.919 |
| E4 | 135.400 | 137.124 | 130.450 | 123.469 | 142.287 | 135.988 |
| E5 | 134.679 | 129.084 | 134.339 | 132.253 | 144.260 | 134.413 |

### G6 · Signed median errors

Both pooled MJA medians must fall within [−3%, +1%]. All values here are percentages. A positive error indicates overprediction.

| ID | bias_P | bias_R | Mon_P | Fri_P | Sat_R |
| --- | --- | --- | --- | --- | --- |
| R4 | -1.950 | -2.328 | -10.977 | -5.836 | -2.335 |
| R5 | -2.401 | -1.781 | -11.685 | -3.862 | -3.313 |
| E1 | -2.707 | -1.134 | -12.630 | -5.474 | -1.976 |
| E2 | -2.818 | -1.619 | -11.651 | -4.012 | -2.846 |
| E3 | -2.818 | -1.619 | -11.651 | -4.012 | -2.846 |
| E4 | -2.807 | -1.616 | -11.576 | -3.843 | -2.846 |
| E5 | -3.404 | -1.347 | -11.933 | -4.625 | -2.511 |

### G7 · September forecast checks

Amounts are in 10,000 CNY. Purchase must decline from Sep 4 to 5 and Sep 29 to 30. Redemption must stay below 285 on Sep 28 and reach 290 on Sep 30. Monthly purchase and redemption means must fall in [248, 260] and [256, 268], respectively.

| ID | Sep_mean_P | Sep_mean_R | Sep04_P | Sep05_P | Sep29_P | Sep30_P | Sep28_R | Sep30_R |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R4 | 248.445 | 262.453 | 295.599 | 218.435 | 334.714 | 212.604 | 272.699 | 286.206 |
| R5 | 248.482 | 261.133 | 281.544 | 230.824 | 334.840 | 227.769 | 290.127 | 269.592 |
| E1 | 252.396 | 261.283 | 295.175 | 218.770 | 324.876 | 228.928 | 268.851 | 294.866 |
| E2 | 254.256 | 261.283 | 293.534 | 218.703 | 325.012 | 231.987 | 268.851 | 294.866 |
| E3 | 253.916 | 261.138 | 293.534 | 218.703 | 325.012 | 231.987 | 267.630 | 294.866 |
| E4 | 253.920 | 261.138 | 293.524 | 218.803 | 325.047 | 232.033 | 267.630 | 294.866 |
| E5 | 252.677 | 261.419 | 293.987 | 218.644 | 327.122 | 227.577 | 268.737 | 292.938 |

## Fitting and leakage audit

The seven June-disjoint training folds are m201405, m201407, m201408, r20140430, r20140630, r20140715, r20140801. The r20140515 horizon includes June 1–14. It is evaluation-only. The requested five-fold noJune benchmark includes that fold and reproduces R4's 130.1465. The four strictly June-disjoint rolling folds give the additional strict-noJune column.

All 16 outer holds and 85 inner validation splits check the actual dates for intersections. Labels stop on August 31. This is symmetric date-purged LOFO, so an early held-out fold can have later, disjoint training folds. The historical scores are development backtests. September contains forecasts only. Six inner splits have zero training folds after purging. Their penalty-only optimum is the uniform prior for every reg. For the r20140715 outer hold both inner splits are empty. An exact grid tie selects the strongest reg, then refits on the two eligible May folds.

Monthly and rolling suites receive 55% and 45% of the fold mass when both occur. Each fold shares its mass equally over its days. Each paradigm averages its leaf logs equally. The four weights sum to one. The fit adds reg × (squared Euclidean distance + KL(weights ‖ uniform)) to negative training reward on a 300-point scale. Inner validation selects reg per target from 0.5, 2, 8, 25, 100 and 1,000,000. E1 uses equal weights. E2 and E3 share the standard fit. E4 uses the steep reward. E3–E5 shift 22% toward an equal micro-ledger/GAM mix on first returns and makeup workdays. E5 blends E3 and frozen R4 forecasts geometrically at 78% and 22%.

### September weights

The saved forecast uses `R6_E4_mature_lofo_steep`. The two routing dates are Sep 9 and 28.

| ID | target | schedule | reg | r6_periodic | r6_kalman | micro_ledger | gam_ml |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E4 | purchase | normal | 0.500000 | 0.400421 | 0.350954 | 0.168624 | 0.080000 |
| E4 | purchase | event | 0.500000 | 0.312328 | 0.273744 | 0.241527 | 0.172400 |
| E4 | redeem | normal | 1000000.000000 | 0.250000 | 0.250000 | 0.250000 | 0.250001 |
| E4 | redeem | event | 1000000.000000 | 0.195000 | 0.195000 | 0.305000 | 0.305000 |

## September daily comparison

Amounts are integer fen. R6 denotes the saved forecast. R4 and R5 come from the frozen experiment forecasts.

| date | R6_P | R6_R | R4_P | R4_R | R5_P | R5_R |
| --- | --- | --- | --- | --- | --- | --- |
| 20140901 | 398353034 | 326180316 | 391539877 | 320342914 | 389692718 | 321660316 |
| 20140902 | 323945240 | 296058745 | 323632684 | 299677362 | 325436200 | 292577309 |
| 20140903 | 308226198 | 292555201 | 314286865 | 290091633 | 307820063 | 282814926 |
| 20140904 | 293523593 | 271072693 | 295598552 | 272974152 | 281543577 | 275712498 |
| 20140905 | 218803237 | 242083448 | 218435205 | 246469078 | 230823877 | 251496829 |
| 20140906 | 166912721 | 167127978 | 154966624 | 167318721 | 151985977 | 164497728 |
| 20140907 | 162459077 | 169316868 | 150542021 | 171440099 | 149628112 | 167441550 |
| 20140908 | 173358996 | 177560505 | 163638418 | 176003631 | 163385977 | 170009641 |
| 20140909 | 320540377 | 328623644 | 293243213 | 320618401 | 297484602 | 320614232 |
| 20140910 | 332138173 | 292379486 | 315564945 | 300642927 | 323147093 | 298926296 |
| 20140911 | 274275946 | 273973760 | 268334139 | 273429125 | 270566335 | 274250752 |
| 20140912 | 245872106 | 255481224 | 229761464 | 257598877 | 234885355 | 253782090 |
| 20140913 | 167963526 | 189376672 | 167419108 | 191051770 | 167347088 | 193609367 |
| 20140914 | 170215099 | 185711992 | 166096894 | 193234733 | 165300154 | 195298803 |
| 20140915 | 330925696 | 304173742 | 326924365 | 296524368 | 329923292 | 299473229 |
| 20140916 | 313853865 | 285409813 | 316175705 | 297939393 | 307348042 | 292115204 |
| 20140917 | 285167952 | 281173906 | 284690967 | 286547119 | 282433499 | 289456496 |
| 20140918 | 271299264 | 264542583 | 271495994 | 262386648 | 262261999 | 262003600 |
| 20140919 | 239945184 | 250298169 | 227964850 | 251361768 | 229245765 | 248334068 |
| 20140920 | 173174339 | 187312559 | 169847630 | 181136283 | 175021999 | 183470843 |
| 20140921 | 172022693 | 189195124 | 164222122 | 190845154 | 164272663 | 195473288 |
| 20140922 | 298322747 | 321282663 | 298982207 | 321005788 | 293396115 | 326817842 |
| 20140923 | 260629803 | 301662447 | 268949157 | 304168199 | 263946605 | 301823198 |
| 20140924 | 271435517 | 307252173 | 268827021 | 318901463 | 262134386 | 310768567 |
| 20140925 | 259915478 | 294065133 | 256535777 | 299050129 | 260284606 | 289962979 |
| 20140926 | 237661816 | 276342663 | 225267644 | 280567727 | 227298798 | 273309454 |
| 20140927 | 166501604 | 211583557 | 163426799 | 211341219 | 164675885 | 211004027 |
| 20140928 | 223090394 | 267630190 | 209651070 | 272698735 | 210574526 | 290127017 |
| 20140929 | 325047383 | 329858580 | 334713988 | 332004550 | 334839957 | 327576929 |
| 20140930 | 232032629 | 294865585 | 212604364 | 286206071 | 227769384 | 269592109 |

## Byte verification

Submission SHA-256 `6dc5038ac099c95707283fdcc98564c5551029c2ffd4323364fa7fb40a3b35e8`. The ASCII serialization contains 870 bytes and 30 LF-terminated rows. The runner compares a second interpreter's full artifact hashes and checks the saved bytes.

The live submission has SHA-256 `6dc5038ac099c95707283fdcc98564c5551029c2ffd4323364fa7fb40a3b35e8` and 870 bytes.

The five archived digests below were verified by reconstructing the historical submission bytes from the corresponding frozen experiment CSVs. The backup CSVs themselves were excluded from I/O. Their present on-disk content could not be hashed under that restriction.

| Round | Reconstructed SHA-256 |
| --- | --- |
| R1 | dd2629db55605403a79408e42d8b26f6e9fb5f35c2f1a5c24274509f86fa069c |
| R2 | 586de75c15f153b01e14b959652d8c51f72e82dfb5b59c93aacf3575b8ec1a2c |
| R3 | 2c9fa21e10991b3b70d8a239d782475481f17f653db20c597acfe5d3eef3bc6f |
| R4 | 4c4648ec0dd3976a600ee7b4c8cef8dbfe79d7ad10063d925eab9a4c107142ad |
| R5 | 821912dcbf99438a798705dc6882c1bc4f312dccc6e05c774b2d306c3780eabe |

## Figures

![September forecasts](r6_sep2014_trajectory_vs_r1_r5.png)

![Mature validation](r6_mature_cv_and_slice_gains.png)

![August continuity and weights](r6_paradigm_weights_and_aug_continuity.png)
