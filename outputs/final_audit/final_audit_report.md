# September 2014 submission audit

**M7_meta_consensus_m4_m5_m6** leads the specified fixed candidates with **143.9066 AvgComp**. The repository ranks its saved experiment **1 of 87** by CV5 linear. The independent outer strategy selector achieved **142.8033 AvgComp** and selected the deployed architecture in **0 of 15** holdouts. Its variation across folds limits inference about which strategy will perform best on unseen September labels.

## Executive scorecard

| Model | Scheme | Linear | Power 1.5 | Power 2 | Exp | Cos | Composite | wMAPE % | P linear | R linear |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W19 master | CV5 | 166.265 | 140.636 | 122.178 | 127.145 | 172.383 | 145.721 | 14.305 | 172.829 | 160.894 |
| W15 saved | CV5 | 165.809 | 140.399 | 122.140 | 127.106 | 171.666 | 145.424 | 14.326 | 172.954 | 159.964 |
| W15 whole-fold | CV5 | 165.809 | 140.399 | 122.140 | 127.106 | 171.666 | 145.424 | 14.326 | 172.954 | 159.964 |
| Best CV5 single | CV5 | 164.198 | 138.297 | 119.598 | 124.659 | 170.308 | 143.412 | 14.605 | 172.603 | 157.322 |
| W19 master | CV10 | 162.242 | 137.087 | 118.969 | 123.802 | 168.360 | 142.092 | 15.041 | 166.407 | 158.834 |
| W15 saved | CV10 | 160.752 | 135.545 | 117.467 | 122.366 | 166.543 | 140.535 | 15.205 | 165.843 | 156.587 |
| W15 whole-fold | CV10 | 161.079 | 135.987 | 118.000 | 122.874 | 166.842 | 140.956 | 15.162 | 165.875 | 157.155 |
| Best CV5 single | CV10 | 159.720 | 134.701 | 116.718 | 121.563 | 165.634 | 139.667 | 15.427 | 163.086 | 156.966 |

| Master | Target | Linear | Power 1.5 | Power 2 | Exp | Cos | MAPE % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CV5 | P | 172.829 | 144.127 | 123.330 | 129.027 | 179.523 | 13.304 |
| CV5 | R | 160.894 | 137.780 | 121.235 | 125.605 | 166.541 | 15.124 |
| CV10 | P | 166.407 | 139.751 | 120.353 | 125.436 | 173.464 | 14.652 |
| CV10 | R | 158.834 | 134.907 | 117.835 | 122.464 | 164.184 | 15.360 |

The strongest single on the official CV5-linear ordering is `w35_a1_eb_half_fb_500k`. The strongest single by AvgComp is `w35_f2_tier_prelong_champ`. All scores use 30-day points and 45/55 purchase/redemption weights. Each fold contributes equally within its scheme. Repository wMAPE is the 45/55 mean of the two target MAPEs.

## Paired changes and uncertainty

| Comparator | Scheme | Delta composite | 95% interval | Delta linear | Delta wMAPE (pp) |
| --- | --- | --- | --- | --- | --- |
| M0_w15_champion | CV5 | 0.297 | [-1.845, 2.393] | 0.455 | -0.021 |
| M0_w15_whole_fold_refit | CV5 | 0.297 | [-1.845, 2.393] | 0.455 | -0.021 |
| w35_a1_eb_half_fb_500k | CV5 | 2.309 | [-1.873, 6.812] | 2.066 | -0.300 |
| w35_f2_tier_prelong_champ | CV5 | 1.988 | [-3.107, 7.109] | 2.131 | -0.256 |
| M0_w15_champion | CV10 | 1.557 | [0.099, 3.068] | 1.490 | -0.164 |
| M0_w15_whole_fold_refit | CV10 | 1.136 | [-0.281, 2.576] | 1.163 | -0.121 |
| w35_a1_eb_half_fb_500k | CV10 | 2.425 | [-0.966, 6.037] | 2.522 | -0.386 |
| w35_f2_tier_prelong_champ | CV10 | 1.427 | [-2.731, 5.588] | 1.171 | -0.101 |
| M0_w15_champion | AVGCOMP | 0.927 | [-0.689, 2.517] | 0.973 | -0.092 |
| M0_w15_whole_fold_refit | AVGCOMP | 0.716 | [-0.907, 2.300] | 0.809 | -0.071 |
| w35_a1_eb_half_fb_500k | AVGCOMP | 2.367 | [-1.175, 6.099] | 2.294 | -0.343 |
| w35_f2_tier_prelong_champ | AVGCOMP | 1.707 | [-2.706, 6.240] | 1.651 | -0.178 |

Intervals use 10,000 paired circular moving-block samples of seven successive calendar days, seed 231573. Each sampled date carries every forecast origin for that date, with inverse fold-size weights to reproduce the equal-fold estimand. The joint AvgComp interval resamples both schemes with the same date blocks. The paired CSV includes each origin/day, unique date, fold and scheme aggregate. These intervals are conditional on the saved forecasts and candidate set. Both whole-fold W15 intervals include zero. The CV10 comparison against archived W15 is positive throughout its interval.

## Ensemble comparison and selection

The inventory covers 78 finite, aligned base models. The requested architecture pool contains 28 members in eight families, including 9 Wave 3.5 members. Family representatives throughout this audit use the geometric mean of all nominated family members. M3/M4 rank members, cap each family at two and retain 12. M5/M6 rank members separately per target and score each top-two family blend on the training rows. M5 retains six families, M6 retains all eight. Daily medians and symmetric trims operate on logs. The trim removes floor(0.2 × votes) from each end. Both M7 variants equally combine the median components at the same origin. No September labels enter any fit.

| Strategy | AvgComp | CV5 comp | CV10 comp | CV5 lin | CV10 lin | CV5 wMAPE % | CV10 wMAPE % | Effective families | Aug CV5 comp | Min CV5 comp | Aug CV10 comp | Min CV10 comp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M0_w15_champion | 142.979 | 145.424 | 140.535 | 165.809 | 160.752 | 14.326 | 15.205 | 7.143 | 146.438 | 121.378 | 145.916 | 113.935 |
| M0_w15_whole_fold_refit | 143.190 | 145.424 | 140.956 | 165.809 | 161.079 | 14.326 | 15.162 | 7.143 | 146.438 | 121.378 | 146.982 | 114.484 |
| M1_hier8_zero_param_median | 143.674 | 145.708 | 141.640 | 166.166 | 161.751 | 14.286 | 15.082 | 8.000 | 147.078 | 122.817 | 148.513 | 114.913 |
| M2_hier8_zero_param_trim20_med | 143.580 | 145.538 | 141.622 | 165.950 | 161.684 | 14.300 | 15.092 | 8.000 | 146.562 | 123.418 | 147.663 | 113.767 |
| M3_lofo_cap2fam_joint_k12 | 143.725 | 146.127 | 141.323 | 166.577 | 161.544 | 14.304 | 15.186 | 6.000 | 148.207 | 122.082 | 151.653 | 109.638 |
| M3_lofo_cap2fam_joint_k12_trim20_med | 143.481 | 145.647 | 141.314 | 166.134 | 161.486 | 14.340 | 15.176 | 6.000 | 148.202 | 121.455 | 151.052 | 110.177 |
| M4_lofo_cap2fam_decoupled_k12 | 143.826 | 145.698 | 141.955 | 166.272 | 162.096 | 14.317 | 15.065 | 6.000 | 147.378 | 122.038 | 149.423 | 115.571 |
| M4_lofo_cap2fam_decoupled_k12_trim20_med | 143.633 | 145.418 | 141.848 | 165.967 | 161.984 | 14.342 | 15.070 | 6.000 | 147.395 | 121.868 | 149.079 | 115.113 |
| M5_lofo_hier8_decoupled_top2_p6 | 143.703 | 145.333 | 142.074 | 165.924 | 162.201 | 14.370 | 15.058 | 6.000 | 147.665 | 121.659 | 150.567 | 112.065 |
| M5_lofo_hier8_decoupled_top2_p6_trim1_med | 143.516 | 145.128 | 141.904 | 165.701 | 162.058 | 14.386 | 15.068 | 6.000 | 147.487 | 121.482 | 150.436 | 112.304 |
| M6_lofo_hier8_decoupled_top2_all8 | 143.654 | 145.525 | 141.783 | 166.004 | 161.992 | 14.292 | 15.053 | 8.000 | 146.465 | 123.337 | 146.968 | 114.764 |
| M6_lofo_hier8_decoupled_top2_all8_trim20_med | 143.506 | 145.309 | 141.703 | 165.768 | 161.870 | 14.321 | 15.066 | 8.000 | 145.756 | 123.478 | 146.641 | 114.450 |
| M7_meta_consensus_m4_m5 | 143.891 | 145.624 | 142.158 | 166.199 | 162.275 | 14.333 | 15.047 | 6.273 | 147.641 | 121.817 | 150.178 | 113.801 |
| M7_meta_consensus_m4_m5_m6 | 143.907 | 145.721 | 142.092 | 166.265 | 162.242 | 14.305 | 15.041 | 7.124 | 147.269 | 122.311 | 149.150 | 114.153 |

The underlying comparison CSV includes target-wise values for all five curves, both August folds, the weakest fold in each scheme and unrounded September 28–30 predictions. The CV10 August origin holds out August 2–31. Archived W15 is the direct saved comparison. Its original code retained nonoverlapping rows of neighboring CV10 folds. The second M0 row refits its winning ten-member rule after dropping each overlapping fold in full. Only this refit enters strategy selection.

Take strategies within 0.15 points of the highest AvgComp. Prefer an unmodified full-CV5 September 30 forecast in both prescribed bands. Remove strategies dominated on both CV composites within the retained set. Prefer higher effective family count, then smaller worst-scheme regret, then higher AvgComp, then lexical ID. Effective count is the inverse sum of squared family nomination shares, averaged over targets; it describes inputs before daily order statistics.

The near-tie set contained 3 candidates. Those inside both prescribed bands were M4_lofo_cap2fam_decoupled_k12, M7_meta_consensus_m4_m5, M7_meta_consensus_m4_m5_m6. The two M7 variants form the remaining frontier. The three-way blend has 7.12 effective families and the highest AvgComp. M3 has the highest CV5 linear score among the proposals. The official leaderboard ranks only saved experiment summaries.

Against whole-fold W15, August CV5 linear increases from 163.531 to 163.834. The weakest CV5 composite rises from 121.378 to 122.311. The weakest CV10 composite falls from 114.484 to 114.153 on r20140315. The full-data consensus improves both scheme means across all five curves.

## Outer selection and held-label replay

For each outer window, both source schemes lose every fold that touches a held date. Each retained fold in turn becomes an inner holdout and triggers the same whole-fold purge. Candidate rankings use only these inner OOF scores and training-derived family breadth. September base predictions are withheld throughout this audit because their training ends in August. The September physical tie-break applies only to the final deployment decision. The outer window is scored once. Final deployment rankings use all five CV5 months. This is a leave-origin-out experiment on frozen forecasts; training origins can lie on either side of a holdout.

| Scheme | Fixed M7 composite | Outer selector composite | Selector minus M7 | Selector minus strict W15 |
| --- | --- | --- | --- | --- |
| CV5 | 145.721 | 144.896 | -0.826 | -0.529 |
| CV10 | 142.092 | 140.711 | -1.381 | -0.245 |

| Scheme | Outer fold | Fixed linear | Fixed composite | Fixed wMAPE % | Training-only choice |
| --- | --- | --- | --- | --- | --- |
| CV5 | m201404 | 174.926 | 151.211 | 12.647 | M1_hier8_zero_param_median |
| CV5 | m201405 | 181.929 | 162.411 | 11.940 | M5_lofo_hier8_decoupled_top2_p6 |
| CV5 | m201406 | 144.504 | 122.311 | 17.450 | M3_lofo_cap2fam_joint_k12 |
| CV5 | m201407 | 166.131 | 145.405 | 14.488 | M1_hier8_zero_param_median |
| CV5 | m201408 | 163.834 | 147.269 | 15.001 | M6_lofo_hier8_decoupled_top2_all8 |
| CV10 | r20140315 | 133.003 | 114.153 | 21.543 | M1_hier8_zero_param_median |
| CV10 | r20140331 | 174.856 | 150.856 | 12.640 | M1_hier8_zero_param_median |
| CV10 | r20140415 | 173.490 | 153.095 | 12.842 | M1_hier8_zero_param_median |
| CV10 | r20140430 | 179.163 | 159.044 | 12.218 | M5_lofo_hier8_decoupled_top2_p6 |
| CV10 | r20140515 | 171.548 | 151.261 | 13.362 | M3_lofo_cap2fam_joint_k12 |
| CV10 | r20140531 | 145.343 | 123.295 | 17.432 | M3_lofo_cap2fam_joint_k12 |
| CV10 | r20140615 | 153.014 | 131.198 | 16.324 | M1_hier8_zero_param_median |
| CV10 | r20140630 | 166.144 | 144.843 | 14.018 | M1_hier8_zero_param_median |
| CV10 | r20140715 | 159.671 | 144.023 | 15.411 | M6_lofo_hier8_decoupled_top2_all8 |
| CV10 | r20140801 | 166.189 | 149.150 | 14.624 | M6_lofo_hier8_decoupled_top2_all8 |

Replacing purchase labels by 7.19 times and redemption labels by 0.13 times in every excluded origin of both schemes changed the largest forecast by **0.00 fen** over 15 fresh replays. All strategy choices and inner score records matched. The disk audit independently reconstructed all candidate comparison metrics from the saved member nominations. The maximum difference from the stored champion predictions was 0.00000000 fen.

## Family diversity and GPU micro ablation

Pearson correlations use signed log forecast/actual residuals for purchase and redemption on 153 unique CV5 dates (306 target-day pairs). Off-diagonal correlations range from 0.843 (P5_Spline_GAM, P8_Direct_Metric) to 0.990 (P1_EB_Periodic, P4_GBDT); the median is 0.934. Common shocks therefore persist across all eight architectures.

| Family | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1_EB_Periodic | 1.000 | 0.947 | 0.931 | 0.990 | 0.948 | 0.962 | 0.932 | 0.882 |
| P2_Components | 0.947 | 1.000 | 0.909 | 0.965 | 0.914 | 0.926 | 0.892 | 0.907 |
| P3_Stat_TS | 0.931 | 0.909 | 1.000 | 0.936 | 0.942 | 0.941 | 0.974 | 0.847 |
| P4_GBDT | 0.990 | 0.965 | 0.936 | 1.000 | 0.943 | 0.962 | 0.929 | 0.917 |
| P5_Spline_GAM | 0.948 | 0.914 | 0.942 | 0.943 | 1.000 | 0.957 | 0.943 | 0.843 |
| P6_Tier_BottomUp | 0.962 | 0.926 | 0.941 | 0.962 | 0.957 | 1.000 | 0.958 | 0.878 |
| P7_City_BottomUp | 0.932 | 0.892 | 0.974 | 0.929 | 0.943 | 0.958 | 1.000 | 0.846 |
| P8_Direct_Metric | 0.882 | 0.907 | 0.847 | 0.917 | 0.843 | 0.878 | 0.846 | 1.000 |

| Same consensus | 8 families | + GPU micro | Delta composite |
| --- | --- | --- | --- |
| CV5 | 145.721 | 145.171 | -0.551 |
| CV10 | 142.092 | 141.722 | -0.370 |

Adding the user-horizon CUDA XGBoost as a ninth family changes champion AvgComp by -0.4602. The saved ablation gives the paired result for every rule.

## September cash flows

September totals are **7,324.83 wan RMB** purchased and **8,709.72 wan RMB** redeemed, for net flow of **-1,384.89 wan RMB**. Starting from August 31 actual AUM of 20,098,150,321 fen gives an implied September 30 balance of **18,713,262,432 fen**. Each balance adds the published integer net flow. One wan is 10,000 RMB. One yi is 100 million RMB. Each IQR is (Q75 − Q25) / family median.

| Date | Day | Calendar tag | Purchase (wan) | Redeem (wan) | Net (wan) | AUM (yi) | P IQR % | R IQR % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014-09-01 | Mon | normal_workday / payday_exact | 389.223 | 343.452 | 45.771 | 2.014392 | 3.962 | 6.965 |
| 2014-09-02 | Tue | normal_workday | 319.476 | 312.242 | 7.234 | 2.015116 | 3.243 | 4.455 |
| 2014-09-03 | Wed | normal_workday | 310.006 | 300.459 | 9.548 | 2.016070 | 4.396 | 4.833 |
| 2014-09-04 | Thu | normal_workday | 294.326 | 279.676 | 14.650 | 2.017535 | 6.347 | 6.870 |
| 2014-09-05 | Fri | pre_holiday_workday / payday_exact | 215.600 | 247.201 | -31.602 | 2.014375 | 5.101 | 6.847 |
| 2014-09-06 | Sat | statutory_holiday / mid_autumn | 151.960 | 148.127 | 3.833 | 2.014758 | 3.998 | 4.907 |
| 2014-09-07 | Sun | statutory_holiday / mid_autumn | 147.591 | 156.100 | -8.509 | 2.013908 | 2.684 | 7.609 |
| 2014-09-08 | Mon | statutory_holiday / mid_autumn | 158.113 | 166.781 | -8.668 | 2.013041 | 15.105 | 7.994 |
| 2014-09-09 | Tue | post_holiday_return | 289.026 | 333.896 | -44.870 | 2.008554 | 6.324 | 4.958 |
| 2014-09-10 | Wed | normal_workday / payday_exact | 309.038 | 364.057 | -55.019 | 2.003052 | 7.273 | 5.305 |
| 2014-09-11 | Thu | normal_workday | 269.635 | 330.755 | -61.121 | 1.996940 | 4.486 | 5.387 |
| 2014-09-12 | Fri | normal_workday | 226.777 | 305.357 | -78.580 | 1.989082 | 2.758 | 4.804 |
| 2014-09-13 | Sat | normal_weekend | 164.157 | 173.350 | -9.193 | 1.988163 | 2.265 | 3.622 |
| 2014-09-14 | Sun | normal_weekend | 164.396 | 177.799 | -13.403 | 1.986822 | 4.204 | 4.482 |
| 2014-09-15 | Mon | normal_workday / payday_exact | 316.708 | 362.964 | -46.257 | 1.982197 | 5.515 | 7.248 |
| 2014-09-16 | Tue | normal_workday | 311.225 | 359.203 | -47.978 | 1.977399 | 2.422 | 2.393 |
| 2014-09-17 | Wed | normal_workday | 274.991 | 352.220 | -77.230 | 1.969676 | 3.419 | 6.788 |
| 2014-09-18 | Thu | normal_workday | 268.743 | 315.588 | -46.845 | 1.964991 | 5.158 | 4.986 |
| 2014-09-19 | Fri | normal_workday | 222.824 | 300.403 | -77.580 | 1.957233 | 1.872 | 7.300 |
| 2014-09-20 | Sat | normal_weekend / payday_exact | 166.852 | 158.873 | 7.979 | 1.958031 | 3.443 | 4.422 |
| 2014-09-21 | Sun | normal_weekend | 162.397 | 169.466 | -7.069 | 1.957324 | 2.258 | 4.147 |
| 2014-09-22 | Mon | normal_workday | 290.044 | 394.157 | -104.113 | 1.946913 | 2.744 | 6.418 |
| 2014-09-23 | Tue | normal_workday | 260.415 | 363.937 | -103.522 | 1.936561 | 2.739 | 2.968 |
| 2014-09-24 | Wed | normal_workday | 259.364 | 386.215 | -126.851 | 1.923876 | 4.116 | 4.449 |
| 2014-09-25 | Thu | normal_workday / payday_exact | 250.924 | 362.259 | -111.335 | 1.912742 | 6.369 | 3.855 |
| 2014-09-26 | Fri | normal_workday | 217.532 | 338.659 | -121.127 | 1.900630 | 2.739 | 3.449 |
| 2014-09-27 | Sat | normal_weekend | 159.059 | 189.943 | -30.884 | 1.897541 | 3.466 | 2.655 |
| 2014-09-28 | Sun | makeup_workday | 209.209 | 308.205 | -98.997 | 1.887641 | 2.844 | 10.921 |
| 2014-09-29 | Mon | pre_holiday_workday / pre_long_holiday_2 | 326.391 | 415.844 | -89.452 | 1.878696 | 16.531 | 13.990 |
| 2014-09-30 | Tue | pre_holiday_workday / pre_long_holiday_1 | 218.828 | 292.528 | -73.700 | 1.871326 | 20.014 | 30.466 |

## Holiday analogues and September 28–30

| Period | Date | Calendar role | P (wan) | R (wan) | P / opening AUM % | R / opening AUM % |
| --- | --- | --- | --- | --- | --- | --- |
| Qingming | 2014-04-05 | statutory holiday | 202.337 | 163.200 | 0.972 | 0.784 |
| Qingming | 2014-04-06 | statutory holiday | 129.477 | 139.577 | 0.621 | 0.669 |
| Qingming | 2014-04-07 | statutory holiday | 196.936 | 176.967 | 0.944 | 0.849 |
| Qingming | 2014-04-08 | post holiday return | 354.770 | 250.015 | 1.700 | 1.198 |
| Dragon Boat | 2014-05-31 | statutory holiday | 146.824 | 142.862 | 0.656 | 0.638 |
| Dragon Boat | 2014-06-01 | statutory holiday | 183.490 | 149.829 | 0.819 | 0.669 |
| Dragon Boat | 2014-06-02 | statutory holiday | 158.219 | 170.410 | 0.705 | 0.760 |
| Dragon Boat | 2014-06-03 | post holiday return | 270.887 | 385.623 | 1.208 | 1.720 |
| Mid-Autumn forecast | 2014-09-06 | statutory holiday | 151.960 | 148.127 | 0.754 | 0.735 |
| Mid-Autumn forecast | 2014-09-07 | statutory holiday | 147.591 | 156.100 | 0.733 | 0.775 |
| Mid-Autumn forecast | 2014-09-08 | statutory holiday | 158.113 | 166.781 | 0.785 | 0.828 |
| Mid-Autumn forecast | 2014-09-09 | post holiday return | 289.026 | 333.896 | 1.436 | 1.659 |
| National Day 2013 | 2013-09-28 | normal weekend | 39.996 | 58.106 | 1.782 | 2.589 |
| National Day 2013 | 2013-09-29 | pre-long 2 | 34.434 | 40.295 | 1.546 | 1.810 |
| National Day 2013 | 2013-09-30 | pre-long 1 | 28.398 | 30.181 | 1.279 | 1.359 |
| Spring Festival | 2014-01-26 | makeup workday | 528.403 | 331.753 | 4.277 | 2.686 |
| Spring Festival | 2014-01-27 | normal workday | 657.199 | 280.646 | 5.237 | 2.236 |
| Spring Festival | 2014-01-28 | normal workday | 843.425 | 248.334 | 6.525 | 1.921 |
| Spring Festival | 2014-01-29 | pre-long 2 | 952.480 | 215.165 | 7.044 | 1.591 |
| Spring Festival | 2014-01-30 | pre-long 1 | 227.916 | 105.288 | 1.598 | 0.738 |
| National Day forecast | 2014-09-28 | makeup workday | 209.209 | 308.205 | 1.103 | 1.624 |
| National Day forecast | 2014-09-29 | pre-long 2 | 326.391 | 415.844 | 1.729 | 2.203 |
| National Day forecast | 2014-09-30 | pre-long 1 | 218.828 | 292.528 | 1.165 | 1.557 |

The first workday versus the three holiday days averaged 2.01x / 1.56x for purchase / redemption at Qingming and 1.66x / 2.50x at Dragon Boat. September projects 1.89x / 2.13x. The two historical returns bracket both projected rebound ratios. The shared Saturday-to-Monday holiday and Tuesday reopening give these two episodes the same weekday sequence.

The last workday versus the previous day was 0.82x / 0.75x in September 2013, 0.24x / 0.49x in January 2014 and 0.67x / 0.70x in the September forecast. The comparable makeup Sundays were September 29 in 2013, January 26 in 2014 and September 28 in the forecast. September 28, 2013 was an ordinary Saturday. Opening-balance percentages account for the smaller 2013 fund. January shows a much sharper final-day fall, especially in purchases.

| Strategy | Sep 28 P / R (fen) | Sep 29 P / R (fen) | Sep 30 P / R (fen) |
| --- | --- | --- | --- |
| M0_w15_champion | 209,421,598 / 294,133,917 | 339,066,703 / 396,320,792 | 227,086,313 / 303,059,001 |
| M0_w15_whole_fold_refit | 209,421,598 / 294,133,917 | 339,066,703 / 396,320,792 | 227,086,313 / 303,059,001 |
| M1_hier8_zero_param_median | 209,766,748 / 299,826,836 | 319,157,094 / 396,021,269 | 219,764,931 / 283,624,975 |
| M2_hier8_zero_param_trim20_med | 209,418,057 / 300,770,878 | 326,196,467 / 397,655,996 | 217,799,138 / 285,512,898 |
| M3_lofo_cap2fam_joint_k12 | 209,246,525 / 306,574,677 | 316,634,260 / 424,905,802 | 213,415,476 / 290,708,650 |
| M3_lofo_cap2fam_joint_k12_trim20_med | 208,174,660 / 305,842,987 | 317,237,687 / 422,537,894 | 215,348,810 / 292,289,804 |
| M4_lofo_cap2fam_decoupled_k12 | 208,235,758 / 306,028,790 | 325,924,659 / 421,447,957 | 210,407,386 / 290,708,650 |
| M4_lofo_cap2fam_decoupled_k12_trim20_med | 206,924,472 / 305,475,568 | 324,931,175 / 419,488,546 | 212,128,661 / 291,700,981 |
| M5_lofo_hier8_decoupled_top2_p6 | 209,696,710 / 306,111,026 | 323,796,627 / 418,432,064 | 232,242,743 / 303,576,727 |
| M5_lofo_hier8_decoupled_top2_p6_trim1_med | 208,376,581 / 305,748,598 | 325,383,386 / 417,630,162 | 228,671,275 / 302,209,840 |
| M6_lofo_hier8_decoupled_top2_all8 | 209,696,710 / 312,520,986 | 329,478,106 / 407,775,348 | 214,438,765 / 283,644,549 |
| M6_lofo_hier8_decoupled_top2_all8_trim20_med | 208,693,227 / 310,623,300 | 330,992,145 / 407,515,810 | 213,434,862 / 282,479,849 |
| M7_meta_consensus_m4_m5 | 208,964,957 / 306,069,905 | 324,858,900 / 419,937,303 | 221,055,623 / 297,073,022 |
| M7_meta_consensus_m4_m5_m6 | 209,208,591 / 308,205,332 | 326,391,395 / 415,843,540 | 218,827,623 / 292,527,673 |

Neither CV scheme contains a pre-long-holiday day at offset one. January 30 supplies one causal backtest across five model constructions with the same realized targets. Its absolute-error improvements are percentage-point reductions in APE, with limited evidence for transfer to National Day.

| January 30 model | Target | Before APE % | After APE % | Reduction (pp) |
| --- | --- | --- | --- | --- |
| w35_a1_eb_half_fb_500k | purchase | 19.267 | 5.055 | 14.212 |
| w35_a1_eb_half_fb_500k | redeem | 33.392 | 11.759 | 21.633 |
| w35_f2_tier_prelong_champ | purchase | 43.924 | 26.773 | 17.150 |
| w35_f2_tier_prelong_champ | redeem | 60.845 | 34.761 | 26.085 |
| w35_f1_city_prelong_champ | purchase | 50.419 | 32.495 | 17.924 |
| w35_f1_city_prelong_champ | redeem | 53.109 | 28.279 | 24.830 |
| w35_c1_sarimax_prelong_champ | purchase | 55.214 | 36.719 | 18.496 |
| w35_c1_sarimax_prelong_champ | redeem | 77.191 | 48.455 | 28.736 |
| w35_e1_gam_prelong_champ | purchase | 46.457 | 29.005 | 17.452 |
| w35_e1_gam_prelong_champ | redeem | 37.809 | 15.460 | 22.349 |

| Family predecessor / successor | Sep 30 prior R (wan) | Sep 30 W3.5 R (wan) |
| --- | --- | --- |
| w25_c_sarimax_segqend_500k / w35_c1_sarimax_prelong_champ | 395.960 | 294.948 |
| w25_e_gam_segqend_500k / w35_e1_gam_prelong_champ | 385.091 | 269.707 |
| w25_f2_tier_segqend_whale / w35_f2_tier_prelong_champ | 339.566 | 252.385 |
| w25_f1_city_segqend_whale / w35_f1_city_prelong_champ | 373.354 | 294.053 |

| Sep 30 sensitivity | Original P / R (wan) | Four replacements P / R (wan) |
| --- | --- | --- |
| M5_lofo_hier8_decoupled_top2_p6 | 232.243 / 303.577 | 216.021 / 294.137 |
| M5_lofo_hier8_decoupled_top2_p6_trim1_med | 228.671 / 302.210 | 214.928 / 292.008 |
| M7_meta_consensus_m4_m5_m6 | 218.828 / 292.528 | 209.476 / 278.356 |

The counterfactual replaces the four Wave 2.5 predictions only on the flagged date, 2014-09-30. It brings ordinary M5 into the requested bands. The chosen M7 forecast already lies inside both bands. Every submitted day uses the same blend. On September 30 the eight-family redemption IQR is 30.47% of its median. This is the largest redemption disagreement of the month.

## Submission integrity

| Check | Result |
| --- | --- |
| exactly 30 lines | PASS |
| pure ascii | PASS |
| lf only and final lf | PASS |
| exact regex every line | PASS |
| no header no index | PASS |
| no nan or decimal positive integer fen | PASS |
| exact ordered dates | PASS |
| exact full template date match | FAIL |
| supplied template prefix matches | PASS |
| exact match to rounded forecast | PASS |
| audit amounts match | PASS |
| daily purchase in band | PASS |
| daily redeem in band | PASS |
| monthly totals reconciled | PASS |
| opening aum verified | PASS |
| all 30 daily balances reconciled | PASS |
| ending aum in band | PASS |

The supplied example contains 3 dates. A full 30-row comparison with this example returns FAIL. Every available example date matches in order. All 30 official dates independently match the September calendar. The exact file contains 870 bytes. SHA-256 `dd2629db55605403a79408e42d8b26f6e9fb5f35c2f1a5c24274509f86fa069c`.

![Out-of-fold scores and calendar slices](01_cv_progression_and_slices.png)

![September forecasts and historical flows](02_september_2014_forecast_vs_history.png)

![Agreement by family and implied balances](03_september_paradigm_agreement_and_aum.png)
