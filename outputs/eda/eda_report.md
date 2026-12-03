# Tianchi 231573 · Purchase and redemption

## Findings

- The joint flow break falls on **2014-02-25**. In March–August, ordinary Sunday purchase/redeem medians were **0.65× / 0.69×** their local trends.

- Per-user interest reconstruction matches **184/184** mature daily totals. The best single aggregate lag uses total_yBalance at t−2 and today's yield, with **1.8862% MAPE**.

- August 27 redemption reached **RMB 4,681,641.47** (deviation rank 7/184). The largest five accounts supplied **37.45%**. User-days above RMB 100,000 account for 31.54% of purchase variance and 56.67% of redeem variance under covariance allocation.

- Adding the recurring-date signal changes August WAPE from 16.90% to 16.34% for purchase and 18.25% to 18.09% for redeem.

All amounts in the daily CSV are fen unless a field names a percentage, count or rate. Active users have a ledger row. New users are first observed on that date. Whale fields are sums among positive target users (top 5 or ceiling of 1%); companion fields give counts and percentages. SHIBOR quotes are left missing on unquoted days. The daily file includes raw-column sums and the closing/opening balance aliases.

[Daily ledger](daily_agg.csv) · [Machine-readable tables](eda_stats.json) · [Environment](../env_info.json) · [Diagnostic figures](plots/)

## 1. Ledger and coverage

Arrow parsed 2,840,421 balance rows in 0.732 s. The ledger has 0 duplicate user-days. The balance and profile files share 28,041 users, with 0 balance-only and 0 profile-only IDs. Amounts below are integer fen (100 fen = RMB 1).

| identity | bad_rows | max_abs_delta_fen |
|---|---|---|
| balance_rollforward | 1 | 100 |
| purchase_components | 0 | 0 |
| direct_components | 0 | 0 |
| redeem_components | 0 | 0 |
| transfer_components | 0 | 0 |
| consume_categories | 0 | 0 |

| user_id | report_date | yBalance | tBalance | total_purchase_amt | total_redeem_amt | delta_fen |
|---|---|---|---|---|---|---|
| 9872 | 2013-08-11 | 367088 | 367132 | 44 | 0 | 0 |
| 9872 | 2013-08-12 | 367132 | 860592 | 493460 | 0 | 0 |
| 9872 | 2013-08-13 | 860592 | 1356954 | 506227 | 9765 | -100 |
| 9872 | 2013-08-14 | 1356954 | 1846589 | 489635 | 0 | 0 |
| 9872 | 2013-08-15 | 1846589 | 4469159 | 2622570 | 0 | 0 |

| file | rows | columns with blanks |
|---|---|---|
| user_balance_table | 2840421 | category1 (2,666,682), category2 (2,666,682), category3 (2,666,682), category4 (2,666,682) |
| user_profile_table | 28041 | none |
| comp_predict_table | 3 | none |
| mfd_day_share_interest | 427 | none |
| mfd_bank_shibor | 294 | none |

Zero-consumption rows with a populated category: 0. Positive-consumption rows with any missing category: 0. Blank categories contribute zero to the sum. SHIBOR has 133 unquoted dates in the daily join.

## 2. Regime and monthly flows

A weekday-adjusted, continuous two-slope fit to normalized purchase and redeem levels places the joint break on **2014-02-25**. Daily purchase/redeem slopes change from +17,657/+12,242 to -8,806/+2,407 RMB/day. March 1 defines the requested mature evaluation window. The fitted date describes a change in trend.

Amounts in the next table are millions of RMB per day. SD uses n−1, CV is SD/|mean| and MoM is the percentage change in the signed daily mean. A net-flow sign reversal can give a change below −100%.

| month | metric | mean | median | std | cv | mom_pct |
|---|---|---|---|---|---|---|
| 2013-07 | total_purchase_amt | 0.349 | 0.337 | 0.145 | 0.417 | — |
| 2013-08 | total_purchase_amt | 0.490 | 0.453 | 0.200 | 0.407 | 40.672 |
| 2013-09 | total_purchase_amt | 0.579 | 0.451 | 0.326 | 0.563 | 18.027 |
| 2013-10 | total_purchase_amt | 0.747 | 0.724 | 0.360 | 0.482 | 29.046 |
| 2013-11 | total_purchase_amt | 1.527 | 1.476 | 0.520 | 0.341 | 104.477 |
| 2013-12 | total_purchase_amt | 2.013 | 1.928 | 0.652 | 0.324 | 31.773 |
| 2014-01 | total_purchase_amt | 3.936 | 3.569 | 1.918 | 0.487 | 95.563 |
| 2014-02 | total_purchase_amt | 4.322 | 4.185 | 2.245 | 0.520 | 9.812 |
| 2014-03 | total_purchase_amt | 3.346 | 3.159 | 1.054 | 0.315 | -22.573 |
| 2014-04 | total_purchase_amt | 2.845 | 2.932 | 0.870 | 0.306 | -14.970 |
| 2014-05 | total_purchase_amt | 2.706 | 2.815 | 0.838 | 0.310 | -4.893 |
| 2014-06 | total_purchase_amt | 2.621 | 2.675 | 0.751 | 0.286 | -3.157 |
| 2014-07 | total_purchase_amt | 2.494 | 2.281 | 0.748 | 0.300 | -4.846 |
| 2014-08 | total_purchase_amt | 2.555 | 2.585 | 0.645 | 0.253 | 2.465 |
| 2013-07 | total_redeem_amt | 0.112 | 0.083 | 0.105 | 0.938 | — |
| 2013-08 | total_redeem_amt | 0.256 | 0.257 | 0.116 | 0.453 | 129.202 |
| 2013-09 | total_redeem_amt | 0.401 | 0.398 | 0.173 | 0.432 | 56.271 |
| 2013-10 | total_redeem_amt | 0.401 | 0.407 | 0.216 | 0.537 | 0.181 |
| 2013-11 | total_redeem_amt | 0.837 | 0.809 | 0.414 | 0.495 | 108.428 |
| 2013-12 | total_redeem_amt | 1.177 | 1.165 | 0.468 | 0.397 | 40.726 |
| 2014-01 | total_redeem_amt | 1.849 | 1.598 | 0.891 | 0.482 | 57.012 |
| 2014-02 | total_redeem_amt | 2.385 | 2.530 | 1.308 | 0.549 | 28.982 |
| 2014-03 | total_redeem_amt | 3.162 | 3.116 | 1.072 | 0.339 | 32.612 |
| 2014-04 | total_redeem_amt | 2.407 | 2.606 | 0.659 | 0.274 | -23.887 |
| 2014-05 | total_redeem_amt | 2.493 | 2.511 | 0.779 | 0.313 | 3.573 |
| 2014-06 | total_redeem_amt | 3.169 | 2.929 | 1.131 | 0.357 | 27.128 |
| 2014-07 | total_redeem_amt | 2.753 | 2.772 | 0.686 | 0.249 | -13.140 |
| 2014-08 | total_redeem_amt | 2.507 | 2.525 | 0.747 | 0.298 | -8.937 |
| 2013-07 | net_flow | 0.237 | 0.233 | 0.120 | 0.508 | — |
| 2013-08 | net_flow | 0.234 | 0.199 | 0.226 | 0.965 | -1.164 |
| 2013-09 | net_flow | 0.178 | 0.133 | 0.322 | 1.809 | -23.883 |
| 2013-10 | net_flow | 0.346 | 0.323 | 0.253 | 0.732 | 93.988 |
| 2013-11 | net_flow | 0.691 | 0.732 | 0.535 | 0.775 | 99.886 |
| 2013-12 | net_flow | 0.835 | 0.705 | 0.623 | 0.747 | 20.926 |
| 2014-01 | net_flow | 2.087 | 2.059 | 1.642 | 0.787 | 149.917 |
| 2014-02 | net_flow | 1.938 | 1.749 | 1.298 | 0.670 | -7.168 |
| 2014-03 | net_flow | 0.184 | 0.052 | 1.213 | 6.585 | -90.490 |
| 2014-04 | net_flow | 0.439 | 0.327 | 0.633 | 1.443 | 138.075 |
| 2014-05 | net_flow | 0.213 | 0.173 | 0.752 | 3.525 | -51.343 |
| 2014-06 | net_flow | -0.548 | -0.507 | 1.080 | 1.970 | -356.872 |
| 2014-07 | net_flow | -0.259 | -0.314 | 0.644 | 2.487 | -52.786 |
| 2014-08 | net_flow | 0.049 | 0.065 | 0.655 | 13.466 | -118.784 |

| month | avg_active | new_users | mean_yield | AUM end (RMB m) |
|---|---|---|---|---|
| 2013-07 | 733.161 | 1600 | 1.264 | 9.593 |
| 2013-08 | 1,178.355 | 863 | 1.223 | 16.846 |
| 2013-09 | 1,539.800 | 778 | 1.313 | 22.189 |
| 2013-10 | 2,058.968 | 1701 | 1.304 | 32.900 |
| 2013-11 | 3,530.267 | 2590 | 1.345 | 53.618 |
| 2013-12 | 4,705.774 | 2028 | 1.526 | 79.507 |
| 2014-01 | 6,078.484 | 3312 | 1.732 | 144.208 |
| 2014-02 | 7,603.393 | 4464 | 1.637 | 198.458 |
| 2014-03 | 9,125.903 | 2561 | 1.486 | 204.170 |
| 2014-04 | 10,162.633 | 2081 | 1.395 | 217.330 |
| 2014-05 | 10,841.645 | 1646 | 1.301 | 223.946 |
| 2014-06 | 11,411.533 | 1380 | 1.218 | 207.499 |
| 2014-07 | 11,899.516 | 1542 | 1.124 | 199.474 |
| 2014-08 | 12,352.355 | 1495 | 1.117 | 200.982 |

Component percentages use monthly sums. Turnover percentages use the average of daily flow/opening-balance ratios on dates with positive opening balance.

| month | share_amt_share | purchase_bal_amt_share | purchase_bank_amt_share | consume_amt_share | tftobal_amt_share | tftocard_amt_share |
|---|---|---|---|---|---|---|
| 2013-07 | 0.186 | 75.752 | 24.062 | 9.664 | 90.336 | 0.000 |
| 2013-08 | 0.306 | 71.201 | 28.493 | 10.578 | 72.078 | 17.344 |
| 2013-09 | 0.445 | 61.991 | 37.565 | 12.762 | 37.400 | 49.837 |
| 2013-10 | 0.445 | 49.087 | 50.468 | 17.613 | 31.153 | 51.234 |
| 2013-11 | 0.366 | 46.620 | 53.014 | 21.489 | 21.283 | 57.229 |
| 2013-12 | 0.486 | 42.845 | 56.669 | 17.327 | 19.248 | 63.425 |
| 2014-01 | 0.447 | 27.967 | 71.587 | 15.940 | 15.723 | 68.337 |
| 2014-02 | 0.611 | 21.300 | 78.089 | 15.873 | 13.147 | 70.980 |
| 2014-03 | 0.902 | 32.432 | 66.666 | 12.674 | 12.678 | 74.649 |
| 2014-04 | 1.023 | 37.501 | 61.476 | 18.693 | 16.041 | 65.266 |
| 2014-05 | 1.049 | 35.928 | 63.023 | 18.920 | 14.080 | 67.000 |
| 2014-06 | 1.013 | 34.351 | 64.637 | 17.217 | 12.659 | 70.124 |
| 2014-07 | 0.908 | 36.079 | 63.013 | 20.660 | 13.418 | 65.922 |
| 2014-08 | 0.868 | 35.558 | 63.574 | 26.752 | 12.215 | 61.033 |

| month | total_purchase_turnover | direct_purchase_turnover | total_redeem_turnover | consume_turnover | tftocard_turnover |
|---|---|---|---|---|---|
| 2013-07 | 6.633 | 6.621 | 1.798 | 0.186 | 0.000 |
| 2013-08 | 3.858 | 3.847 | 2.010 | 0.204 | 0.286 |
| 2013-09 | 2.894 | 2.881 | 1.957 | 0.251 | 0.988 |
| 2013-10 | 2.754 | 2.741 | 1.471 | 0.259 | 0.754 |
| 2013-11 | 3.603 | 3.590 | 1.954 | 0.422 | 1.112 |
| 2013-12 | 3.051 | 3.037 | 1.768 | 0.311 | 1.111 |
| 2014-01 | 3.670 | 3.654 | 1.722 | 0.277 | 1.172 |
| 2014-02 | 2.545 | 2.529 | 1.395 | 0.224 | 0.987 |
| 2014-03 | 1.611 | 1.597 | 1.518 | 0.193 | 1.132 |
| 2014-04 | 1.340 | 1.327 | 1.132 | 0.212 | 0.739 |
| 2014-05 | 1.220 | 1.207 | 1.122 | 0.212 | 0.752 |
| 2014-06 | 1.182 | 1.170 | 1.435 | 0.247 | 1.007 |
| 2014-07 | 1.215 | 1.204 | 1.342 | 0.277 | 0.885 |
| 2014-08 | 1.264 | 1.253 | 1.239 | 0.332 | 0.756 |

<details><summary>MoM percentage changes in the reported month-end, pooled and average measures</summary>

| month | AUM_end_fen | avg_active | new_users | mean_yield | share_amt_share | purchase_bal_amt_share | purchase_bank_amt_share | consume_amt_share | tftobal_amt_share | tftocard_amt_share | total_purchase_turnover | direct_purchase_turnover | total_redeem_turnover | consume_turnover | tftocard_turnover |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013-07 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| 2013-08 | 75.616 | 60.722 | -46.062 | -3.226 | 64.499 | -6.007 | 18.414 | 9.456 | -20.211 | inf | -41.828 | -41.902 | 11.773 | 9.483 | inf |
| 2013-09 | 31.717 | 30.674 | -9.849 | 7.365 | 45.401 | -12.936 | 31.838 | 20.646 | -48.111 | 187.353 | -25.006 | -25.107 | -2.642 | 23.133 | 245.660 |
| 2013-10 | 48.269 | 33.717 | 118.638 | -0.714 | 0.024 | -20.815 | 34.349 | 38.011 | -16.705 | 2.803 | -4.836 | -4.855 | -24.837 | 3.072 | -23.736 |
| 2013-11 | 62.974 | 71.458 | 52.263 | 3.193 | -17.683 | -5.026 | 5.044 | 22.004 | -31.682 | 11.699 | 30.848 | 30.978 | 32.811 | 63.098 | 47.603 |
| 2013-12 | 48.284 | 33.298 | -21.699 | 13.440 | 32.683 | -8.098 | 6.895 | -19.368 | -9.562 | 10.828 | -15.313 | -15.417 | -9.511 | -26.372 | -0.065 |
| 2014-01 | 81.377 | 29.171 | 63.314 | 13.515 | -8.044 | -34.726 | 26.324 | -8.002 | -18.312 | 7.743 | 20.281 | 20.318 | -2.591 | -10.999 | 5.466 |
| 2014-02 | 37.620 | 25.087 | 34.783 | -5.522 | 36.798 | -23.838 | 9.083 | -0.419 | -16.385 | 3.868 | -30.664 | -30.784 | -18.997 | -19.085 | -15.831 |
| 2014-03 | 2.878 | 20.024 | -42.630 | -9.225 | 47.566 | 52.263 | -14.628 | -20.159 | -3.568 | 5.169 | -36.683 | -36.861 | 8.834 | -13.881 | 14.756 |
| 2014-04 | 6.445 | 11.360 | -18.743 | -6.114 | 13.381 | 15.631 | -7.785 | 47.497 | 26.532 | -12.570 | -16.811 | -16.912 | -25.460 | 9.773 | -34.751 |
| 2014-05 | 3.044 | 6.681 | -20.903 | -6.730 | 2.574 | -4.196 | 2.517 | 1.215 | -12.228 | 2.657 | -9.021 | -9.046 | -0.831 | 0.366 | 1.739 |
| 2014-06 | -7.344 | 5.256 | -16.160 | -6.403 | -3.466 | -4.388 | 2.559 | -9.000 | -10.091 | 4.662 | -3.048 | -3.013 | 27.889 | 16.196 | 33.954 |
| 2014-07 | -3.867 | 4.276 | 11.739 | -7.696 | -10.293 | 5.031 | -2.512 | 19.997 | 5.995 | -5.992 | 2.804 | 2.911 | -6.478 | 12.330 | -12.099 |
| 2014-08 | 0.756 | 3.806 | -3.048 | -0.627 | -4.453 | -1.445 | 0.891 | 29.486 | -8.967 | -7.416 | 4.010 | 4.053 | -7.653 | 19.642 | -14.548 |

</details>

<details><summary>Daily moments for every auxiliary measure (raw units and fractions)</summary>

| month | mean | median | std | cv | mom_pct | metric |
|---|---|---|---|---|---|---|
| 2013-07 | 600,550,241.484 | 632,922,404.000 | 210,245,155.767 | 0.350 | — | total_tBalance |
| 2013-08 | 1,314,169,631.097 | 1,260,320,406.000 | 225,610,688.633 | 0.172 | 118.828 | total_tBalance |
| 2013-09 | 2,062,287,550.067 | 2,099,741,692.500 | 165,558,443.772 | 0.080 | 56.927 | total_tBalance |
| 2013-10 | 2,695,647,577.516 | 2,706,603,364.000 | 362,625,448.422 | 0.135 | 30.712 | total_tBalance |
| 2013-11 | 4,421,962,199.400 | 4,407,447,944.500 | 625,687,561.492 | 0.141 | 64.041 | total_tBalance |
| 2013-12 | 6,721,878,545.710 | 6,789,747,659.000 | 665,825,711.080 | 0.099 | 52.011 | total_tBalance |
| 2014-01 | 10,949,874,080.968 | 10,972,827,391.000 | 1,771,631,853.050 | 0.162 | 62.899 | total_tBalance |
| 2014-02 | 16,931,168,183.143 | 17,081,217,229.000 | 1,830,331,969.792 | 0.108 | 54.624 | total_tBalance |
| 2014-03 | 20,829,507,792.935 | 20,982,254,939.000 | 383,248,677.229 | 0.018 | 23.025 | total_tBalance |
| 2014-04 | 21,316,912,323.800 | 21,319,601,092.000 | 389,207,470.033 | 0.018 | 2.340 | total_tBalance |
| 2014-05 | 22,232,850,884.355 | 22,265,516,283.000 | 309,284,151.308 | 0.014 | 4.297 | total_tBalance |
| 2014-06 | 22,099,205,007.500 | 22,298,796,626.000 | 595,307,044.458 | 0.027 | -0.601 | total_tBalance |
| 2014-07 | 20,478,417,830.194 | 20,497,073,353.000 | 238,299,062.816 | 0.012 | -7.334 | total_tBalance |
| 2014-08 | 20,223,483,504.097 | 20,216,049,969.000 | 100,465,386.209 | 0.005 | -1.245 | total_tBalance |
| 2013-07 | 733.161 | 739.000 | 161.676 | 0.221 | — | active_users |
| 2013-08 | 1,178.355 | 1,180.000 | 108.694 | 0.092 | 60.722 | active_users |
| 2013-09 | 1,539.800 | 1,546.500 | 90.797 | 0.059 | 30.674 | active_users |
| 2013-10 | 2,058.968 | 2,002.000 | 296.186 | 0.144 | 33.717 | active_users |
| 2013-11 | 3,530.267 | 3,617.000 | 451.440 | 0.128 | 71.458 | active_users |
| 2013-12 | 4,705.774 | 4,675.000 | 330.481 | 0.070 | 33.298 | active_users |
| 2014-01 | 6,078.484 | 6,215.000 | 480.938 | 0.079 | 29.171 | active_users |
| 2014-02 | 7,603.393 | 7,636.500 | 562.196 | 0.074 | 25.087 | active_users |
| 2014-03 | 9,125.903 | 9,111.000 | 363.679 | 0.040 | 20.024 | active_users |
| 2014-04 | 10,162.633 | 10,193.500 | 221.219 | 0.022 | 11.360 | active_users |
| 2014-05 | 10,841.645 | 10,849.000 | 197.005 | 0.018 | 6.681 | active_users |
| 2014-06 | 11,411.533 | 11,420.000 | 168.652 | 0.015 | 5.256 | active_users |
| 2014-07 | 11,899.516 | 11,915.000 | 130.165 | 0.011 | 4.276 | active_users |
| 2014-08 | 12,352.355 | 12,346.000 | 155.593 | 0.013 | 3.806 | active_users |
| 2013-07 | 51.613 | 37.000 | 73.077 | 1.416 | — | new_users |
| 2013-08 | 27.839 | 28.000 | 5.261 | 0.189 | -46.062 | new_users |
| 2013-09 | 25.933 | 25.000 | 6.368 | 0.246 | -6.844 | new_users |
| 2013-10 | 54.871 | 54.000 | 27.512 | 0.501 | 111.585 | new_users |
| 2013-11 | 86.333 | 70.500 | 48.682 | 0.564 | 57.339 | new_users |
| 2013-12 | 65.419 | 67.000 | 8.629 | 0.132 | -24.225 | new_users |
| 2014-01 | 106.839 | 101.000 | 39.190 | 0.367 | 63.314 | new_users |
| 2014-02 | 159.429 | 168.500 | 56.325 | 0.353 | 49.224 | new_users |
| 2014-03 | 82.613 | 80.000 | 11.351 | 0.137 | -48.182 | new_users |
| 2014-04 | 69.367 | 68.000 | 17.008 | 0.245 | -16.034 | new_users |
| 2014-05 | 53.097 | 51.000 | 11.429 | 0.215 | -23.455 | new_users |
| 2014-06 | 46.000 | 46.000 | 9.101 | 0.198 | -13.366 | new_users |
| 2014-07 | 49.742 | 50.000 | 7.651 | 0.154 | 8.135 | new_users |
| 2014-08 | 48.226 | 47.000 | 8.999 | 0.187 | -3.048 | new_users |
| 2013-07 | 1.264 | 1.209 | 0.115 | 0.091 | — | mfd_daily_yield |
| 2013-08 | 1.223 | 1.215 | 0.041 | 0.034 | -3.226 | mfd_daily_yield |
| 2013-09 | 1.313 | 1.261 | 0.083 | 0.063 | 7.365 | mfd_daily_yield |
| 2013-10 | 1.304 | 1.296 | 0.039 | 0.030 | -0.714 | mfd_daily_yield |
| 2013-11 | 1.345 | 1.336 | 0.058 | 0.043 | 3.193 | mfd_daily_yield |
| 2013-12 | 1.526 | 1.454 | 0.150 | 0.098 | 13.440 | mfd_daily_yield |
| 2014-01 | 1.732 | 1.740 | 0.053 | 0.031 | 13.515 | mfd_daily_yield |
| 2014-02 | 1.637 | 1.633 | 0.035 | 0.021 | -5.522 | mfd_daily_yield |
| 2014-03 | 1.486 | 1.482 | 0.043 | 0.029 | -9.225 | mfd_daily_yield |
| 2014-04 | 1.395 | 1.399 | 0.033 | 0.024 | -6.114 | mfd_daily_yield |
| 2014-05 | 1.301 | 1.302 | 0.037 | 0.029 | -6.730 | mfd_daily_yield |
| 2014-06 | 1.218 | 1.240 | 0.055 | 0.045 | -6.403 | mfd_daily_yield |
| 2014-07 | 1.124 | 1.121 | 0.011 | 0.010 | -7.696 | mfd_daily_yield |
| 2014-08 | 1.117 | 1.117 | 0.010 | 0.009 | -0.627 | mfd_daily_yield |
| 2013-07 | 0.066 | 0.061 | 0.034 | 0.506 | — | total_purchase_turnover |
| 2013-08 | 0.039 | 0.035 | 0.016 | 0.414 | -41.828 | total_purchase_turnover |
| 2013-09 | 0.029 | 0.021 | 0.018 | 0.614 | -25.006 | total_purchase_turnover |
| 2013-10 | 0.028 | 0.031 | 0.013 | 0.459 | -4.836 | total_purchase_turnover |
| 2013-11 | 0.036 | 0.034 | 0.015 | 0.411 | 30.848 | total_purchase_turnover |
| 2013-12 | 0.031 | 0.028 | 0.010 | 0.339 | -15.313 | total_purchase_turnover |
| 2014-01 | 0.037 | 0.036 | 0.015 | 0.417 | 20.281 | total_purchase_turnover |
| 2014-02 | 0.025 | 0.023 | 0.013 | 0.520 | -30.664 | total_purchase_turnover |
| 2014-03 | 0.016 | 0.015 | 0.005 | 0.323 | -36.683 | total_purchase_turnover |
| 2014-04 | 0.013 | 0.014 | 0.004 | 0.314 | -16.811 | total_purchase_turnover |
| 2014-05 | 0.012 | 0.013 | 0.004 | 0.313 | -9.021 | total_purchase_turnover |
| 2014-06 | 0.012 | 0.012 | 0.003 | 0.283 | -3.048 | total_purchase_turnover |
| 2014-07 | 0.012 | 0.011 | 0.004 | 0.298 | 2.804 | total_purchase_turnover |
| 2014-08 | 0.013 | 0.013 | 0.003 | 0.254 | 4.010 | total_purchase_turnover |
| 2013-07 | 0.066 | 0.061 | 0.034 | 0.507 | — | direct_purchase_turnover |
| 2013-08 | 0.038 | 0.035 | 0.016 | 0.415 | -41.902 | direct_purchase_turnover |
| 2013-09 | 0.029 | 0.021 | 0.018 | 0.616 | -25.107 | direct_purchase_turnover |
| 2013-10 | 0.027 | 0.031 | 0.013 | 0.461 | -4.855 | direct_purchase_turnover |
| 2013-11 | 0.036 | 0.034 | 0.015 | 0.412 | 30.978 | direct_purchase_turnover |
| 2013-12 | 0.030 | 0.028 | 0.010 | 0.341 | -15.417 | direct_purchase_turnover |
| 2014-01 | 0.037 | 0.036 | 0.015 | 0.419 | 20.318 | direct_purchase_turnover |
| 2014-02 | 0.025 | 0.023 | 0.013 | 0.523 | -30.784 | direct_purchase_turnover |
| 2014-03 | 0.016 | 0.015 | 0.005 | 0.326 | -36.861 | direct_purchase_turnover |
| 2014-04 | 0.013 | 0.013 | 0.004 | 0.317 | -16.912 | direct_purchase_turnover |
| 2014-05 | 0.012 | 0.013 | 0.004 | 0.317 | -9.046 | direct_purchase_turnover |
| 2014-06 | 0.012 | 0.012 | 0.003 | 0.286 | -3.013 | direct_purchase_turnover |
| 2014-07 | 0.012 | 0.011 | 0.004 | 0.300 | 2.911 | direct_purchase_turnover |
| 2014-08 | 0.013 | 0.013 | 0.003 | 0.256 | 4.053 | direct_purchase_turnover |
| 2013-07 | 0.018 | 0.017 | 0.012 | 0.688 | — | total_redeem_turnover |
| 2013-08 | 0.020 | 0.021 | 0.009 | 0.444 | 11.773 | total_redeem_turnover |
| 2013-09 | 0.020 | 0.021 | 0.008 | 0.424 | -2.642 | total_redeem_turnover |
| 2013-10 | 0.015 | 0.015 | 0.007 | 0.504 | -24.837 | total_redeem_turnover |
| 2013-11 | 0.020 | 0.017 | 0.010 | 0.530 | 32.811 | total_redeem_turnover |
| 2013-12 | 0.018 | 0.018 | 0.006 | 0.359 | -9.511 | total_redeem_turnover |
| 2014-01 | 0.017 | 0.015 | 0.007 | 0.429 | -2.591 | total_redeem_turnover |
| 2014-02 | 0.014 | 0.015 | 0.007 | 0.526 | -18.997 | total_redeem_turnover |
| 2014-03 | 0.015 | 0.015 | 0.005 | 0.337 | 8.834 | total_redeem_turnover |
| 2014-04 | 0.011 | 0.012 | 0.003 | 0.274 | -25.460 | total_redeem_turnover |
| 2014-05 | 0.011 | 0.011 | 0.004 | 0.313 | -0.831 | total_redeem_turnover |
| 2014-06 | 0.014 | 0.013 | 0.005 | 0.364 | 27.889 | total_redeem_turnover |
| 2014-07 | 0.013 | 0.014 | 0.003 | 0.247 | -6.478 | total_redeem_turnover |
| 2014-08 | 0.012 | 0.012 | 0.004 | 0.297 | -7.653 | total_redeem_turnover |
| 2013-07 | 0.002 | 0.002 | 0.001 | 0.480 | — | consume_turnover |
| 2013-08 | 0.002 | 0.002 | 0.001 | 0.607 | 9.483 | consume_turnover |
| 2013-09 | 0.003 | 0.002 | 0.001 | 0.484 | 23.133 | consume_turnover |
| 2013-10 | 0.003 | 0.003 | 0.001 | 0.500 | 3.072 | consume_turnover |
| 2013-11 | 0.004 | 0.003 | 0.007 | 1.776 | 63.098 | consume_turnover |
| 2013-12 | 0.003 | 0.003 | 0.001 | 0.393 | -26.372 | consume_turnover |
| 2014-01 | 0.003 | 0.003 | 0.001 | 0.269 | -10.999 | consume_turnover |
| 2014-02 | 0.002 | 0.002 | 0.001 | 0.509 | -19.085 | consume_turnover |
| 2014-03 | 0.002 | 0.002 | 0.000 | 0.202 | -13.881 | consume_turnover |
| 2014-04 | 0.002 | 0.002 | 0.001 | 0.254 | 9.773 | consume_turnover |
| 2014-05 | 0.002 | 0.002 | 0.001 | 0.253 | 0.366 | consume_turnover |
| 2014-06 | 0.002 | 0.002 | 0.001 | 0.296 | 16.196 | consume_turnover |
| 2014-07 | 0.003 | 0.003 | 0.001 | 0.287 | 12.330 | consume_turnover |
| 2014-08 | 0.003 | 0.003 | 0.001 | 0.309 | 19.642 | consume_turnover |
| 2013-07 | 0.000 | 0.000 | 0.000 | — | — | tftocard_turnover |
| 2013-08 | 0.003 | 0.000 | 0.006 | 2.262 | inf | tftocard_turnover |
| 2013-09 | 0.010 | 0.009 | 0.007 | 0.686 | 245.660 | tftocard_turnover |
| 2013-10 | 0.008 | 0.007 | 0.005 | 0.729 | -23.736 | tftocard_turnover |
| 2013-11 | 0.011 | 0.009 | 0.007 | 0.634 | 47.603 | tftocard_turnover |
| 2013-12 | 0.011 | 0.010 | 0.005 | 0.489 | -0.065 | tftocard_turnover |
| 2014-01 | 0.012 | 0.010 | 0.006 | 0.554 | 5.466 | tftocard_turnover |
| 2014-02 | 0.010 | 0.009 | 0.006 | 0.645 | -15.831 | tftocard_turnover |
| 2014-03 | 0.011 | 0.010 | 0.005 | 0.424 | 14.756 | tftocard_turnover |
| 2014-04 | 0.007 | 0.008 | 0.003 | 0.355 | -34.751 | tftocard_turnover |
| 2014-05 | 0.008 | 0.008 | 0.003 | 0.379 | 1.739 | tftocard_turnover |
| 2014-06 | 0.010 | 0.009 | 0.005 | 0.462 | 33.954 | tftocard_turnover |
| 2014-07 | 0.009 | 0.009 | 0.003 | 0.308 | -12.099 | tftocard_turnover |
| 2014-08 | 0.008 | 0.007 | 0.003 | 0.415 | -14.548 | tftocard_turnover |
| 2013-07 | 0.002 | 0.002 | 0.001 | 0.526 | — | share_amt_share |
| 2013-08 | 0.004 | 0.004 | 0.001 | 0.421 | 60.164 | share_amt_share |
| 2013-09 | 0.006 | 0.006 | 0.002 | 0.446 | 59.385 | share_amt_share |
| 2013-10 | 0.007 | 0.004 | 0.006 | 0.928 | 20.484 | share_amt_share |
| 2013-11 | 0.004 | 0.004 | 0.002 | 0.372 | -39.139 | share_amt_share |
| 2013-12 | 0.005 | 0.005 | 0.002 | 0.301 | 27.921 | share_amt_share |
| 2014-01 | 0.006 | 0.005 | 0.004 | 0.744 | 9.661 | share_amt_share |
| 2014-02 | 0.010 | 0.007 | 0.010 | 0.977 | 75.277 | share_amt_share |
| 2014-03 | 0.010 | 0.009 | 0.003 | 0.335 | -1.049 | share_amt_share |
| 2014-04 | 0.011 | 0.010 | 0.004 | 0.363 | 14.114 | share_amt_share |
| 2014-05 | 0.012 | 0.010 | 0.004 | 0.352 | 2.360 | share_amt_share |
| 2014-06 | 0.011 | 0.010 | 0.003 | 0.309 | -5.381 | share_amt_share |
| 2014-07 | 0.010 | 0.010 | 0.003 | 0.287 | -10.553 | share_amt_share |
| 2014-08 | 0.009 | 0.009 | 0.003 | 0.303 | -5.310 | share_amt_share |
| 2013-07 | 0.734 | 0.751 | 0.109 | 0.148 | — | purchase_bal_amt_share |
| 2013-08 | 0.691 | 0.714 | 0.120 | 0.173 | -5.821 | purchase_bal_amt_share |
| 2013-09 | 0.577 | 0.595 | 0.123 | 0.213 | -16.565 | purchase_bal_amt_share |
| 2013-10 | 0.480 | 0.499 | 0.109 | 0.227 | -16.878 | purchase_bal_amt_share |
| 2013-11 | 0.446 | 0.436 | 0.132 | 0.295 | -7.017 | purchase_bal_amt_share |
| 2013-12 | 0.414 | 0.391 | 0.097 | 0.235 | -7.182 | purchase_bal_amt_share |
| 2014-01 | 0.294 | 0.282 | 0.098 | 0.332 | -28.963 | purchase_bal_amt_share |
| 2014-02 | 0.209 | 0.205 | 0.070 | 0.333 | -28.785 | purchase_bal_amt_share |
| 2014-03 | 0.325 | 0.308 | 0.083 | 0.257 | 55.011 | purchase_bal_amt_share |
| 2014-04 | 0.371 | 0.375 | 0.063 | 0.171 | 14.432 | purchase_bal_amt_share |
| 2014-05 | 0.351 | 0.320 | 0.075 | 0.213 | -5.538 | purchase_bal_amt_share |
| 2014-06 | 0.337 | 0.317 | 0.082 | 0.243 | -3.942 | purchase_bal_amt_share |
| 2014-07 | 0.359 | 0.349 | 0.090 | 0.252 | 6.429 | purchase_bal_amt_share |
| 2014-08 | 0.351 | 0.341 | 0.072 | 0.206 | -2.184 | purchase_bal_amt_share |
| 2013-07 | 0.264 | 0.247 | 0.108 | 0.411 | — | purchase_bank_amt_share |
| 2013-08 | 0.305 | 0.283 | 0.119 | 0.391 | 15.706 | purchase_bank_amt_share |
| 2013-09 | 0.418 | 0.398 | 0.121 | 0.290 | 36.857 | purchase_bank_amt_share |
| 2013-10 | 0.514 | 0.494 | 0.107 | 0.209 | 23.045 | purchase_bank_amt_share |
| 2013-11 | 0.550 | 0.558 | 0.131 | 0.238 | 7.062 | purchase_bank_amt_share |
| 2013-12 | 0.581 | 0.603 | 0.097 | 0.167 | 5.613 | purchase_bank_amt_share |
| 2014-01 | 0.700 | 0.714 | 0.098 | 0.139 | 20.546 | purchase_bank_amt_share |
| 2014-02 | 0.781 | 0.789 | 0.073 | 0.093 | 11.466 | purchase_bank_amt_share |
| 2014-03 | 0.665 | 0.679 | 0.084 | 0.126 | -14.741 | purchase_bank_amt_share |
| 2014-04 | 0.617 | 0.610 | 0.063 | 0.102 | -7.249 | purchase_bank_amt_share |
| 2014-05 | 0.638 | 0.670 | 0.073 | 0.115 | 3.288 | purchase_bank_amt_share |
| 2014-06 | 0.652 | 0.671 | 0.081 | 0.124 | 2.267 | purchase_bank_amt_share |
| 2014-07 | 0.632 | 0.639 | 0.091 | 0.144 | -3.144 | purchase_bank_amt_share |
| 2014-08 | 0.640 | 0.650 | 0.072 | 0.112 | 1.323 | purchase_bank_amt_share |
| 2013-07 | 0.144 | 0.128 | 0.089 | 0.614 | — | consume_amt_share |
| 2013-08 | 0.121 | 0.103 | 0.084 | 0.693 | -15.958 | consume_amt_share |
| 2013-09 | 0.143 | 0.126 | 0.067 | 0.472 | 17.638 | consume_amt_share |
| 2013-10 | 0.190 | 0.183 | 0.069 | 0.364 | 33.220 | consume_amt_share |
| 2013-11 | 0.198 | 0.159 | 0.135 | 0.682 | 4.136 | consume_amt_share |
| 2013-12 | 0.197 | 0.179 | 0.093 | 0.474 | -0.705 | consume_amt_share |
| 2014-01 | 0.181 | 0.178 | 0.070 | 0.386 | -7.945 | consume_amt_share |
| 2014-02 | 0.201 | 0.161 | 0.114 | 0.565 | 11.009 | consume_amt_share |
| 2014-03 | 0.142 | 0.141 | 0.055 | 0.390 | -29.405 | consume_amt_share |
| 2014-04 | 0.195 | 0.183 | 0.050 | 0.257 | 37.491 | consume_amt_share |
| 2014-05 | 0.196 | 0.182 | 0.041 | 0.211 | 0.752 | consume_amt_share |
| 2014-06 | 0.186 | 0.180 | 0.060 | 0.324 | -5.215 | consume_amt_share |
| 2014-07 | 0.211 | 0.204 | 0.051 | 0.243 | 13.542 | consume_amt_share |
| 2014-08 | 0.276 | 0.292 | 0.072 | 0.259 | 30.528 | consume_amt_share |
| 2013-07 | 0.856 | 0.872 | 0.089 | 0.104 | — | tftobal_amt_share |
| 2013-08 | 0.737 | 0.868 | 0.265 | 0.360 | -13.851 | tftobal_amt_share |
| 2013-09 | 0.387 | 0.399 | 0.154 | 0.398 | -47.563 | tftobal_amt_share |
| 2013-10 | 0.345 | 0.314 | 0.163 | 0.473 | -10.715 | tftobal_amt_share |
| 2013-11 | 0.247 | 0.228 | 0.129 | 0.525 | -28.560 | tftobal_amt_share |
| 2013-12 | 0.194 | 0.184 | 0.080 | 0.412 | -21.395 | tftobal_amt_share |
| 2014-01 | 0.167 | 0.174 | 0.041 | 0.247 | -13.765 | tftobal_amt_share |
| 2014-02 | 0.147 | 0.142 | 0.057 | 0.391 | -12.216 | tftobal_amt_share |
| 2014-03 | 0.135 | 0.129 | 0.047 | 0.345 | -7.779 | tftobal_amt_share |
| 2014-04 | 0.166 | 0.159 | 0.052 | 0.315 | 22.443 | tftobal_amt_share |
| 2014-05 | 0.149 | 0.132 | 0.050 | 0.335 | -10.004 | tftobal_amt_share |
| 2014-06 | 0.140 | 0.123 | 0.054 | 0.385 | -6.350 | tftobal_amt_share |
| 2014-07 | 0.137 | 0.135 | 0.039 | 0.284 | -1.834 | tftobal_amt_share |
| 2014-08 | 0.130 | 0.136 | 0.049 | 0.378 | -4.989 | tftobal_amt_share |
| 2013-07 | 0.000 | 0.000 | 0.000 | — | — | tftocard_amt_share |
| 2013-08 | 0.142 | 0.000 | 0.238 | 1.682 | inf | tftocard_amt_share |
| 2013-09 | 0.471 | 0.440 | 0.172 | 0.365 | 232.570 | tftocard_amt_share |
| 2013-10 | 0.465 | 0.465 | 0.181 | 0.389 | -1.274 | tftocard_amt_share |
| 2013-11 | 0.555 | 0.584 | 0.181 | 0.326 | 19.515 | tftocard_amt_share |
| 2013-12 | 0.610 | 0.609 | 0.116 | 0.190 | 9.748 | tftocard_amt_share |
| 2014-01 | 0.652 | 0.659 | 0.095 | 0.146 | 6.938 | tftocard_amt_share |
| 2014-02 | 0.652 | 0.676 | 0.136 | 0.209 | 0.075 | tftocard_amt_share |
| 2014-03 | 0.723 | 0.732 | 0.091 | 0.126 | 10.805 | tftocard_amt_share |
| 2014-04 | 0.639 | 0.652 | 0.070 | 0.110 | -11.556 | tftocard_amt_share |
| 2014-05 | 0.654 | 0.683 | 0.067 | 0.103 | 2.363 | tftocard_amt_share |
| 2014-06 | 0.674 | 0.699 | 0.099 | 0.146 | 3.012 | tftocard_amt_share |
| 2014-07 | 0.652 | 0.650 | 0.065 | 0.100 | -3.361 | tftocard_amt_share |
| 2014-08 | 0.594 | 0.597 | 0.078 | 0.131 | -8.858 | tftocard_amt_share |

</details>

Month-end AUM went from RMB 9.6m in July 2013 to 198.5m in February. It ranged from 199.5m to 223.9m in March–August while average recorded users rose from 9,126 to 12,352.

## 3. How credited interest is generated

The documented first-credit dates for deposits Mon through Sun are Wed, Thu, Fri, Sat, next Tue, next Wed and next Wed. For a credit dated Mon through Sun the latest eligible deposit is therefore 4, 4, 2, 2, 2, 2 or 3 calendar days back. The confirmation clock runs through statutory holidays. [Data dictionary](../../docs/02-数据说明.md) · [Competition FAQ, items 8 and 13–15](../../docs/04-FAQ.md)

**Empirical reconstruction.** Start from that user's closing balance on the cutoff date. Walk forward through yesterday. Whenever a closing balance is strictly below the previous close, replace the effective balance with that day's close. Unrecorded user-days carry a zero closing balance. Multiply the resulting fen balance by the **display day's** quoted yield, divide by 10,000, floor to whole fen per user, then sum. The drop test matters after deposits and withdrawals in the same confirmation window.

March–August gives 2,018,027/2,018,027 exact user-days. Daily aggregate MAPE is **0.0000000000%**, maximum error **0 fen**. The formula produces nonzero credits on 0 unrecorded user-days in the full calendar. This is retrospective reconstruction with observed balances and yields.

| period | rule | mismatches | max_user_abs_error_fen | exact_days | mape_pct | max_abs_error_fen |
|---|---|---|---|---|---|---|
| full | last_drop_integer_floor | 556 | 3458 | 425 | 0.46838407 | 29880 |
| Mar–Aug | last_drop_integer_floor | 0 | 0 | 184 | 0.00000000 | 0 |
| full | last_drop_binary_float_floor | 556 | 3458 | 425 | 0.46838407 | 29880 |
| Mar–Aug | last_drop_binary_float_floor | 0 | 0 | 184 | 0.00000000 | 0 |
| full | last_drop_half_up | 1036247 | 3458 | 0 | 0.66326960 | 29880 |
| Mar–Aug | last_drop_half_up | 726487 | 1 | 0 | 0.15213985 | 4328 |
| full | window_minimum_floor | 9038 | 13949 | 244 | 0.59065351 | 29880 |
| Mar–Aug | window_minimum_floor | 5595 | 13949 | 105 | 0.06836389 | 22624 |

The aggregate-only grid uses balance(t−k) × yield(t−l)/10,000 before rounding. Each set of 32 candidates uses identical dates, dropping the first four dates in the full grid. MAPE excludes zero actuals. Results below select the lowest MAPE separately for each weekday and period.

| period | dow | balance | k | l | days | mape_pct | max_abs_error_fen |
|---|---|---|---|---|---|---|---|
| Mar–Aug | All | total_yBalance | 2 | 0 | 184 | 1.886 | 140,889.945 |
| Mar–Aug | Mon | total_yBalance | 4 | 2 | 26 | 2.241 | 155,478.976 |
| Mar–Aug | Tue | total_tBalance | 1 | 3 | 26 | 2.769 | 188,975.973 |
| Mar–Aug | Wed | total_yBalance | 1 | 0 | 26 | 1.518 | 74,395.842 |
| Mar–Aug | Thu | total_yBalance | 2 | 0 | 26 | 1.478 | 80,824.268 |
| Mar–Aug | Fri | total_yBalance | 2 | 0 | 26 | 1.329 | 80,651.198 |
| Mar–Aug | Sat | total_yBalance | 2 | 0 | 27 | 1.136 | 69,383.093 |
| Mar–Aug | Sun | total_yBalance | 3 | 1 | 27 | 1.757 | 86,155.101 |
| full | All | total_yBalance | 2 | 0 | 423 | 2.257 | 150,549.149 |
| full | Mon | total_yBalance | 4 | 0 | 60 | 2.272 | 115,252.419 |
| full | Tue | total_yBalance | 4 | 3 | 60 | 2.698 | 167,757.258 |
| full | Wed | total_yBalance | 1 | 0 | 60 | 1.740 | 74,395.842 |
| full | Thu | total_yBalance | 2 | 0 | 60 | 1.354 | 80,824.268 |
| full | Fri | total_yBalance | 2 | 0 | 61 | 1.350 | 102,611.180 |
| full | Sat | total_yBalance | 2 | 0 | 61 | 1.144 | 69,383.093 |
| full | Sun | total_yBalance | 3 | 1 | 61 | 1.642 | 86,155.101 |

<details><summary>full · MAPE (%) for all 32 lag pairs and weekdays</summary>

| balance | k | l | All | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|---|---|---|
| total_tBalance | 1 | 0 | 3.778 | 5.439 | 6.403 | 3.079 | 2.776 | 2.715 | 2.310 | 3.767 |
| total_tBalance | 1 | 1 | 4.344 | 5.472 | 6.671 | 3.959 | 3.223 | 3.329 | 4.026 | 3.763 |
| total_tBalance | 1 | 2 | 4.576 | 5.454 | 6.012 | 4.032 | 4.245 | 3.598 | 3.209 | 5.507 |
| total_tBalance | 1 | 3 | 4.653 | 6.327 | 5.985 | 3.369 | 4.444 | 4.320 | 3.494 | 4.656 |
| total_tBalance | 2 | 0 | 2.729 | 4.638 | 4.804 | 1.740 | 1.774 | 1.623 | 1.541 | 3.018 |
| total_tBalance | 2 | 1 | 3.377 | 4.818 | 5.059 | 2.742 | 2.354 | 2.436 | 3.241 | 3.013 |
| total_tBalance | 2 | 2 | 3.657 | 4.800 | 4.374 | 3.068 | 3.348 | 2.786 | 2.494 | 4.742 |
| total_tBalance | 2 | 3 | 3.731 | 5.610 | 4.356 | 2.342 | 3.736 | 3.377 | 2.819 | 3.895 |
| total_tBalance | 3 | 0 | 2.257 | 3.870 | 4.019 | 1.853 | 1.354 | 1.350 | 1.144 | 2.245 |
| total_tBalance | 3 | 1 | 2.883 | 4.199 | 4.334 | 2.700 | 1.948 | 2.192 | 2.594 | 2.241 |
| total_tBalance | 3 | 2 | 3.187 | 4.181 | 3.773 | 3.302 | 2.742 | 2.541 | 1.835 | 3.953 |
| total_tBalance | 3 | 3 | 3.245 | 4.907 | 3.742 | 2.431 | 3.492 | 2.813 | 2.180 | 3.177 |
| total_tBalance | 4 | 0 | 2.433 | 3.077 | 3.350 | 2.279 | 2.635 | 2.212 | 1.851 | 1.649 |
| total_tBalance | 4 | 1 | 3.030 | 3.686 | 3.751 | 3.058 | 3.051 | 3.037 | 3.007 | 1.642 |
| total_tBalance | 4 | 2 | 3.294 | 3.665 | 3.159 | 3.677 | 3.797 | 3.330 | 2.263 | 3.183 |
| total_tBalance | 4 | 3 | 3.237 | 4.248 | 3.128 | 2.932 | 4.356 | 3.141 | 2.476 | 2.407 |
| total_yBalance | 1 | 0 | 2.729 | 4.638 | 4.804 | 1.740 | 1.774 | 1.623 | 1.541 | 3.018 |
| total_yBalance | 1 | 1 | 3.377 | 4.818 | 5.059 | 2.742 | 2.354 | 2.436 | 3.241 | 3.013 |
| total_yBalance | 1 | 2 | 3.657 | 4.800 | 4.374 | 3.068 | 3.348 | 2.786 | 2.494 | 4.742 |
| total_yBalance | 1 | 3 | 3.731 | 5.610 | 4.356 | 2.342 | 3.736 | 3.377 | 2.819 | 3.895 |
| total_yBalance | 2 | 0 | 2.257 | 3.870 | 4.019 | 1.853 | 1.354 | 1.350 | 1.144 | 2.245 |
| total_yBalance | 2 | 1 | 2.883 | 4.199 | 4.334 | 2.700 | 1.948 | 2.192 | 2.594 | 2.241 |
| total_yBalance | 2 | 2 | 3.187 | 4.181 | 3.773 | 3.302 | 2.742 | 2.541 | 1.835 | 3.953 |
| total_yBalance | 2 | 3 | 3.245 | 4.907 | 3.742 | 2.431 | 3.492 | 2.813 | 2.180 | 3.177 |
| total_yBalance | 3 | 0 | 2.433 | 3.077 | 3.350 | 2.279 | 2.635 | 2.212 | 1.851 | 1.649 |
| total_yBalance | 3 | 1 | 3.030 | 3.686 | 3.751 | 3.058 | 3.051 | 3.037 | 3.007 | 1.642 |
| total_yBalance | 3 | 2 | 3.294 | 3.665 | 3.159 | 3.677 | 3.797 | 3.330 | 2.263 | 3.183 |
| total_yBalance | 3 | 3 | 3.237 | 4.248 | 3.128 | 2.932 | 4.356 | 3.141 | 2.476 | 2.407 |
| total_yBalance | 4 | 0 | 2.845 | 2.272 | 2.822 | 2.755 | 3.212 | 3.657 | 3.104 | 2.087 |
| total_yBalance | 4 | 1 | 3.499 | 3.121 | 3.525 | 3.494 | 3.719 | 4.561 | 3.974 | 2.095 |
| total_yBalance | 4 | 2 | 3.657 | 3.099 | 2.718 | 4.001 | 4.333 | 4.654 | 3.450 | 3.338 |
| total_yBalance | 4 | 3 | 3.612 | 3.440 | 2.698 | 3.491 | 4.937 | 4.596 | 3.576 | 2.547 |

</details>

<details><summary>Mar–Aug · MAPE (%) for all 32 lag pairs and weekdays</summary>

| balance | k | l | All | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|---|---|---|
| total_tBalance | 1 | 0 | 1.904 | 2.620 | 2.948 | 1.581 | 1.528 | 1.489 | 1.235 | 1.951 |
| total_tBalance | 1 | 1 | 2.186 | 2.381 | 3.051 | 2.006 | 2.209 | 1.750 | 2.004 | 1.921 |
| total_tBalance | 1 | 2 | 2.379 | 2.346 | 2.794 | 2.139 | 2.721 | 2.049 | 1.914 | 2.694 |
| total_tBalance | 1 | 3 | 2.591 | 3.059 | 2.769 | 1.915 | 2.812 | 2.479 | 2.519 | 2.591 |
| total_tBalance | 2 | 0 | 1.894 | 2.680 | 3.038 | 1.518 | 1.511 | 1.338 | 1.299 | 1.894 |
| total_tBalance | 2 | 1 | 2.170 | 2.446 | 3.117 | 1.945 | 2.165 | 1.601 | 2.069 | 1.864 |
| total_tBalance | 2 | 2 | 2.351 | 2.410 | 2.827 | 2.038 | 2.678 | 1.896 | 1.975 | 2.638 |
| total_tBalance | 2 | 3 | 2.590 | 3.125 | 2.824 | 1.927 | 2.787 | 2.352 | 2.583 | 2.533 |
| total_tBalance | 3 | 0 | 1.886 | 2.621 | 3.099 | 1.608 | 1.478 | 1.329 | 1.136 | 1.958 |
| total_tBalance | 3 | 1 | 2.144 | 2.417 | 3.143 | 2.036 | 2.068 | 1.536 | 1.894 | 1.928 |
| total_tBalance | 3 | 2 | 2.328 | 2.381 | 2.885 | 2.127 | 2.560 | 1.860 | 1.783 | 2.704 |
| total_tBalance | 3 | 3 | 2.564 | 3.075 | 2.852 | 2.018 | 2.689 | 2.318 | 2.401 | 2.597 |
| total_tBalance | 4 | 0 | 1.907 | 2.687 | 3.041 | 1.669 | 1.566 | 1.379 | 1.260 | 1.780 |
| total_tBalance | 4 | 1 | 2.164 | 2.489 | 3.083 | 2.135 | 2.142 | 1.566 | 1.994 | 1.757 |
| total_tBalance | 4 | 2 | 2.333 | 2.452 | 2.835 | 2.203 | 2.638 | 1.880 | 1.808 | 2.531 |
| total_tBalance | 4 | 3 | 2.560 | 3.152 | 2.801 | 2.135 | 2.777 | 2.340 | 2.310 | 2.422 |
| total_yBalance | 1 | 0 | 1.894 | 2.680 | 3.038 | 1.518 | 1.511 | 1.338 | 1.299 | 1.894 |
| total_yBalance | 1 | 1 | 2.170 | 2.446 | 3.117 | 1.945 | 2.165 | 1.601 | 2.069 | 1.864 |
| total_yBalance | 1 | 2 | 2.351 | 2.410 | 2.827 | 2.038 | 2.678 | 1.896 | 1.975 | 2.638 |
| total_yBalance | 1 | 3 | 2.590 | 3.125 | 2.824 | 1.927 | 2.787 | 2.352 | 2.583 | 2.533 |
| total_yBalance | 2 | 0 | 1.886 | 2.621 | 3.099 | 1.608 | 1.478 | 1.329 | 1.136 | 1.958 |
| total_yBalance | 2 | 1 | 2.144 | 2.417 | 3.143 | 2.036 | 2.068 | 1.536 | 1.894 | 1.928 |
| total_yBalance | 2 | 2 | 2.328 | 2.381 | 2.885 | 2.127 | 2.560 | 1.860 | 1.783 | 2.704 |
| total_yBalance | 2 | 3 | 2.564 | 3.075 | 2.852 | 2.018 | 2.689 | 2.318 | 2.401 | 2.597 |
| total_yBalance | 3 | 0 | 1.907 | 2.687 | 3.041 | 1.669 | 1.566 | 1.379 | 1.260 | 1.780 |
| total_yBalance | 3 | 1 | 2.164 | 2.489 | 3.083 | 2.135 | 2.142 | 1.566 | 1.994 | 1.757 |
| total_yBalance | 3 | 2 | 2.333 | 2.452 | 2.835 | 2.203 | 2.638 | 1.880 | 1.808 | 2.531 |
| total_yBalance | 3 | 3 | 2.560 | 3.152 | 2.801 | 2.135 | 2.777 | 2.340 | 2.310 | 2.422 |
| total_yBalance | 4 | 0 | 1.942 | 2.490 | 3.108 | 1.613 | 1.645 | 1.462 | 1.487 | 1.814 |
| total_yBalance | 4 | 1 | 2.192 | 2.277 | 3.149 | 2.094 | 2.215 | 1.660 | 2.184 | 1.781 |
| total_yBalance | 4 | 2 | 2.355 | 2.241 | 2.883 | 2.146 | 2.724 | 2.001 | 1.965 | 2.535 |
| total_yBalance | 4 | 3 | 2.568 | 2.952 | 2.850 | 2.112 | 2.851 | 2.481 | 2.397 | 2.347 |

</details>

<details><summary>Five users across 14 consecutive dates, sorted by balance stratum (all amounts in fen)</summary>

| user_id | report_date | tBalance | direct_purchase_amt | total_redeem_amt | share_amt | effective_fen | yield_today | floor_fen |
|---|---|---|---|---|---|---|---|---|
| 1661 | 2014-08-11 | 6358 | 0 | 0 | 0 | 6358 | 1.1235 | 0 |
| 1661 | 2014-08-12 | 6358 | 0 | 0 | 0 | 6358 | 1.1146 | 0 |
| 1661 | 2014-08-13 | 6358 | 0 | 0 | 0 | 6358 | 1.1138 | 0 |
| 1661 | 2014-08-14 | 6358 | 0 | 0 | 0 | 6358 | 1.1367 | 0 |
| 1661 | 2014-08-15 | 6358 | 0 | 0 | 0 | 6358 | 1.1129 | 0 |
| 1661 | 2014-08-16 | 6358 | 0 | 0 | 0 | 6358 | 1.1128 | 0 |
| 1661 | 2014-08-17 | 6358 | 0 | 0 | 0 | 6358 | 1.1126 | 0 |
| 1661 | 2014-08-18 | 6358 | 0 | 0 | 0 | 6358 | 1.1122 | 0 |
| 1661 | 2014-08-19 | 6358 | 0 | 0 | 0 | 6358 | 1.1220 | 0 |
| 1661 | 2014-08-20 | 6358 | 0 | 0 | 0 | 6358 | 1.1240 | 0 |
| 1661 | 2014-08-21 | 6358 | 0 | 0 | 0 | 6358 | 1.1168 | 0 |
| 1661 | 2014-08-22 | 6358 | 0 | 0 | 0 | 6358 | 1.1040 | 0 |
| 1661 | 2014-08-23 | 6358 | 0 | 0 | 0 | 6358 | 1.0997 | 0 |
| 1661 | 2014-08-24 | 0 | 6091 | 12449 | 0 | 6358 | 1.0993 | 0 |
| 3933 | 2014-08-11 | 711404 | 0 | 0 | 79 | 711086 | 1.1235 | 79 |
| 3933 | 2014-08-12 | 711483 | 0 | 0 | 79 | 711167 | 1.1146 | 79 |
| 3933 | 2014-08-13 | 711562 | 0 | 0 | 79 | 711404 | 1.1138 | 79 |
| 3933 | 2014-08-14 | 711642 | 0 | 0 | 80 | 711483 | 1.1367 | 80 |
| 3933 | 2014-08-15 | 711721 | 0 | 0 | 79 | 711562 | 1.1129 | 79 |
| 3933 | 2014-08-16 | 1193720 | 505650 | 23730 | 79 | 711642 | 1.1128 | 79 |
| 3933 | 2014-08-17 | 1699853 | 506054 | 0 | 79 | 711642 | 1.1126 | 79 |
| 3933 | 2014-08-18 | 1699932 | 0 | 0 | 79 | 711642 | 1.1122 | 79 |
| 3933 | 2014-08-19 | 1700011 | 0 | 0 | 79 | 711721 | 1.1220 | 79 |
| 3933 | 2014-08-20 | 1700202 | 0 | 0 | 191 | 1699932 | 1.1240 | 191 |
| 3933 | 2014-08-21 | 1700391 | 0 | 0 | 189 | 1700011 | 1.1168 | 189 |
| 3933 | 2014-08-22 | 1988601 | 488023 | 200000 | 187 | 1700202 | 1.1040 | 187 |
| 3933 | 2014-08-23 | 1988787 | 0 | 0 | 186 | 1700391 | 1.0997 | 186 |
| 3933 | 2014-08-24 | 1988973 | 0 | 0 | 186 | 1700391 | 1.0993 | 186 |
| 5456 | 2014-08-11 | 102488 | 0 | 0 | 11 | 102444 | 1.1235 | 11 |
| 5456 | 2014-08-12 | 102499 | 0 | 0 | 11 | 102455 | 1.1146 | 11 |
| 5456 | 2014-08-13 | 102510 | 0 | 0 | 11 | 102488 | 1.1138 | 11 |
| 5456 | 2014-08-14 | 102521 | 0 | 0 | 11 | 102499 | 1.1367 | 11 |
| 5456 | 2014-08-15 | 102532 | 0 | 0 | 11 | 102510 | 1.1129 | 11 |
| 5456 | 2014-08-16 | 102543 | 0 | 0 | 11 | 102521 | 1.1128 | 11 |
| 5456 | 2014-08-17 | 102554 | 0 | 0 | 11 | 102521 | 1.1126 | 11 |
| 5456 | 2014-08-18 | 102565 | 0 | 0 | 11 | 102521 | 1.1122 | 11 |
| 5456 | 2014-08-19 | 102576 | 0 | 0 | 11 | 102532 | 1.1220 | 11 |
| 5456 | 2014-08-20 | 102587 | 0 | 0 | 11 | 102565 | 1.1240 | 11 |
| 5456 | 2014-08-21 | 102598 | 0 | 0 | 11 | 102576 | 1.1168 | 11 |
| 5456 | 2014-08-22 | 102609 | 0 | 0 | 11 | 102587 | 1.1040 | 11 |
| 5456 | 2014-08-23 | 1979033 | 1876513 | 100 | 11 | 102598 | 1.0997 | 11 |
| 5456 | 2014-08-24 | 1979044 | 0 | 0 | 11 | 102598 | 1.0993 | 11 |
| 14824 | 2014-08-11 | 484062 | 0 | 0 | 43 | 387330 | 1.1235 | 43 |
| 14824 | 2014-08-12 | 514176 | 30071 | 0 | 43 | 387330 | 1.1146 | 43 |
| 14824 | 2014-08-13 | 514229 | 0 | 0 | 53 | 484062 | 1.1138 | 53 |
| 14824 | 2014-08-14 | 514287 | 0 | 0 | 58 | 514176 | 1.1367 | 58 |
| 14824 | 2014-08-15 | 514344 | 0 | 0 | 57 | 514229 | 1.1129 | 57 |
| 14824 | 2014-08-16 | 514401 | 0 | 0 | 57 | 514287 | 1.1128 | 57 |
| 14824 | 2014-08-17 | 514458 | 0 | 0 | 57 | 514287 | 1.1126 | 57 |
| 14824 | 2014-08-18 | 514515 | 0 | 0 | 57 | 514287 | 1.1122 | 57 |
| 14824 | 2014-08-19 | 517777 | 4930 | 1725 | 57 | 514344 | 1.1220 | 57 |
| 14824 | 2014-08-20 | 517331 | 0 | 503 | 57 | 514515 | 1.1240 | 57 |
| 14824 | 2014-08-21 | 517388 | 0 | 0 | 57 | 517331 | 1.1168 | 57 |
| 14824 | 2014-08-22 | 517445 | 0 | 0 | 57 | 517331 | 1.1040 | 57 |
| 14824 | 2014-08-23 | 517501 | 0 | 0 | 56 | 517388 | 1.0997 | 56 |
| 14824 | 2014-08-24 | 517557 | 0 | 0 | 56 | 517388 | 1.0993 | 56 |
| 19958 | 2014-08-11 | 6587110 | 0 | 0 | 739 | 6586371 | 1.1235 | 739 |
| 19958 | 2014-08-12 | 6577859 | 0 | 9985 | 734 | 6586371 | 1.1146 | 734 |
| 19958 | 2014-08-13 | 6598930 | 20339 | 0 | 732 | 6577859 | 1.1138 | 732 |
| 19958 | 2014-08-14 | 6599677 | 0 | 0 | 747 | 6577859 | 1.1367 | 747 |
| 19958 | 2014-08-15 | 6600411 | 0 | 0 | 734 | 6598930 | 1.1129 | 734 |
| 19958 | 2014-08-16 | 6601145 | 0 | 0 | 734 | 6599677 | 1.1128 | 734 |
| 19958 | 2014-08-17 | 6601879 | 0 | 0 | 734 | 6599677 | 1.1126 | 734 |
| 19958 | 2014-08-18 | 6602613 | 0 | 0 | 734 | 6599677 | 1.1122 | 734 |
| 19958 | 2014-08-19 | 6603353 | 0 | 0 | 740 | 6600411 | 1.1220 | 740 |
| 19958 | 2014-08-20 | 6604095 | 0 | 0 | 742 | 6602613 | 1.1240 | 742 |
| 19958 | 2014-08-21 | 7603551 | 998719 | 0 | 737 | 6603353 | 1.1168 | 737 |
| 19958 | 2014-08-22 | 7604280 | 0 | 0 | 729 | 6604095 | 1.1040 | 729 |
| 19958 | 2014-08-23 | 7605116 | 0 | 0 | 836 | 7603551 | 1.0997 | 836 |
| 19958 | 2014-08-24 | 7605951 | 0 | 0 | 835 | 7603551 | 1.0993 | 835 |

</details>

The extract is left-censored. Under zero initialization, the only mismatch dates are 2013-07-01 (272 user-days), 2013-07-02 (284 user-days). Their confirmation windows reach into June. Opening balances reveal pre-existing holdings, but the preceding daily closes needed to reconstruct confirmed balances are unavailable.

<details><summary>Integer-floor counterexamples (first 20 raw rows)</summary>

| user_id | report_date | share_amt | effective_fen | predicted_fen |
|---|---|---|---|---|
| 332 | 2013-07-02 | 317 | 0 | 0 |
| 332 | 2013-07-01 | 323 | 0 | 0 |
| 987 | 2013-07-01 | 2 | 0 | 0 |
| 987 | 2013-07-02 | 2 | 0 | 0 |
| 1356 | 2013-07-02 | 2 | 0 | 0 |
| 1356 | 2013-07-01 | 2 | 0 | 0 |
| 1753 | 2013-07-02 | 40 | 0 | 0 |
| 1753 | 2013-07-01 | 41 | 0 | 0 |
| 1990 | 2013-07-01 | 1 | 0 | 0 |
| 1990 | 2013-07-02 | 1 | 0 | 0 |
| 2032 | 2013-07-01 | 126 | 0 | 0 |
| 2032 | 2013-07-02 | 123 | 0 | 0 |
| 2257 | 2013-07-02 | 7 | 0 | 0 |
| 2257 | 2013-07-01 | 7 | 0 | 0 |
| 3201 | 2013-07-02 | 645 | 0 | 0 |
| 3201 | 2013-07-01 | 658 | 0 | 0 |
| 3773 | 2013-07-01 | 181 | 0 | 0 |
| 3773 | 2013-07-02 | 324 | 0 | 0 |
| 4085 | 2013-07-01 | 31 | 0 | 0 |
| 4085 | 2013-07-02 | 185 | 0 | 0 |

</details>

## 4. Outliers, whales and balance tiers

Ranks use absolute deviation from the median of the same weekday 7, 14, 21 and 28 days earlier. Counts use the same four-day reference. Positive total purchase includes interest-only accounts. Top-user columns are percentages of the day's target. August 27 is shown with its actual rank in both series.

<details><summary>Purchase anomalies and August 27</summary>

| date | rank | abs_deviation | users | usual_users | direct_users | usual_direct_users | top1_pct | top5_pct | top20_pct | RMB_m |
|---|---|---|---|---|---|---|---|---|---|---|
| 2014-08-01 | 1 | 0.795 | 7736 | 7,657.000 | 615 | 590.000 | 9.443 | 20.175 | 40.015 | 3.749 |
| 2014-05-04 | 2 | 0.793 | 7309 | 7,170.000 | 590 | 474.500 | 3.017 | 10.944 | 35.075 | 3.031 |
| 2014-06-08 | 3 | 0.730 | 7495 | 7,441.000 | 468 | 468.000 | 30.302 | 46.963 | 64.214 | 3.022 |
| 2014-08-31 | 4 | 0.699 | 7935 | 7,745.500 | 495 | 484.000 | 35.789 | 43.181 | 58.980 | 2.751 |
| 2014-08-05 | 5 | 0.676 | 7666 | 7,628.000 | 693 | 612.500 | 7.925 | 21.810 | 41.625 | 3.948 |
| 2014-05-10 | 6 | 0.584 | 7370 | 7,276.000 | 488 | 474.000 | 20.682 | 36.397 | 55.787 | 2.872 |
| 2014-06-02 | 7 | 0.528 | 7444 | 7,377.000 | 445 | 657.500 | 3.714 | 15.955 | 38.075 | 1.582 |
| 2014-05-20 | 8 | 0.505 | 7459 | 7,250.000 | 662 | 597.500 | 21.649 | 41.464 | 57.655 | 4.540 |
| 2014-08-10 | 9 | 0.482 | 7711 | 7,648.000 | 492 | 477.000 | 21.052 | 34.528 | 55.569 | 2.595 |
| 2014-05-02 | 10 | 0.475 | 7307 | 7,198.000 | 426 | 587.500 | 4.015 | 19.576 | 50.162 | 1.253 |
| 2014-04-07 | 11 | 0.466 | 7011 | 6,726.500 | 493 | 649.500 | 4.971 | 14.370 | 35.011 | 1.969 |
| 2014-05-01 | 12 | 0.464 | 7315 | 7,189.000 | 479 | 608.000 | 5.206 | 16.142 | 44.208 | 1.930 |
| 2014-04-19 | 13 | 0.455 | 7251 | 7,009.500 | 489 | 461.500 | 37.360 | 45.955 | 62.820 | 2.687 |
| 2014-07-21 | 14 | 0.435 | 7641 | 7,592.500 | 598 | 661.500 | 26.777 | 39.690 | 55.402 | 3.781 |
| 2014-03-27 | 15 | 0.425 | 6944 | 6,539.000 | 543 | 617.000 | 9.977 | 22.441 | 43.874 | 2.662 |
| 2014-08-27 | 123 | 0.098 | 7940 | 7,764.500 | 626 | 606.500 | 5.524 | 13.986 | 36.836 | 3.022 |

</details>

<details><summary>Redeem anomalies and August 27</summary>

| date | rank | abs_deviation | users | usual_users | top1_pct | top5_pct | top20_pct | RMB_m |
|---|---|---|---|---|---|---|---|---|
| 2014-05-04 | 1 | 1.431 | 956 | 838.500 | 6.709 | 23.679 | 54.603 | 4.132 |
| 2014-06-22 | 2 | 1.263 | 909 | 854.000 | 10.278 | 40.890 | 67.263 | 3.613 |
| 2014-03-16 | 3 | 0.945 | 697 | 688.000 | 21.341 | 59.263 | 81.600 | 3.906 |
| 2014-03-11 | 4 | 0.902 | 788 | 729.000 | 19.969 | 53.722 | 73.881 | 4.960 |
| 2014-08-31 | 5 | 0.778 | 1031 | 865.000 | 16.786 | 23.664 | 46.564 | 2.929 |
| 2014-03-15 | 6 | 0.765 | 746 | 750.500 | 11.201 | 30.767 | 63.472 | 2.428 |
| 2014-08-27 | 7 | 0.758 | 1086 | 971.000 | 14.855 | 37.449 | 60.328 | 4.682 |
| 2014-06-16 | 8 | 0.751 | 1060 | 976.000 | 20.500 | 49.967 | 67.978 | 4.923 |
| 2014-03-01 | 9 | 0.649 | 898 | 507.500 | 6.973 | 24.028 | 52.514 | 2.113 |
| 2014-06-29 | 10 | 0.636 | 973 | 854.000 | 10.517 | 34.038 | 61.314 | 2.612 |
| 2014-06-17 | 11 | 0.621 | 1100 | 978.500 | 11.101 | 31.173 | 55.974 | 5.026 |
| 2014-04-07 | 12 | 0.589 | 797 | 895.000 | 13.379 | 25.450 | 54.013 | 1.770 |
| 2014-06-14 | 13 | 0.574 | 842 | 805.000 | 13.676 | 35.633 | 64.853 | 2.299 |
| 2014-05-28 | 14 | 0.563 | 1010 | 933.500 | 14.108 | 31.393 | 52.818 | 4.159 |
| 2014-06-21 | 15 | 0.537 | 916 | 830.000 | 27.431 | 38.247 | 58.990 | 2.310 |

</details>

| target | over_RMB | pooled_pct | avg_daily_pct | median_daily_pct | max_daily_pct | nonzero_days |
|---|---|---|---|---|---|---|
| purchase | 50000 | 24.390 | 22.267 | 20.768 | 53.727 | 183 |
| purchase | 100000 | 12.862 | 11.191 | 9.632 | 40.353 | 140 |
| purchase | 500000 | 3.541 | 2.715 | 0.000 | 37.360 | 22 |
| purchase | 1000000 | 0.397 | 0.349 | 0.000 | 37.360 | 2 |
| redeem | 50000 | 39.411 | 36.078 | 35.686 | 77.361 | 184 |
| redeem | 100000 | 24.559 | 21.436 | 20.017 | 62.272 | 172 |
| redeem | 500000 | 4.961 | 3.530 | 0.000 | 52.905 | 29 |
| redeem | 1000000 | 0.995 | 0.663 | 0.000 | 35.527 | 5 |

| target | covariance_allocation_pct | standalone_var_pct | variance_removed_pct |
|---|---|---|---|
| purchase | 31.541 | 20.374 | 42.708 |
| redeem | 56.668 | 43.614 | 69.722 |

Covariance allocation uses Cov(large, total)/Var(total) and allocates half the cross term to each group. Standalone variance uses Var(large)/Var(total). Removing large user-days also removes their covariance with the remaining flows. These descriptive quantities can differ in sign and size. The ledger aggregates all of a user's transactions within a day.

Tier boundaries use closing RMB balances and include each upper bound. Pooled AUM weights balance-days.

| period | closing_balance_RMB_tier | AUM_pct | purchase_pct | redeem_pct |
|---|---|---|---|---|
| Mar–Aug | zero | 0.000 | 1.033 | 9.809 |
| Mar–Aug | 0_1k | 0.389 | 2.489 | 9.484 |
| Mar–Aug | 1k_10k | 4.375 | 11.348 | 21.974 |
| Mar–Aug | 10k_50k | 20.990 | 29.567 | 25.288 |
| Mar–Aug | 50k_200k | 40.754 | 33.840 | 21.819 |
| Mar–Aug | over_200k | 33.493 | 21.724 | 11.626 |
| full | zero | 0.000 | 0.924 | 9.926 |
| full | 0_1k | 0.416 | 2.094 | 9.592 |
| full | 1k_10k | 4.734 | 10.594 | 21.399 |
| full | 10k_50k | 21.904 | 28.924 | 25.791 |
| full | 50k_200k | 40.727 | 34.735 | 22.063 |
| full | over_200k | 32.219 | 22.730 | 11.230 |

## 5. Statutory calendar, weekday, month position and holiday response

The full calendar covers July 2013 through September 2014. Ordinary weekends, official holiday blocks and makeup workdays are classified separately. The training panel ends August 31. [2013 State Council notice](https://www.sport.gov.cn/bgt/n4962/c649722/content.html) · [2014 State Council notice](https://news.12371.cn/2013/12/11/ARTI1386760358794980.shtml)

Each flow uses its own local median. Centered windows span t−14…t+14 and trailing windows span t−28…t−1, with at least seven usable days. Both omit holidays and makeup days. The normal weekday factor is the median of actual/trend on ordinary dates of that weekday. Only the trailing trend is past-only; period-wide factors here are descriptive.

<details><summary>Weekday multipliers · center29 · all four regimes and nine components</summary>

| period | dow | Purchase | Redeem | Direct | Wallet | Bank | Interest | Consume | To wallet | To card |
|---|---|---|---|---|---|---|---|---|---|---|
| Ramp | Mon | 1.240 | 1.323 | 1.242 | 1.238 | 1.248 | 0.974 | 1.190 | 1.263 | 1.340 |
| Ramp | Tue | 1.130 | 1.063 | 1.131 | 1.269 | 1.142 | 0.998 | 1.056 | 1.085 | 1.075 |
| Ramp | Wed | 1.039 | 1.093 | 1.039 | 0.967 | 1.100 | 1.000 | 1.006 | 1.227 | 1.098 |
| Ramp | Thu | 1.013 | 1.144 | 1.013 | 1.007 | 1.026 | 1.000 | 1.004 | 0.993 | 1.076 |
| Ramp | Fri | 0.927 | 0.996 | 0.926 | 0.883 | 0.996 | 1.005 | 0.986 | 1.088 | 0.847 |
| Ramp | Sat | 0.637 | 0.592 | 0.635 | 0.588 | 0.725 | 1.008 | 0.893 | 0.640 | 0.679 |
| Ramp | Sun | 0.760 | 0.690 | 0.759 | 0.799 | 0.709 | 0.998 | 0.812 | 0.739 | 0.885 |
| Mar–Aug | Mon | 1.200 | 1.232 | 1.202 | 1.160 | 1.218 | 0.997 | 1.086 | 1.259 | 1.262 |
| Mar–Aug | Tue | 1.102 | 1.158 | 1.104 | 1.135 | 1.078 | 0.989 | 1.093 | 1.049 | 1.188 |
| Mar–Aug | Wed | 1.106 | 1.087 | 1.107 | 1.298 | 1.092 | 1.001 | 1.010 | 1.090 | 1.113 |
| Mar–Aug | Thu | 1.128 | 1.008 | 1.130 | 1.313 | 1.085 | 1.002 | 1.086 | 1.065 | 1.006 |
| Mar–Aug | Fri | 0.898 | 0.973 | 0.897 | 0.832 | 0.959 | 1.004 | 1.028 | 1.013 | 0.971 |
| Mar–Aug | Sat | 0.669 | 0.636 | 0.665 | 0.696 | 0.641 | 1.003 | 0.829 | 0.907 | 0.583 |
| Mar–Aug | Sun | 0.653 | 0.688 | 0.650 | 0.695 | 0.658 | 0.995 | 0.806 | 0.831 | 0.657 |
| Apr–Aug | Mon | 1.198 | 1.225 | 1.199 | 1.096 | 1.225 | 0.999 | 1.078 | 1.232 | 1.199 |
| Apr–Aug | Tue | 1.082 | 1.158 | 1.083 | 1.112 | 1.078 | 0.991 | 1.093 | 1.049 | 1.188 |
| Apr–Aug | Wed | 1.106 | 1.075 | 1.107 | 1.341 | 1.092 | 1.001 | 1.034 | 0.986 | 1.070 |
| Apr–Aug | Thu | 1.128 | 1.000 | 1.130 | 1.313 | 1.124 | 1.002 | 1.103 | 1.162 | 1.006 |
| Apr–Aug | Fri | 0.895 | 0.961 | 0.894 | 0.832 | 0.920 | 1.003 | 1.028 | 1.055 | 0.923 |
| Apr–Aug | Sat | 0.671 | 0.654 | 0.667 | 0.698 | 0.640 | 1.000 | 0.813 | 0.956 | 0.603 |
| Apr–Aug | Sun | 0.635 | 0.675 | 0.631 | 0.707 | 0.657 | 0.995 | 0.807 | 0.831 | 0.625 |
| Jun–Aug | Mon | 1.292 | 1.241 | 1.295 | 1.172 | 1.278 | 0.999 | 1.048 | 1.103 | 1.380 |
| Jun–Aug | Tue | 1.031 | 1.196 | 1.031 | 1.123 | 1.000 | 0.992 | 1.168 | 1.047 | 1.263 |
| Jun–Aug | Wed | 1.121 | 1.108 | 1.122 | 1.346 | 1.092 | 1.001 | 1.015 | 0.967 | 1.184 |
| Jun–Aug | Thu | 1.126 | 1.008 | 1.127 | 1.186 | 1.168 | 1.005 | 1.254 | 1.162 | 1.006 |
| Jun–Aug | Fri | 0.945 | 0.961 | 0.944 | 0.849 | 0.979 | 1.002 | 1.068 | 1.155 | 0.971 |
| Jun–Aug | Sat | 0.673 | 0.799 | 0.669 | 0.731 | 0.669 | 1.001 | 0.822 | 0.981 | 0.755 |
| Jun–Aug | Sun | 0.711 | 0.687 | 0.708 | 0.758 | 0.693 | 0.995 | 0.758 | 0.831 | 0.674 |

</details>

<details><summary>Weekday multipliers · trailing28 · all four regimes and nine components</summary>

| period | dow | Purchase | Redeem | Direct | Wallet | Bank | Interest | Consume | To wallet | To card |
|---|---|---|---|---|---|---|---|---|---|---|
| Ramp | Mon | 1.565 | 1.599 | 1.567 | 1.712 | 1.579 | 1.293 | 1.542 | 1.482 | 1.747 |
| Ramp | Tue | 1.501 | 1.393 | 1.501 | 1.579 | 1.513 | 1.279 | 1.410 | 1.240 | 1.468 |
| Ramp | Wed | 1.292 | 1.374 | 1.293 | 1.128 | 1.417 | 1.295 | 1.329 | 1.379 | 1.626 |
| Ramp | Thu | 1.293 | 1.365 | 1.293 | 1.151 | 1.361 | 1.314 | 1.292 | 1.059 | 1.436 |
| Ramp | Fri | 1.154 | 1.264 | 1.152 | 1.012 | 1.296 | 1.338 | 1.227 | 1.242 | 1.051 |
| Ramp | Sat | 0.729 | 0.837 | 0.727 | 0.695 | 0.896 | 1.306 | 1.076 | 0.753 | 0.853 |
| Ramp | Sun | 0.869 | 0.845 | 0.868 | 0.908 | 0.889 | 1.289 | 1.087 | 0.758 | 0.844 |
| Mar–Aug | Mon | 1.122 | 1.241 | 1.123 | 1.144 | 1.090 | 0.988 | 1.144 | 1.281 | 1.279 |
| Mar–Aug | Tue | 1.053 | 1.099 | 1.053 | 1.128 | 1.011 | 0.976 | 1.166 | 1.058 | 1.136 |
| Mar–Aug | Wed | 1.072 | 1.069 | 1.073 | 1.228 | 1.068 | 0.989 | 1.081 | 1.111 | 1.037 |
| Mar–Aug | Thu | 1.091 | 0.991 | 1.092 | 1.364 | 0.997 | 0.991 | 1.129 | 1.100 | 0.972 |
| Mar–Aug | Fri | 0.799 | 0.932 | 0.798 | 0.815 | 0.845 | 0.992 | 1.066 | 0.975 | 0.888 |
| Mar–Aug | Sat | 0.621 | 0.615 | 0.618 | 0.644 | 0.614 | 0.993 | 0.828 | 0.816 | 0.569 |
| Mar–Aug | Sun | 0.610 | 0.645 | 0.606 | 0.692 | 0.627 | 0.986 | 0.877 | 0.773 | 0.627 |
| Apr–Aug | Mon | 1.213 | 1.213 | 1.215 | 1.086 | 1.186 | 0.987 | 1.118 | 1.129 | 1.221 |
| Apr–Aug | Tue | 1.060 | 1.099 | 1.061 | 1.089 | 1.079 | 0.975 | 1.169 | 1.058 | 1.136 |
| Apr–Aug | Wed | 1.100 | 1.049 | 1.101 | 1.277 | 1.086 | 0.987 | 1.116 | 0.916 | 1.001 |
| Apr–Aug | Thu | 1.096 | 0.988 | 1.097 | 1.364 | 1.047 | 0.990 | 1.190 | 1.147 | 0.965 |
| Apr–Aug | Fri | 0.828 | 0.928 | 0.827 | 0.826 | 0.883 | 0.992 | 1.087 | 0.985 | 0.854 |
| Apr–Aug | Sat | 0.633 | 0.624 | 0.631 | 0.654 | 0.623 | 0.988 | 0.847 | 0.847 | 0.572 |
| Apr–Aug | Sun | 0.610 | 0.620 | 0.607 | 0.707 | 0.643 | 0.982 | 0.883 | 0.775 | 0.576 |
| Jun–Aug | Mon | 1.270 | 1.250 | 1.273 | 1.151 | 1.279 | 0.987 | 1.087 | 1.017 | 1.377 |
| Jun–Aug | Tue | 1.054 | 1.173 | 1.054 | 1.095 | 1.011 | 0.973 | 1.329 | 1.101 | 1.272 |
| Jun–Aug | Wed | 1.100 | 1.085 | 1.102 | 1.255 | 1.098 | 0.986 | 1.049 | 0.849 | 1.126 |
| Jun–Aug | Thu | 1.051 | 1.008 | 1.052 | 1.079 | 1.085 | 0.990 | 1.292 | 1.147 | 0.965 |
| Jun–Aug | Fri | 0.976 | 0.932 | 0.977 | 0.826 | 0.959 | 0.991 | 1.087 | 1.097 | 0.854 |
| Jun–Aug | Sat | 0.672 | 0.801 | 0.669 | 0.714 | 0.623 | 0.988 | 0.859 | 0.965 | 0.719 |
| Jun–Aug | Sun | 0.697 | 0.620 | 0.695 | 0.761 | 0.679 | 0.982 | 0.783 | 0.775 | 0.613 |

</details>

Month-position factors are medians of actual/(trend × weekday factor) on ordinary dates. Month-end −1 is the last calendar date, −5 is four days earlier. Small day counts matter, especially on the 31st.

<details><summary>Mar–Aug · all 31 days and five distances from month-end</summary>

| axis | day | Purchase | Redeem | Direct | Wallet | Bank | Interest | Consume | To wallet | To card | n (purchase) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DOM | 1 | 1.349 | 1.053 | 1.352 | 1.372 | 1.543 | 1.003 | 1.237 | 1.164 | 0.913 | 4 |
| DOM | 2 | 1.096 | 1.043 | 1.098 | 1.285 | 1.041 | 0.993 | 1.132 | 1.159 | 0.982 | 4 |
| DOM | 3 | 1.035 | 1.000 | 1.036 | 1.166 | 0.995 | 0.995 | 0.977 | 1.105 | 0.933 | 5 |
| DOM | 4 | 0.947 | 0.949 | 0.947 | 0.756 | 1.028 | 0.997 | 0.992 | 0.991 | 0.877 | 5 |
| DOM | 5 | 1.080 | 0.934 | 1.081 | 0.944 | 1.169 | 1.003 | 1.226 | 1.077 | 0.880 | 5 |
| DOM | 6 | 1.167 | 0.998 | 1.169 | 1.163 | 1.061 | 1.000 | 1.000 | 0.999 | 1.025 | 5 |
| DOM | 7 | 0.977 | 0.906 | 0.977 | 1.051 | 1.077 | 0.999 | 0.958 | 1.157 | 0.836 | 5 |
| DOM | 8 | 1.075 | 0.937 | 1.075 | 0.811 | 1.144 | 1.002 | 0.966 | 1.042 | 0.903 | 6 |
| DOM | 9 | 1.044 | 0.993 | 1.045 | 1.038 | 0.996 | 1.005 | 0.973 | 0.876 | 0.984 | 6 |
| DOM | 10 | 1.151 | 0.992 | 1.152 | 1.189 | 1.210 | 1.006 | 1.150 | 1.117 | 0.929 | 6 |
| DOM | 11 | 1.024 | 0.978 | 1.024 | 0.937 | 1.032 | 1.003 | 1.026 | 0.845 | 0.904 | 6 |
| DOM | 12 | 0.940 | 0.877 | 0.940 | 0.969 | 0.948 | 1.002 | 0.892 | 0.993 | 0.855 | 6 |
| DOM | 13 | 0.905 | 1.034 | 0.904 | 0.864 | 0.932 | 1.005 | 1.036 | 0.865 | 1.039 | 6 |
| DOM | 14 | 0.924 | 1.076 | 0.923 | 0.983 | 0.923 | 1.006 | 0.853 | 0.956 | 1.168 | 6 |
| DOM | 15 | 1.150 | 0.921 | 1.152 | 1.046 | 1.170 | 1.004 | 0.749 | 0.792 | 0.995 | 6 |
| DOM | 16 | 1.220 | 1.224 | 1.223 | 1.090 | 1.261 | 1.007 | 0.899 | 0.868 | 1.369 | 6 |
| DOM | 17 | 0.900 | 1.038 | 0.899 | 0.751 | 0.990 | 0.996 | 0.821 | 1.097 | 0.988 | 6 |
| DOM | 18 | 0.999 | 0.876 | 0.999 | 0.926 | 1.010 | 0.995 | 0.917 | 1.038 | 0.856 | 6 |
| DOM | 19 | 1.018 | 0.914 | 1.018 | 1.326 | 0.946 | 1.004 | 0.843 | 1.147 | 0.893 | 6 |
| DOM | 20 | 1.058 | 0.923 | 1.059 | 1.136 | 1.014 | 1.009 | 0.908 | 0.931 | 0.921 | 6 |
| DOM | 21 | 0.983 | 0.894 | 0.982 | 1.019 | 0.979 | 1.005 | 1.011 | 0.822 | 0.882 | 6 |
| DOM | 22 | 0.940 | 0.899 | 0.939 | 1.167 | 0.926 | 1.006 | 1.071 | 0.903 | 0.900 | 6 |
| DOM | 23 | 0.867 | 0.985 | 0.865 | 0.867 | 0.837 | 1.005 | 1.061 | 1.001 | 0.997 | 6 |
| DOM | 24 | 0.855 | 1.129 | 0.853 | 0.948 | 0.848 | 1.001 | 0.938 | 0.791 | 1.259 | 6 |
| DOM | 25 | 0.905 | 1.014 | 0.904 | 0.902 | 0.891 | 0.999 | 1.219 | 1.112 | 1.008 | 6 |
| DOM | 26 | 0.909 | 1.138 | 0.908 | 0.947 | 0.822 | 0.996 | 1.063 | 0.825 | 1.272 | 6 |
| DOM | 27 | 0.950 | 1.137 | 0.949 | 0.892 | 0.794 | 1.000 | 0.909 | 1.101 | 1.214 | 6 |
| DOM | 28 | 0.863 | 1.343 | 0.862 | 0.944 | 0.874 | 0.997 | 1.199 | 0.887 | 1.370 | 6 |
| DOM | 29 | 0.959 | 1.097 | 0.960 | 0.953 | 0.949 | 0.992 | 0.991 | 1.003 | 1.104 | 6 |
| DOM | 30 | 0.968 | 1.168 | 0.968 | 0.890 | 0.970 | 0.997 | 1.120 | 1.198 | 1.170 | 6 |
| DOM | 31 | 1.067 | 1.220 | 1.068 | 1.270 | 1.014 | 0.989 | 1.100 | 1.086 | 1.316 | 3 |
| month_end | -5 | 0.950 | 1.098 | 0.949 | 0.892 | 0.888 | 0.997 | 1.050 | 0.905 | 1.214 | 6 |
| month_end | -4 | 0.845 | 1.277 | 0.843 | 0.852 | 0.855 | 0.999 | 0.893 | 1.063 | 1.370 | 6 |
| month_end | -3 | 0.894 | 1.083 | 0.894 | 1.036 | 0.877 | 0.993 | 1.058 | 1.003 | 1.104 | 6 |
| month_end | -2 | 0.981 | 1.182 | 0.982 | 1.016 | 1.032 | 0.996 | 1.046 | 1.170 | 1.186 | 6 |
| month_end | -1 | 1.067 | 1.167 | 1.068 | 0.856 | 1.014 | 0.991 | 1.255 | 1.099 | 1.206 | 5 |

</details>

<details><summary>Full · all 31 days and five distances from month-end</summary>

| axis | day | Purchase | Redeem | Direct | Wallet | Bank | Interest | Consume | To wallet | To card | n (purchase) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DOM | 1 | 1.332 | 1.194 | 1.334 | 1.361 | 1.482 | 0.998 | 1.192 | 1.212 | 1.096 | 9 |
| DOM | 2 | 1.115 | 1.058 | 1.116 | 1.305 | 1.295 | 0.999 | 1.024 | 1.078 | 0.918 | 10 |
| DOM | 3 | 1.010 | 1.089 | 1.010 | 1.178 | 1.033 | 0.990 | 1.024 | 1.272 | 0.924 | 11 |
| DOM | 4 | 1.076 | 0.935 | 1.078 | 0.821 | 1.000 | 0.998 | 0.998 | 0.641 | 0.931 | 11 |
| DOM | 5 | 1.057 | 0.916 | 1.059 | 0.930 | 1.224 | 1.000 | 1.051 | 0.997 | 1.015 | 11 |
| DOM | 6 | 1.144 | 0.996 | 1.146 | 1.096 | 1.103 | 1.000 | 0.929 | 1.038 | 0.931 | 11 |
| DOM | 7 | 1.087 | 0.986 | 1.089 | 0.984 | 1.082 | 1.000 | 0.988 | 1.165 | 0.882 | 12 |
| DOM | 8 | 1.148 | 1.166 | 1.151 | 0.884 | 1.110 | 0.997 | 1.001 | 0.943 | 1.068 | 13 |
| DOM | 9 | 0.931 | 1.000 | 0.930 | 0.963 | 0.965 | 0.999 | 1.061 | 0.803 | 0.960 | 14 |
| DOM | 10 | 1.056 | 1.093 | 1.057 | 0.988 | 1.165 | 1.004 | 1.087 | 1.203 | 1.029 | 14 |
| DOM | 11 | 1.100 | 0.902 | 1.102 | 1.468 | 0.939 | 0.999 | 1.019 | 0.796 | 0.895 | 14 |
| DOM | 12 | 0.962 | 1.133 | 0.962 | 1.091 | 0.920 | 0.997 | 1.139 | 1.131 | 1.224 | 13 |
| DOM | 13 | 0.984 | 1.000 | 0.984 | 0.984 | 1.008 | 0.998 | 1.143 | 1.036 | 0.972 | 14 |
| DOM | 14 | 0.968 | 0.875 | 0.969 | 1.015 | 0.873 | 1.002 | 0.896 | 0.918 | 0.887 | 14 |
| DOM | 15 | 0.985 | 0.883 | 0.985 | 0.915 | 1.013 | 0.999 | 0.847 | 0.850 | 0.862 | 14 |
| DOM | 16 | 1.165 | 1.025 | 1.167 | 1.128 | 1.031 | 1.003 | 0.863 | 1.023 | 1.207 | 14 |
| DOM | 17 | 0.898 | 0.955 | 0.896 | 0.812 | 1.003 | 0.995 | 0.801 | 1.022 | 0.965 | 14 |
| DOM | 18 | 0.996 | 0.942 | 0.997 | 0.968 | 1.019 | 0.998 | 0.866 | 1.175 | 1.007 | 14 |
| DOM | 19 | 1.000 | 0.933 | 1.000 | 1.046 | 0.913 | 1.001 | 0.953 | 0.962 | 0.889 | 13 |
| DOM | 20 | 1.002 | 0.962 | 1.002 | 0.867 | 0.985 | 1.004 | 0.979 | 0.907 | 1.061 | 13 |
| DOM | 21 | 0.976 | 0.885 | 0.976 | 0.881 | 1.000 | 1.004 | 0.946 | 0.945 | 0.873 | 13 |
| DOM | 22 | 0.948 | 0.933 | 0.948 | 1.324 | 0.914 | 1.000 | 1.106 | 0.952 | 0.909 | 13 |
| DOM | 23 | 0.927 | 0.990 | 0.928 | 0.857 | 0.915 | 1.006 | 1.065 | 1.179 | 1.125 | 14 |
| DOM | 24 | 0.974 | 1.126 | 0.974 | 1.151 | 0.889 | 1.005 | 0.947 | 0.936 | 1.233 | 14 |
| DOM | 25 | 0.901 | 1.042 | 0.900 | 0.950 | 0.995 | 1.000 | 1.199 | 1.087 | 1.063 | 14 |
| DOM | 26 | 0.980 | 1.072 | 0.982 | 1.165 | 0.972 | 0.997 | 1.086 | 0.936 | 1.206 | 13 |
| DOM | 27 | 0.904 | 1.189 | 0.903 | 0.993 | 0.883 | 1.003 | 0.962 | 0.970 | 1.162 | 14 |
| DOM | 28 | 0.965 | 1.088 | 0.966 | 0.999 | 0.973 | 1.001 | 1.066 | 0.976 | 1.197 | 14 |
| DOM | 29 | 0.960 | 1.083 | 0.961 | 1.020 | 0.905 | 0.995 | 0.968 | 0.951 | 1.094 | 12 |
| DOM | 30 | 0.947 | 1.016 | 0.946 | 0.874 | 0.975 | 1.004 | 0.984 | 1.010 | 0.960 | 13 |
| DOM | 31 | 1.044 | 0.987 | 1.046 | 1.183 | 0.969 | 1.000 | 1.000 | 1.039 | 1.023 | 7 |
| month_end | -5 | 0.935 | 1.189 | 0.936 | 1.060 | 0.969 | 1.003 | 1.075 | 0.955 | 1.104 | 14 |
| month_end | -4 | 0.958 | 1.048 | 0.958 | 0.992 | 0.920 | 1.000 | 0.957 | 0.929 | 1.023 | 14 |
| month_end | -3 | 0.952 | 0.975 | 0.952 | 1.020 | 0.868 | 1.002 | 1.048 | 1.001 | 0.960 | 14 |
| month_end | -2 | 0.953 | 1.100 | 0.954 | 1.046 | 0.975 | 1.003 | 0.984 | 0.924 | 1.046 | 13 |
| month_end | -1 | 1.057 | 1.075 | 1.059 | 1.075 | 0.985 | 1.000 | 1.093 | 1.025 | 1.053 | 12 |

</details>

Payday interaction uses candidate dates 1, 10, 15, 20, 25 and month-end. Each cell compares median DOW-adjusted residuals on candidate dates with other dates of the same weekday. Payroll dates are unobserved.

<details><summary>Mar–Aug · candidate-payday / ordinary-date residual</summary>

| dow | Direct | Purchase | Redeem | pay_n | other_n |
|---|---|---|---|---|---|
| Mon | 1.156 | 1.155 | 1.081 | 4 | 20 |
| Tue | 1.324 | 1.322 | 0.833 | 7 | 19 |
| Wed | 0.892 | 0.894 | 1.011 | 3 | 23 |
| Thu | 0.981 | 0.981 | 1.067 | 5 | 20 |
| Fri | 1.039 | 1.038 | 0.980 | 5 | 20 |
| Sat | 1.399 | 1.393 | 1.261 | 3 | 21 |
| Sun | 1.090 | 1.089 | 1.066 | 6 | 18 |

</details>

<details><summary>Full · candidate-payday / ordinary-date residual</summary>

| dow | Direct | Purchase | Redeem | pay_n | other_n |
|---|---|---|---|---|---|
| Mon | 0.936 | 0.936 | 1.173 | 10 | 47 |
| Tue | 1.172 | 1.170 | 0.858 | 13 | 46 |
| Wed | 0.956 | 0.956 | 0.942 | 9 | 49 |
| Thu | 0.940 | 0.940 | 1.060 | 11 | 46 |
| Fri | 0.909 | 0.909 | 1.012 | 11 | 46 |
| Sat | 1.375 | 1.372 | 1.325 | 9 | 44 |
| Sun | 1.361 | 1.355 | 1.179 | 13 | 40 |

</details>

### Day-by-day holiday anatomy

Each compact cell gives actual/local trend, actual/(trend × usual weekday factor), and actual/(trend × mean Mon–Fri factor), in that order. Regime-specific weekday factors use the ramp or March–August window. Dates shared by event windows appear once. September has calendar tags and unavailable actuals (—). Ordinary dates between the September 2013 holidays are included.

<details><summary>center29 · every event day, five flows</summary>

| date | dow | holiday_tag | Purchase | Redeem | Direct | Consume | To card |
|---|---|---|---|---|---|---|---|
| 2013-09-17 | Tue | Mid-Autumn 2013 pre -2 | 1.61 / 1.43 / 1.51 | 1.29 / 1.21 / 1.15 | 1.62 / 1.43 / 1.51 | 0.66 / 0.62 / 0.63 | 1.96 / 1.82 / 1.80 |
| 2013-09-18 | Wed | Mid-Autumn 2013 pre -1 | 0.95 / 0.92 / 0.89 | 1.05 / 0.96 / 0.93 | 0.95 / 0.92 / 0.89 | 0.59 / 0.59 / 0.56 | 1.12 / 1.02 / 1.03 |
| 2013-09-19 | Thu | Mid-Autumn 2013 holiday 1 | 0.52 / 0.52 / 0.49 | 0.25 / 0.22 / 0.22 | 0.52 / 0.52 / 0.49 | 0.47 / 0.47 / 0.45 | 0.13 / 0.12 / 0.12 |
| 2013-09-20 | Fri | Mid-Autumn 2013 holiday 2 | 0.59 / 0.63 / 0.55 | 0.33 / 0.34 / 0.30 | 0.59 / 0.63 / 0.55 | 0.52 / 0.53 / 0.50 | 0.47 / 0.56 / 0.44 |
| 2013-09-21 | Sat | Mid-Autumn 2013 holiday 3 | 0.66 / 1.03 / 0.61 | 0.58 / 0.99 / 0.52 | 0.66 / 1.03 / 0.61 | 0.56 / 0.63 / 0.53 | 0.29 / 0.43 / 0.27 |
| 2013-09-22 | Sun | Mid-Autumn 2013 post +1, makeup | 1.30 / 1.71 / 1.21 | 1.03 / 1.50 / 0.92 | 1.30 / 1.71 / 1.21 | 1.00 / 1.23 / 0.95 | 0.92 / 1.04 / 0.84 |
| 2013-09-23 | Mon | Mid-Autumn 2013 post +2 | 1.00 / 0.81 / 0.93 | 1.23 / 0.93 / 1.10 | 1.00 / 0.81 / 0.93 | 2.80 / 2.35 / 2.67 | 0.59 / 0.44 / 0.54 |
| 2013-09-24 | Tue | Mid-Autumn 2013 post +3 | 1.08 / 0.96 / 1.01 | 1.17 / 1.10 / 1.04 | 1.08 / 0.96 / 1.01 | 1.41 / 1.33 / 1.34 | 1.00 / 0.93 / 0.92 |
| 2013-09-25 | Wed | ordinary workday | 0.69 / 0.66 / 0.64 | 1.54 / 1.41 / 1.37 | 0.69 / 0.66 / 0.64 | 0.63 / 0.63 / 0.60 | 1.09 / 0.99 / 1.00 |
| 2013-09-26 | Thu | ordinary workday | 1.00 / 0.99 / 0.94 | 1.00 / 0.87 / 0.89 | 1.00 / 0.99 / 0.94 | 1.28 / 1.27 / 1.22 | 0.68 / 0.63 / 0.63 |
| 2013-09-27 | Fri | ordinary workday | 0.61 / 0.66 / 0.57 | 0.57 / 0.57 / 0.51 | 0.61 / 0.66 / 0.57 | 0.58 / 0.59 / 0.56 | 0.49 / 0.58 / 0.45 |
| 2013-09-28 | Sat | ordinary weekend | 0.65 / 1.02 / 0.61 | 1.21 / 2.05 / 1.08 | 0.65 / 1.02 / 0.60 | 1.19 / 1.33 / 1.14 | 1.52 / 2.23 / 1.40 |
| 2013-09-29 | Sun | National Day 2013 pre -2, makeup | 0.49 / 0.65 / 0.46 | 0.84 / 1.22 / 0.75 | 0.49 / 0.65 / 0.46 | 1.12 / 1.38 / 1.07 | 0.58 / 0.65 / 0.53 |
| 2013-09-30 | Mon | National Day 2013 pre -1 | 0.40 / 0.32 / 0.37 | 0.63 / 0.48 / 0.56 | 0.39 / 0.32 / 0.37 | 1.44 / 1.21 / 1.38 | 0.31 / 0.23 / 0.29 |
| 2013-10-01 | Tue | National Day 2013 holiday 1 | 0.27 / 0.24 / 0.25 | 0.27 / 0.25 / 0.24 | 0.26 / 0.23 / 0.25 | 0.29 / 0.27 / 0.28 | 0.18 / 0.17 / 0.17 |
| 2013-10-02 | Wed | National Day 2013 holiday 2 | 0.16 / 0.16 / 0.15 | 0.15 / 0.14 / 0.13 | 0.16 / 0.15 / 0.15 | 0.34 / 0.34 / 0.32 | 0.11 / 0.10 / 0.10 |
| 2013-10-03 | Thu | National Day 2013 holiday 3 | 0.14 / 0.14 / 0.13 | 0.14 / 0.12 / 0.12 | 0.14 / 0.13 / 0.13 | 0.21 / 0.21 / 0.20 | 0.18 / 0.16 / 0.16 |
| 2013-10-04 | Fri | National Day 2013 holiday 4 | 0.27 / 0.30 / 0.26 | 0.58 / 0.58 / 0.51 | 0.27 / 0.29 / 0.25 | 0.61 / 0.62 / 0.58 | 0.44 / 0.52 / 0.40 |
| 2013-10-05 | Sat | National Day 2013 holiday 5 | 0.36 / 0.57 / 0.34 | 0.37 / 0.62 / 0.33 | 0.36 / 0.57 / 0.34 | 0.22 / 0.24 / 0.21 | 0.13 / 0.19 / 0.12 |
| 2013-10-06 | Sun | National Day 2013 holiday 6 | 0.54 / 0.71 / 0.50 | 0.33 / 0.48 / 0.29 | 0.54 / 0.71 / 0.50 | 0.42 / 0.51 / 0.40 | 0.09 / 0.10 / 0.08 |
| 2013-10-07 | Mon | National Day 2013 holiday 7 | 0.59 / 0.48 / 0.55 | 0.67 / 0.51 / 0.59 | 0.59 / 0.48 / 0.55 | 0.94 / 0.79 / 0.90 | 0.84 / 0.63 / 0.77 |
| 2013-10-08 | Tue | National Day 2013 post +1 | 1.50 / 1.33 / 1.40 | 1.80 / 1.69 / 1.60 | 1.50 / 1.32 / 1.40 | 1.01 / 0.96 / 0.97 | 3.31 / 3.08 / 3.05 |
| 2013-10-09 | Wed | National Day 2013 post +2 | 0.93 / 0.90 / 0.87 | 0.79 / 0.72 / 0.70 | 0.93 / 0.90 / 0.87 | 1.25 / 1.24 / 1.19 | 0.81 / 0.74 / 0.74 |
| 2013-10-10 | Thu | National Day 2013 post +3 | 0.93 / 0.92 / 0.87 | 1.21 / 1.06 / 1.08 | 0.93 / 0.92 / 0.87 | 0.97 / 0.97 / 0.93 | 1.87 / 1.74 / 1.72 |
| 2013-10-11 | Fri | ordinary workday | 1.07 / 1.15 / 1.00 | 0.64 / 0.64 / 0.57 | 1.07 / 1.15 / 1.00 | 0.49 / 0.50 / 0.47 | 0.63 / 0.75 / 0.58 |
| 2013-10-12 | Sat | National Day 2013 makeup | 1.06 / 1.66 / 0.99 | 0.66 / 1.11 / 0.59 | 1.06 / 1.66 / 0.99 | 0.96 / 1.07 / 0.91 | 0.82 / 1.20 / 0.75 |
| 2013-10-13 | Sun | ordinary weekend | 0.92 / 1.21 / 0.86 | 0.69 / 1.00 / 0.61 | 0.92 / 1.21 / 0.86 | 0.56 / 0.69 / 0.54 | 0.95 / 1.07 / 0.88 |
| 2013-12-30 | Mon | New Year 2014 pre -2 | 1.24 / 1.00 / 1.16 | 1.28 / 0.96 / 1.14 | 1.24 / 1.00 / 1.16 | 0.93 / 0.78 / 0.89 | 1.31 / 0.98 / 1.20 |
| 2013-12-31 | Tue | New Year 2014 pre -1 | 1.13 / 1.00 / 1.05 | 0.95 / 0.90 / 0.85 | 1.13 / 1.00 / 1.05 | 1.07 / 1.01 / 1.02 | 1.00 / 0.93 / 0.92 |
| 2014-01-01 | Wed | New Year 2014 holiday 1 | 1.38 / 1.32 / 1.29 | 0.52 / 0.48 / 0.47 | 1.38 / 1.33 / 1.29 | 0.96 / 0.95 / 0.92 | 0.42 / 0.38 / 0.39 |
| 2014-01-02 | Thu | New Year 2014 post +1 | 1.71 / 1.69 / 1.60 | 1.29 / 1.13 / 1.15 | 1.72 / 1.70 / 1.61 | 0.98 / 0.98 / 0.94 | 1.48 / 1.38 / 1.36 |
| 2014-01-03 | Fri | New Year 2014 post +2 | 1.29 / 1.39 / 1.21 | 0.91 / 0.91 / 0.81 | 1.29 / 1.40 / 1.21 | 1.02 / 1.04 / 0.98 | 0.84 / 1.00 / 0.78 |
| 2014-01-04 | Sat | New Year 2014 post +3 | 0.70 / 1.10 / 0.66 | 0.71 / 1.20 / 0.63 | 0.70 / 1.10 / 0.65 | 0.93 / 1.04 / 0.88 | 0.76 / 1.11 / 0.70 |
| 2014-01-25 | Sat | ordinary weekend | 1.10 / 1.72 / 1.02 | 1.02 / 1.72 / 0.91 | 1.10 / 1.73 / 1.02 | 1.30 / 1.45 / 1.24 | 0.91 / 1.34 / 0.84 |
| 2014-01-26 | Sun | Spring Festival makeup | 1.31 / 1.73 / 1.23 | 1.68 / 2.44 / 1.50 | 1.32 / 1.73 / 1.23 | 0.57 / 0.70 / 0.54 | 2.15 / 2.43 / 1.98 |
| 2014-01-27 | Mon | ordinary workday | 1.54 / 1.24 / 1.44 | 1.32 / 1.00 / 1.18 | 1.54 / 1.24 / 1.44 | 1.02 / 0.86 / 0.97 | 1.37 / 1.02 / 1.26 |
| 2014-01-28 | Tue | ordinary workday | 1.98 / 1.75 / 1.85 | 1.08 / 1.02 / 0.96 | 1.98 / 1.75 / 1.85 | 0.90 / 0.85 / 0.86 | 1.09 / 1.01 / 1.00 |
| 2014-01-29 | Wed | Spring Festival pre -2 | 2.07 / 1.99 / 1.93 | 0.88 / 0.80 / 0.78 | 2.07 / 1.99 / 1.93 | 1.32 / 1.31 / 1.25 | 0.75 / 0.69 / 0.69 |
| 2014-01-30 | Thu | Spring Festival pre -1 | 0.47 / 0.46 / 0.43 | 0.41 / 0.36 / 0.37 | 0.46 / 0.46 / 0.43 | 0.51 / 0.51 / 0.49 | 0.41 / 0.38 / 0.37 |
| 2014-01-31 | Fri | Spring Festival holiday 1 | 0.18 / 0.19 / 0.17 | 0.18 / 0.18 / 0.16 | 0.17 / 0.19 / 0.16 | 0.27 / 0.28 / 0.26 | 0.17 / 0.20 / 0.15 |
| 2014-02-01 | Sat | Spring Festival holiday 2 | 0.13 / 0.20 / 0.12 | 0.23 / 0.40 / 0.21 | 0.13 / 0.20 / 0.12 | 0.30 / 0.34 / 0.29 | 0.17 / 0.26 / 0.16 |
| 2014-02-02 | Sun | Spring Festival holiday 3 | 0.12 / 0.15 / 0.11 | 0.09 / 0.13 / 0.08 | 0.11 / 0.15 / 0.11 | 0.31 / 0.38 / 0.29 | 0.06 / 0.06 / 0.05 |
| 2014-02-03 | Mon | Spring Festival holiday 4 | 0.16 / 0.13 / 0.15 | 0.17 / 0.13 / 0.15 | 0.15 / 0.12 / 0.14 | 0.53 / 0.45 / 0.51 | 0.11 / 0.08 / 0.10 |
| 2014-02-04 | Tue | Spring Festival holiday 5 | 0.14 / 0.13 / 0.13 | 0.17 / 0.16 / 0.15 | 0.14 / 0.12 / 0.13 | 0.38 / 0.36 / 0.37 | 0.11 / 0.10 / 0.10 |
| 2014-02-05 | Wed | Spring Festival holiday 6 | 0.36 / 0.34 / 0.33 | 0.36 / 0.33 / 0.32 | 0.35 / 0.34 / 0.33 | 0.92 / 0.91 / 0.88 | 0.26 / 0.23 / 0.24 |
| 2014-02-06 | Thu | Spring Festival holiday 7 | 0.39 / 0.38 / 0.36 | 0.42 / 0.37 / 0.38 | 0.39 / 0.38 / 0.36 | 0.99 / 0.99 / 0.95 | 0.27 / 0.25 / 0.25 |
| 2014-02-07 | Fri | Spring Festival post +1 | 0.99 / 1.07 / 0.92 | 1.04 / 1.04 / 0.92 | 0.99 / 1.07 / 0.92 | 0.76 / 0.77 / 0.73 | 1.14 / 1.34 / 1.05 |
| 2014-02-08 | Sat | Spring Festival post +2, makeup | 0.67 / 1.05 / 0.63 | 0.72 / 1.21 / 0.64 | 0.67 / 1.05 / 0.62 | 0.79 / 0.88 / 0.75 | 0.80 / 1.18 / 0.74 |
| 2014-02-09 | Sun | Spring Festival post +3 | 0.64 / 0.84 / 0.60 | 1.03 / 1.49 / 0.92 | 0.64 / 0.84 / 0.60 | 0.80 / 0.99 / 0.77 | 1.24 / 1.40 / 1.14 |
| 2014-04-03 | Thu | Qingming pre -2 | 1.17 / 1.04 / 1.07 | 0.97 / 0.96 / 0.89 | 1.17 / 1.04 / 1.08 | 1.15 / 1.06 / 1.09 | 0.93 / 0.93 / 0.84 |
| 2014-04-04 | Fri | Qingming pre -1 | 0.85 / 0.95 / 0.78 | 0.74 / 0.76 / 0.68 | 0.85 / 0.95 / 0.78 | 0.96 / 0.93 / 0.90 | 0.69 / 0.71 / 0.62 |
| 2014-04-05 | Sat | Qingming holiday 1 | 0.69 / 1.04 / 0.64 | 0.61 / 0.95 / 0.55 | 0.69 / 1.04 / 0.64 | 1.13 / 1.36 / 1.06 | 0.52 / 0.90 / 0.47 |
| 2014-04-06 | Sun | Qingming holiday 2 | 0.44 / 0.68 / 0.41 | 0.52 / 0.75 / 0.47 | 0.44 / 0.68 / 0.40 | 0.76 / 0.94 / 0.71 | 0.37 / 0.57 / 0.34 |
| 2014-04-07 | Mon | Qingming holiday 3 | 0.64 / 0.54 / 0.59 | 0.64 / 0.52 / 0.59 | 0.64 / 0.53 / 0.59 | 1.00 / 0.92 / 0.94 | 0.55 / 0.43 / 0.49 |
| 2014-04-08 | Tue | Qingming post +1 | 1.21 / 1.10 / 1.11 | 0.92 / 0.80 / 0.85 | 1.21 / 1.10 / 1.11 | 1.05 / 0.96 / 0.99 | 0.94 / 0.80 / 0.85 |
| 2014-04-09 | Wed | Qingming post +2 | 1.31 / 1.18 / 1.20 | 1.07 / 0.98 / 0.98 | 1.31 / 1.18 / 1.20 | 1.19 / 1.17 / 1.12 | 1.12 / 1.00 / 1.01 |
| 2014-04-10 | Thu | Qingming post +3 | 1.27 / 1.12 / 1.16 | 1.07 / 1.06 / 0.98 | 1.27 / 1.12 / 1.17 | 1.22 / 1.13 / 1.15 | 1.07 / 1.06 / 0.97 |
| 2014-04-29 | Tue | Labor Day pre -2 | 1.10 / 1.00 / 1.01 | 1.19 / 1.03 / 1.09 | 1.10 / 1.00 / 1.01 | 1.10 / 1.01 / 1.04 | 1.10 / 0.92 / 0.99 |
| 2014-04-30 | Wed | Labor Day pre -1 | 0.86 / 0.78 / 0.79 | 1.09 / 1.01 / 1.00 | 0.86 / 0.78 / 0.79 | 1.35 / 1.34 / 1.28 | 0.99 / 0.89 / 0.89 |
| 2014-05-01 | Thu | Labor Day holiday 1 | 0.64 / 0.57 / 0.59 | 0.56 / 0.55 / 0.51 | 0.64 / 0.56 / 0.59 | 1.03 / 0.94 / 0.97 | 0.45 / 0.45 / 0.41 |
| 2014-05-02 | Fri | Labor Day holiday 2 | 0.44 / 0.49 / 0.40 | 0.47 / 0.48 / 0.43 | 0.43 / 0.48 / 0.40 | 0.53 / 0.52 / 0.50 | 0.42 / 0.43 / 0.38 |
| 2014-05-03 | Sat | Labor Day holiday 3 | 0.64 / 0.96 / 0.59 | 0.77 / 1.22 / 0.71 | 0.64 / 0.96 / 0.59 | 0.92 / 1.11 / 0.86 | 0.66 / 1.14 / 0.60 |
| 2014-05-04 | Sun | Labor Day post +1, makeup | 1.06 / 1.62 / 0.97 | 1.60 / 2.33 / 1.47 | 1.06 / 1.62 / 0.97 | 1.46 / 1.81 / 1.37 | 1.71 / 2.60 / 1.54 |
| 2014-05-05 | Mon | Labor Day post +2 | 1.29 / 1.08 / 1.19 | 1.15 / 0.93 / 1.05 | 1.29 / 1.08 / 1.19 | 1.42 / 1.30 / 1.34 | 1.11 / 0.88 / 1.00 |
| 2014-05-06 | Tue | Labor Day post +3 | 1.11 / 1.00 / 1.02 | 1.31 / 1.13 / 1.20 | 1.11 / 1.00 / 1.02 | 1.31 / 1.20 / 1.24 | 1.36 / 1.14 / 1.23 |
| 2014-05-29 | Thu | Dragon Boat pre -2 | 1.07 / 0.95 / 0.99 | 1.17 / 1.16 / 1.08 | 1.08 / 0.95 / 0.99 | 1.05 / 0.96 / 0.99 | 1.20 / 1.19 / 1.08 |
| 2014-05-30 | Fri | Dragon Boat pre -1 | 0.79 / 0.88 / 0.73 | 1.14 / 1.17 / 1.04 | 0.79 / 0.88 / 0.72 | 0.98 / 0.96 / 0.93 | 1.20 / 1.24 / 1.08 |
| 2014-05-31 | Sat | Dragon Boat holiday 1 | 0.51 / 0.77 / 0.47 | 0.53 / 0.84 / 0.49 | 0.51 / 0.76 / 0.47 | 0.44 / 0.53 / 0.42 | 0.43 / 0.74 / 0.39 |
| 2014-06-01 | Sun | Dragon Boat holiday 2 | 0.64 / 0.98 / 0.59 | 0.56 / 0.81 / 0.51 | 0.64 / 0.98 / 0.58 | 0.64 / 0.79 / 0.60 | 0.46 / 0.71 / 0.42 |
| 2014-06-02 | Mon | Dragon Boat holiday 3 | 0.53 / 0.44 / 0.49 | 0.62 / 0.50 / 0.57 | 0.53 / 0.44 / 0.48 | 0.71 / 0.66 / 0.67 | 0.49 / 0.38 / 0.44 |
| 2014-06-03 | Tue | Dragon Boat post +1 | 0.91 / 0.82 / 0.84 | 1.40 / 1.21 / 1.29 | 0.91 / 0.82 / 0.83 | 1.02 / 0.94 / 0.97 | 1.54 / 1.29 / 1.39 |
| 2014-06-04 | Wed | Dragon Boat post +2 | 0.92 / 0.83 / 0.85 | 1.08 / 0.99 / 0.99 | 0.92 / 0.83 / 0.84 | 1.00 / 0.99 / 0.94 | 1.18 / 1.06 / 1.07 |
| 2014-06-05 | Thu | Dragon Boat post +3 | 1.27 / 1.12 / 1.16 | 1.24 / 1.23 / 1.14 | 1.27 / 1.12 / 1.17 | 1.65 / 1.52 / 1.55 | 1.08 / 1.07 / 0.97 |
| 2014-09-04 | Thu | Mid-Autumn 2014 pre -2 | — | — | — | — | — |
| 2014-09-05 | Fri | Mid-Autumn 2014 pre -1 | — | — | — | — | — |
| 2014-09-06 | Sat | Mid-Autumn 2014 holiday 1 | — | — | — | — | — |
| 2014-09-07 | Sun | Mid-Autumn 2014 holiday 2 | — | — | — | — | — |
| 2014-09-08 | Mon | Mid-Autumn 2014 holiday 3 | — | — | — | — | — |
| 2014-09-09 | Tue | Mid-Autumn 2014 post +1 | — | — | — | — | — |
| 2014-09-10 | Wed | Mid-Autumn 2014 post +2 | — | — | — | — | — |
| 2014-09-11 | Thu | Mid-Autumn 2014 post +3 | — | — | — | — | — |
| 2014-09-27 | Sat | ordinary weekend | — | — | — | — | — |
| 2014-09-28 | Sun | National Day 2014 makeup | — | — | — | — | — |
| 2014-09-29 | Mon | National Day 2014 pre -2 | — | — | — | — | — |
| 2014-09-30 | Tue | National Day 2014 pre -1 | — | — | — | — | — |

</details>

<details><summary>trailing28 · every event day, five flows</summary>

| date | dow | holiday_tag | Purchase | Redeem | Direct | Consume | To card |
|---|---|---|---|---|---|---|---|
| 2013-09-17 | Tue | Mid-Autumn 2013 pre -2 | 1.60 / 1.07 / 1.18 | 1.94 / 1.39 / 1.39 | 1.60 / 1.07 / 1.18 | 0.79 / 0.56 / 0.58 | 2.76 / 1.88 / 1.89 |
| 2013-09-18 | Wed | Mid-Autumn 2013 pre -1 | 0.90 / 0.70 / 0.66 | 1.49 / 1.08 / 1.06 | 0.90 / 0.70 / 0.66 | 0.72 / 0.54 / 0.53 | 1.29 / 0.79 / 0.88 |
| 2013-09-19 | Thu | Mid-Autumn 2013 holiday 1 | 0.52 / 0.40 / 0.38 | 0.34 / 0.25 / 0.24 | 0.52 / 0.40 / 0.38 | 0.57 / 0.44 / 0.42 | 0.14 / 0.10 / 0.09 |
| 2013-09-20 | Fri | Mid-Autumn 2013 holiday 2 | 0.60 / 0.52 / 0.44 | 0.45 / 0.36 / 0.32 | 0.59 / 0.52 / 0.44 | 0.63 / 0.51 / 0.46 | 0.53 / 0.50 / 0.36 |
| 2013-09-21 | Sat | Mid-Autumn 2013 holiday 3 | 0.68 / 0.93 / 0.50 | 0.76 / 0.91 / 0.55 | 0.68 / 0.93 / 0.50 | 0.67 / 0.62 / 0.49 | 0.34 / 0.40 / 0.23 |
| 2013-09-22 | Sun | Mid-Autumn 2013 post +1, makeup | 1.42 / 1.63 / 1.04 | 1.33 / 1.58 / 0.95 | 1.42 / 1.63 / 1.04 | 1.19 / 1.10 / 0.88 | 1.14 / 1.35 / 0.78 |
| 2013-09-23 | Mon | Mid-Autumn 2013 post +2 | 1.13 / 0.72 / 0.83 | 1.61 / 1.01 / 1.15 | 1.13 / 0.72 / 0.83 | 3.17 / 2.06 / 2.33 | 0.80 / 0.46 / 0.55 |
| 2013-09-24 | Tue | Mid-Autumn 2013 post +3 | 1.53 / 1.02 / 1.13 | 1.54 / 1.11 / 1.10 | 1.53 / 1.02 / 1.13 | 1.49 / 1.05 / 1.09 | 1.49 / 1.02 / 1.02 |
| 2013-09-25 | Wed | ordinary workday | 0.91 / 0.70 / 0.67 | 2.04 / 1.48 / 1.46 | 0.91 / 0.70 / 0.67 | 0.82 / 0.62 / 0.61 | 1.63 / 1.00 / 1.11 |
| 2013-09-26 | Thu | ordinary workday | 1.32 / 1.02 / 0.97 | 1.27 / 0.93 / 0.91 | 1.32 / 1.02 / 0.97 | 1.77 / 1.37 / 1.30 | 0.97 / 0.68 / 0.66 |
| 2013-09-27 | Fri | ordinary workday | 0.76 / 0.66 / 0.56 | 0.65 / 0.52 / 0.47 | 0.76 / 0.66 / 0.56 | 0.81 / 0.66 / 0.59 | 0.67 / 0.63 / 0.46 |
| 2013-09-28 | Sat | ordinary weekend | 0.77 / 1.06 / 0.57 | 1.38 / 1.64 / 0.98 | 0.77 / 1.06 / 0.56 | 1.46 / 1.36 / 1.07 | 1.87 / 2.20 / 1.28 |
| 2013-09-29 | Sun | National Day 2013 pre -2, makeup | 0.66 / 0.76 / 0.49 | 0.89 / 1.06 / 0.64 | 0.66 / 0.76 / 0.49 | 1.36 / 1.25 / 1.00 | 0.58 / 0.69 / 0.40 |
| 2013-09-30 | Mon | National Day 2013 pre -1 | 0.58 / 0.37 / 0.42 | 0.67 / 0.42 / 0.48 | 0.57 / 0.37 / 0.42 | 2.11 / 1.37 / 1.55 | 0.33 / 0.19 / 0.22 |
| 2013-10-01 | Tue | National Day 2013 holiday 1 | 0.40 / 0.27 / 0.30 | 0.28 / 0.20 / 0.20 | 0.40 / 0.27 / 0.29 | 0.43 / 0.30 / 0.32 | 0.18 / 0.12 / 0.12 |
| 2013-10-02 | Wed | National Day 2013 holiday 2 | 0.26 / 0.20 / 0.19 | 0.16 / 0.12 / 0.11 | 0.25 / 0.19 / 0.18 | 0.51 / 0.38 / 0.37 | 0.11 / 0.07 / 0.07 |
| 2013-10-03 | Thu | National Day 2013 holiday 3 | 0.21 / 0.17 / 0.16 | 0.14 / 0.10 / 0.10 | 0.21 / 0.16 / 0.15 | 0.32 / 0.25 / 0.24 | 0.17 / 0.12 / 0.12 |
| 2013-10-04 | Fri | National Day 2013 holiday 4 | 0.41 / 0.36 / 0.30 | 0.52 / 0.41 / 0.37 | 0.41 / 0.35 / 0.30 | 0.91 / 0.74 / 0.67 | 0.39 / 0.37 / 0.27 |
| 2013-10-05 | Sat | National Day 2013 holiday 5 | 0.53 / 0.73 / 0.39 | 0.31 / 0.37 / 0.22 | 0.53 / 0.73 / 0.39 | 0.32 / 0.30 / 0.23 | 0.11 / 0.13 / 0.07 |
| 2013-10-06 | Sun | National Day 2013 holiday 6 | 0.75 / 0.86 / 0.55 | 0.29 / 0.34 / 0.21 | 0.74 / 0.86 / 0.55 | 0.61 / 0.56 / 0.45 | 0.07 / 0.08 / 0.05 |
| 2013-10-07 | Mon | National Day 2013 holiday 7 | 0.78 / 0.50 / 0.58 | 0.61 / 0.38 / 0.44 | 0.78 / 0.50 / 0.57 | 1.35 / 0.88 / 1.00 | 0.60 / 0.34 / 0.41 |
| 2013-10-08 | Tue | National Day 2013 post +1 | 1.78 / 1.19 / 1.31 | 1.63 / 1.17 / 1.16 | 1.78 / 1.19 / 1.31 | 1.48 / 1.05 / 1.09 | 2.27 / 1.55 / 1.55 |
| 2013-10-09 | Wed | National Day 2013 post +2 | 1.18 / 0.91 / 0.86 | 0.65 / 0.47 / 0.46 | 1.18 / 0.91 / 0.86 | 1.61 / 1.21 / 1.19 | 0.51 / 0.31 / 0.35 |
| 2013-10-10 | Thu | National Day 2013 post +3 | 1.17 / 0.90 / 0.86 | 1.09 / 0.80 / 0.78 | 1.17 / 0.90 / 0.86 | 1.12 / 0.86 / 0.82 | 1.28 / 0.89 / 0.87 |
| 2013-10-11 | Fri | ordinary workday | 1.34 / 1.16 / 0.98 | 0.55 / 0.43 / 0.39 | 1.34 / 1.16 / 0.99 | 0.54 / 0.44 / 0.39 | 0.43 / 0.41 / 0.30 |
| 2013-10-12 | Sat | National Day 2013 makeup | 1.33 / 1.82 / 0.98 | 0.65 / 0.78 / 0.47 | 1.33 / 1.83 / 0.98 | 1.22 / 1.14 / 0.90 | 0.79 / 0.92 / 0.54 |
| 2013-10-13 | Sun | ordinary weekend | 1.04 / 1.19 / 0.76 | 0.66 / 0.78 / 0.47 | 1.04 / 1.19 / 0.76 | 0.63 / 0.58 / 0.46 | 0.82 / 0.98 / 0.56 |
| 2013-12-30 | Mon | New Year 2014 pre -2 | 1.49 / 0.95 / 1.10 | 1.59 / 0.99 / 1.13 | 1.49 / 0.95 / 1.10 | 1.09 / 0.71 / 0.81 | 2.08 / 1.19 / 1.42 |
| 2013-12-31 | Tue | New Year 2014 pre -1 | 1.39 / 0.92 / 1.02 | 1.18 / 0.85 / 0.85 | 1.39 / 0.92 / 1.02 | 1.25 / 0.89 / 0.92 | 1.44 / 0.98 / 0.99 |
| 2014-01-01 | Wed | New Year 2014 holiday 1 | 1.73 / 1.34 / 1.27 | 0.66 / 0.48 / 0.47 | 1.73 / 1.34 / 1.27 | 1.15 / 0.87 / 0.85 | 0.59 / 0.36 / 0.40 |
| 2014-01-02 | Thu | New Year 2014 post +1 | 2.28 / 1.76 / 1.67 | 1.61 / 1.18 / 1.15 | 2.28 / 1.76 / 1.68 | 1.19 / 0.92 / 0.88 | 1.98 / 1.38 / 1.35 |
| 2014-01-03 | Fri | New Year 2014 post +2 | 1.77 / 1.54 / 1.30 | 1.08 / 0.85 / 0.77 | 1.78 / 1.54 / 1.31 | 1.19 / 0.97 / 0.88 | 1.05 / 1.00 / 0.72 |
| 2014-01-04 | Sat | New Year 2014 post +3 | 0.96 / 1.32 / 0.70 | 0.78 / 0.93 / 0.56 | 0.96 / 1.32 / 0.70 | 1.06 / 0.99 / 0.78 | 0.88 / 1.03 / 0.60 |
| 2014-01-25 | Sat | ordinary weekend | 1.31 / 1.80 / 0.96 | 1.21 / 1.45 / 0.87 | 1.31 / 1.81 / 0.97 | 1.77 / 1.65 / 1.30 | 1.10 / 1.28 / 0.75 |
| 2014-01-26 | Sun | Spring Festival makeup | 1.54 / 1.78 / 1.13 | 2.12 / 2.51 / 1.51 | 1.55 / 1.78 / 1.14 | 0.75 / 0.69 / 0.55 | 2.67 / 3.16 / 1.82 |
| 2014-01-27 | Mon | ordinary workday | 1.91 / 1.22 / 1.40 | 1.77 / 1.11 / 1.27 | 1.92 / 1.22 / 1.41 | 1.41 / 0.91 / 1.03 | 1.80 / 1.03 / 1.23 |
| 2014-01-28 | Tue | ordinary workday | 2.40 / 1.60 / 1.76 | 1.57 / 1.13 / 1.12 | 2.41 / 1.60 / 1.77 | 1.22 / 0.87 / 0.90 | 1.63 / 1.11 / 1.11 |
| 2014-01-29 | Wed | Spring Festival pre -2 | 2.60 / 2.02 / 1.91 | 1.28 / 0.93 / 0.91 | 2.61 / 2.02 / 1.92 | 1.70 / 1.28 / 1.25 | 1.22 / 0.75 / 0.83 |
| 2014-01-30 | Thu | Spring Festival pre -1 | 0.61 / 0.47 / 0.45 | 0.59 / 0.43 / 0.42 | 0.60 / 0.47 / 0.44 | 0.64 / 0.49 / 0.47 | 0.68 / 0.47 / 0.46 |
| 2014-01-31 | Fri | Spring Festival holiday 1 | 0.24 / 0.21 / 0.18 | 0.30 / 0.24 / 0.22 | 0.24 / 0.21 / 0.18 | 0.35 / 0.28 / 0.26 | 0.29 / 0.28 / 0.20 |
| 2014-02-01 | Sat | Spring Festival holiday 2 | 0.18 / 0.24 / 0.13 | 0.36 / 0.44 / 0.26 | 0.17 / 0.23 / 0.13 | 0.38 / 0.35 / 0.28 | 0.30 / 0.35 / 0.20 |
| 2014-02-02 | Sun | Spring Festival holiday 3 | 0.15 / 0.18 / 0.11 | 0.14 / 0.16 / 0.10 | 0.15 / 0.17 / 0.11 | 0.39 / 0.36 / 0.28 | 0.09 / 0.11 / 0.06 |
| 2014-02-03 | Mon | Spring Festival holiday 4 | 0.22 / 0.14 / 0.16 | 0.26 / 0.16 / 0.18 | 0.22 / 0.14 / 0.16 | 0.66 / 0.43 / 0.49 | 0.20 / 0.11 / 0.14 |
| 2014-02-04 | Tue | Spring Festival holiday 5 | 0.22 / 0.15 / 0.16 | 0.25 / 0.18 / 0.18 | 0.22 / 0.15 / 0.16 | 0.47 / 0.33 / 0.35 | 0.19 / 0.13 / 0.13 |
| 2014-02-05 | Wed | Spring Festival holiday 6 | 0.57 / 0.44 / 0.42 | 0.54 / 0.39 / 0.38 | 0.57 / 0.44 / 0.42 | 1.07 / 0.81 / 0.79 | 0.43 / 0.26 / 0.29 |
| 2014-02-06 | Thu | Spring Festival holiday 7 | 0.61 / 0.47 / 0.45 | 0.63 / 0.46 / 0.45 | 0.60 / 0.47 / 0.44 | 1.13 / 0.88 / 0.83 | 0.44 / 0.31 / 0.30 |
| 2014-02-07 | Fri | Spring Festival post +1 | 1.51 / 1.31 / 1.11 | 1.53 / 1.21 / 1.10 | 1.51 / 1.31 / 1.11 | 0.83 / 0.68 / 0.61 | 1.85 / 1.76 / 1.26 |
| 2014-02-08 | Sat | Spring Festival post +2, makeup | 0.89 / 1.22 / 0.65 | 1.01 / 1.20 / 0.72 | 0.89 / 1.22 / 0.65 | 0.85 / 0.79 / 0.63 | 1.16 / 1.35 / 0.79 |
| 2014-02-09 | Sun | Spring Festival post +3 | 0.83 / 0.95 / 0.61 | 1.42 / 1.68 / 1.01 | 0.83 / 0.95 / 0.61 | 0.82 / 0.75 / 0.60 | 1.68 / 1.99 / 1.15 |
| 2014-04-03 | Thu | Qingming pre -2 | 1.15 / 1.06 / 1.12 | 0.85 / 0.86 / 0.80 | 1.16 / 1.06 / 1.13 | 1.19 / 1.05 / 1.07 | 0.80 / 0.82 / 0.75 |
| 2014-04-04 | Fri | Qingming pre -1 | 0.80 / 1.00 / 0.78 | 0.64 / 0.69 / 0.60 | 0.80 / 1.00 / 0.78 | 0.96 / 0.90 / 0.86 | 0.58 / 0.66 / 0.55 |
| 2014-04-05 | Sat | Qingming holiday 1 | 0.64 / 1.04 / 0.63 | 0.52 / 0.85 / 0.49 | 0.64 / 1.04 / 0.62 | 1.14 / 1.38 / 1.02 | 0.44 / 0.77 / 0.42 |
| 2014-04-06 | Sun | Qingming holiday 2 | 0.41 / 0.68 / 0.40 | 0.45 / 0.69 / 0.42 | 0.41 / 0.67 / 0.40 | 0.77 / 0.88 / 0.69 | 0.31 / 0.49 / 0.29 |
| 2014-04-07 | Mon | Qingming holiday 3 | 0.62 / 0.56 / 0.61 | 0.56 / 0.45 / 0.53 | 0.62 / 0.55 / 0.60 | 1.04 / 0.91 / 0.93 | 0.45 / 0.35 / 0.42 |
| 2014-04-08 | Tue | Qingming post +1 | 1.13 / 1.07 / 1.10 | 0.79 / 0.72 / 0.74 | 1.13 / 1.07 / 1.10 | 1.17 / 1.00 / 1.04 | 0.74 / 0.65 / 0.70 |
| 2014-04-09 | Wed | Qingming post +2 | 1.22 / 1.14 / 1.19 | 0.93 / 0.87 / 0.87 | 1.22 / 1.14 / 1.19 | 1.32 / 1.22 / 1.18 | 0.91 / 0.87 / 0.85 |
| 2014-04-10 | Thu | Qingming post +3 | 1.23 / 1.13 / 1.20 | 0.92 / 0.93 / 0.86 | 1.23 / 1.13 / 1.20 | 1.37 / 1.22 / 1.23 | 0.88 / 0.91 / 0.83 |
| 2014-04-29 | Tue | Labor Day pre -2 | 1.07 / 1.01 / 1.04 | 1.16 / 1.05 / 1.09 | 1.07 / 1.01 / 1.04 | 1.10 / 0.94 / 0.98 | 1.10 / 0.97 / 1.03 |
| 2014-04-30 | Wed | Labor Day pre -1 | 0.84 / 0.78 / 0.82 | 1.06 / 0.99 / 1.00 | 0.84 / 0.78 / 0.82 | 1.40 / 1.29 / 1.25 | 0.99 / 0.96 / 0.93 |
| 2014-05-01 | Thu | Labor Day holiday 1 | 0.64 / 0.59 / 0.62 | 0.54 / 0.55 / 0.51 | 0.64 / 0.58 / 0.62 | 1.06 / 0.94 / 0.95 | 0.45 / 0.47 / 0.43 |
| 2014-05-02 | Fri | Labor Day holiday 2 | 0.43 / 0.53 / 0.42 | 0.47 / 0.50 / 0.44 | 0.42 / 0.53 / 0.41 | 0.56 / 0.52 / 0.50 | 0.42 / 0.47 / 0.40 |
| 2014-05-03 | Sat | Labor Day holiday 3 | 0.61 / 0.99 / 0.60 | 0.75 / 1.22 / 0.71 | 0.61 / 0.99 / 0.59 | 0.94 / 1.14 / 0.85 | 0.66 / 1.16 / 0.62 |
| 2014-05-04 | Sun | Labor Day post +1, makeup | 1.01 / 1.65 / 0.98 | 1.56 / 2.42 / 1.46 | 1.01 / 1.66 / 0.98 | 1.50 / 1.71 / 1.34 | 1.71 / 2.72 / 1.61 |
| 2014-05-05 | Mon | Labor Day post +2 | 1.23 / 1.10 / 1.20 | 1.17 / 0.94 / 1.09 | 1.23 / 1.10 / 1.20 | 1.50 / 1.31 / 1.35 | 1.12 / 0.88 / 1.06 |
| 2014-05-06 | Tue | Labor Day post +3 | 1.04 / 0.99 / 1.01 | 1.28 / 1.16 / 1.20 | 1.04 / 0.99 / 1.01 | 1.38 / 1.18 / 1.24 | 1.37 / 1.20 / 1.29 |
| 2014-05-29 | Thu | Dragon Boat pre -2 | 1.10 / 1.00 / 1.07 | 1.23 / 1.24 / 1.16 | 1.10 / 1.00 / 1.07 | 1.18 / 1.04 / 1.05 | 1.21 / 1.25 / 1.14 |
| 2014-05-30 | Fri | Dragon Boat pre -1 | 0.76 / 0.95 / 0.74 | 1.21 / 1.30 / 1.14 | 0.76 / 0.95 / 0.74 | 1.10 / 1.03 / 0.99 | 1.25 / 1.41 / 1.18 |
| 2014-05-31 | Sat | Dragon Boat holiday 1 | 0.50 / 0.81 / 0.49 | 0.55 / 0.90 / 0.52 | 0.50 / 0.80 / 0.48 | 0.49 / 0.60 / 0.44 | 0.43 / 0.76 / 0.41 |
| 2014-06-01 | Sun | Dragon Boat holiday 2 | 0.63 / 1.03 / 0.61 | 0.58 / 0.90 / 0.54 | 0.62 / 1.03 / 0.61 | 0.71 / 0.81 / 0.63 | 0.46 / 0.74 / 0.44 |
| 2014-06-02 | Mon | Dragon Boat holiday 3 | 0.54 / 0.48 / 0.53 | 0.66 / 0.53 / 0.62 | 0.54 / 0.48 / 0.52 | 0.81 / 0.71 / 0.73 | 0.50 / 0.39 / 0.47 |
| 2014-06-03 | Tue | Dragon Boat post +1 | 0.94 / 0.90 / 0.92 | 1.50 / 1.36 / 1.40 | 0.94 / 0.90 / 0.92 | 1.17 / 1.00 / 1.04 | 1.63 / 1.44 / 1.53 |
| 2014-06-04 | Wed | Dragon Boat post +2 | 0.98 / 0.91 / 0.95 | 1.18 / 1.10 / 1.11 | 0.98 / 0.91 / 0.95 | 1.14 / 1.06 / 1.02 | 1.26 / 1.21 / 1.18 |
| 2014-06-05 | Thu | Dragon Boat post +3 | 1.38 / 1.26 / 1.34 | 1.37 / 1.38 / 1.28 | 1.38 / 1.26 / 1.34 | 1.86 / 1.65 / 1.67 | 1.12 / 1.16 / 1.06 |
| 2014-09-04 | Thu | Mid-Autumn 2014 pre -2 | — | — | — | — | — |
| 2014-09-05 | Fri | Mid-Autumn 2014 pre -1 | — | — | — | — | — |
| 2014-09-06 | Sat | Mid-Autumn 2014 holiday 1 | — | — | — | — | — |
| 2014-09-07 | Sun | Mid-Autumn 2014 holiday 2 | — | — | — | — | — |
| 2014-09-08 | Mon | Mid-Autumn 2014 holiday 3 | — | — | — | — | — |
| 2014-09-09 | Tue | Mid-Autumn 2014 post +1 | — | — | — | — | — |
| 2014-09-10 | Wed | Mid-Autumn 2014 post +2 | — | — | — | — | — |
| 2014-09-11 | Thu | Mid-Autumn 2014 post +3 | — | — | — | — | — |
| 2014-09-27 | Sat | ordinary weekend | — | — | — | — | — |
| 2014-09-28 | Sun | National Day 2014 makeup | — | — | — | — | — |
| 2014-09-29 | Mon | National Day 2014 pre -2 | — | — | — | — | — |
| 2014-09-30 | Tue | National Day 2014 pre -1 | — | — | — | — | — |

</details>

Makeup Sundays and Tuesday returns, relative to an ordinary date of the same weekday

| date | Purchase | Redeem | Direct | Consume | To card |
|---|---|---|---|---|---|
| 2013-09-22 | 1.709 | 1.497 | 1.712 | 1.227 | 1.036 |
| 2013-09-29 | 0.648 | 1.221 | 0.646 | 1.385 | 0.654 |
| 2014-04-08 | 1.098 | 0.797 | 1.098 | 0.961 | 0.795 |
| 2014-05-04 | 1.616 | 2.328 | 1.625 | 1.806 | 2.599 |
| 2014-06-03 | 0.823 | 1.212 | 0.822 | 0.937 | 1.294 |

On the May 4 makeup Sunday, purchase was 0.97× a normal workday and redeem was 1.47×. Tuesday redemptions after Qingming and Dragon Boat went in opposite directions (0.80× and 1.21× a normal Tuesday). Each return is one observation; their spread matters for the September 9 analogue.

## 6. User cohorts, recurring dates and macro drivers

Tenure starts on the first observed ledger date. Accounts already funded on July 1 enter that day's arrival count. Purchase includes interest in every tenure denominator.

| period | target | tenure | pooled_pct | mean_daily_pct |
|---|---|---|---|---|
| Full | total_purchase_amt | first_day | 3.906 | 5.599 |
| Full | total_purchase_amt | days_1_7 | 5.483 | 7.664 |
| Full | total_purchase_amt | days_8_30 | 9.571 | 13.593 |
| Full | total_purchase_amt | over_30 | 81.040 | 73.144 |
| Mar–Aug | total_purchase_amt | first_day | 1.697 | 1.590 |
| Mar–Aug | total_purchase_amt | days_1_7 | 2.259 | 2.007 |
| Mar–Aug | total_purchase_amt | days_8_30 | 4.689 | 4.328 |
| Mar–Aug | total_purchase_amt | over_30 | 91.355 | 92.075 |
| Full | total_redeem_amt | first_day | 0.344 | 0.830 |
| Full | total_redeem_amt | days_1_7 | 1.147 | 3.936 |
| Full | total_redeem_amt | days_8_30 | 5.700 | 12.250 |
| Full | total_redeem_amt | over_30 | 92.809 | 82.984 |
| Mar–Aug | total_redeem_amt | first_day | 0.101 | 0.102 |
| Mar–Aug | total_redeem_amt | days_1_7 | 0.351 | 0.347 |
| Mar–Aug | total_redeem_amt | days_8_30 | 2.653 | 2.557 |
| Mar–Aug | total_redeem_amt | over_30 | 96.895 | 96.994 |

<details><summary>Monday–Sunday new arrivals, clipped to March 1 – August 31 (monthly arrivals in section 2)</summary>

| start | end | observed_days | new_users |
|---|---|---|---|
| 2014-03-01 | 2014-03-02 | 2 | 171 |
| 2014-03-03 | 2014-03-09 | 7 | 635 |
| 2014-03-10 | 2014-03-16 | 7 | 519 |
| 2014-03-17 | 2014-03-23 | 7 | 568 |
| 2014-03-24 | 2014-03-30 | 7 | 575 |
| 2014-03-31 | 2014-04-06 | 7 | 641 |
| 2014-04-07 | 2014-04-13 | 7 | 504 |
| 2014-04-14 | 2014-04-20 | 7 | 470 |
| 2014-04-21 | 2014-04-27 | 7 | 402 |
| 2014-04-28 | 2014-05-04 | 7 | 357 |
| 2014-05-05 | 2014-05-11 | 7 | 423 |
| 2014-05-12 | 2014-05-18 | 7 | 368 |
| 2014-05-19 | 2014-05-25 | 7 | 405 |
| 2014-05-26 | 2014-06-01 | 7 | 276 |
| 2014-06-02 | 2014-06-08 | 7 | 296 |
| 2014-06-09 | 2014-06-15 | 7 | 338 |
| 2014-06-16 | 2014-06-22 | 7 | 370 |
| 2014-06-23 | 2014-06-29 | 7 | 300 |
| 2014-06-30 | 2014-07-06 | 7 | 358 |
| 2014-07-07 | 2014-07-13 | 7 | 318 |
| 2014-07-14 | 2014-07-20 | 7 | 392 |
| 2014-07-21 | 2014-07-27 | 7 | 334 |
| 2014-07-28 | 2014-08-03 | 7 | 317 |
| 2014-08-04 | 2014-08-10 | 7 | 286 |
| 2014-08-11 | 2014-08-17 | 7 | 335 |
| 2014-08-18 | 2014-08-24 | 7 | 340 |
| 2014-08-25 | 2014-08-31 | 7 | 407 |

</details>

### Recurring user schedules

A user/DOM pair qualifies after positive direct purchases or redemptions in four distinct months. Member share counts all flows from qualifying users. Scheduled share counts only their qualifying dates with a positive driver. The direct-only percentage excludes interest from the numerator. JSON contains the qualifying user IDs, DOMs and daily fractions.

| target | recurring_users | recurring_pairs | members_all_dates_pct | on_schedule_target_pct | on_schedule_driver_pct | mean_daily_scheduled_pct |
|---|---|---|---|---|---|---|
| total_purchase_amt | 522 | 2627 | 17.483 | 7.387 | 7.371 | 7.801 |
| total_redeem_amt | 1240 | 3659 | 28.128 | 6.507 | 6.507 | 6.885 |

August holdout freezes membership, amounts and weekday factors on July 31. March–July pair amounts are divided by the number of calendar occurrences of that DOM. The baseline uses trailing-trend weekday factors and July's last 28 days of weekday-adjusted levels. Add the expected schedule minus its historical weekday average. Pearson r compares that increment with the actual baseline residual.

| target | train_users | train_pairs | aug_schedule_residual_r | aug_baseline_WAPE_pct | aug_with_schedule_WAPE_pct |
|---|---|---|---|---|---|
| total_purchase_amt | 331 | 1737 | 0.059 | 16.901 | 16.341 |
| total_redeem_amt | 837 | 1871 | -0.177 | 18.251 | 18.090 |

### Profile differences

The city identifiers are anonymized. City groups below pool the upper, middle and lower thirds of city codes ranked by profile sample size. Official economic tiers cannot be recovered from this table. Weekend/weekday compares detrended medians; payday/other also removes DOW. Growth compares mean daily volume. These are descriptive cohort differences; city size, tenure and balances can confound them.

<details><summary>sex · calendar effects and recent growth</summary>

| group | target | profile_users | weekend_over_weekday | payday_over_other | aug_vs_jul_pct | aug_vs_mar_pct |
|---|---|---|---|---|---|---|
| 0 | total_purchase_amt | 13552 | 0.638 | 1.078 | 2.272 | -25.071 |
| 0 | total_redeem_amt | 13552 | 0.642 | 1.000 | -10.396 | -21.348 |
| 1 | total_purchase_amt | 14489 | 0.631 | 1.109 | 2.629 | -22.385 |
| 1 | total_redeem_amt | 14489 | 0.667 | 1.043 | -7.638 | -20.189 |

</details>

<details><summary>city_sample_size · calendar effects and recent growth</summary>

| group | target | profile_users | weekend_over_weekday | payday_over_other | aug_vs_jul_pct | aug_vs_mar_pct |
|---|---|---|---|---|---|---|
| larger | total_purchase_amt | 15901 | 0.632 | 1.185 | -1.449 | -23.405 |
| larger | total_redeem_amt | 15901 | 0.623 | 0.912 | -5.389 | -16.137 |
| middle | total_purchase_amt | 7246 | 0.634 | 1.087 | 6.936 | -21.321 |
| middle | total_redeem_amt | 7246 | 0.629 | 1.067 | -18.806 | -26.030 |
| smaller | total_purchase_amt | 4894 | 0.575 | 1.030 | 13.533 | -30.721 |
| smaller | total_redeem_amt | 4894 | 0.692 | 1.078 | 2.204 | -29.432 |

</details>

<details><summary>city · calendar effects and recent growth</summary>

| group | target | profile_users | weekend_over_weekday | payday_over_other | aug_vs_jul_pct | aug_vs_mar_pct |
|---|---|---|---|---|---|---|
| 6081949 | total_purchase_amt | 4003 | 0.589 | 1.081 | 7.334 | -29.988 |
| 6081949 | total_redeem_amt | 4003 | 0.725 | 1.077 | -25.535 | -22.934 |
| 6281949 | total_purchase_amt | 6307 | 0.673 | 1.177 | -4.731 | -27.579 |
| 6281949 | total_redeem_amt | 6307 | 0.603 | 0.950 | -10.667 | -18.683 |
| 6301949 | total_purchase_amt | 3243 | 0.655 | 1.021 | 6.569 | -11.084 |
| 6301949 | total_redeem_amt | 3243 | 0.555 | 1.111 | -11.891 | -28.523 |
| 6411949 | total_purchase_amt | 4803 | 0.744 | 1.150 | 1.892 | -26.343 |
| 6411949 | total_redeem_amt | 4803 | 0.563 | 1.084 | 0.004 | -36.005 |
| 6412149 | total_purchase_amt | 4791 | 0.594 | 1.005 | 2.773 | -10.216 |
| 6412149 | total_redeem_amt | 4791 | 0.628 | 0.962 | 1.404 | 15.226 |
| 6481949 | total_purchase_amt | 2929 | 0.617 | 1.028 | 23.687 | -37.065 |
| 6481949 | total_redeem_amt | 2929 | 0.610 | 0.855 | 7.063 | -21.262 |
| 6581949 | total_purchase_amt | 1965 | 0.614 | 1.126 | 1.059 | -18.342 |
| 6581949 | total_redeem_amt | 1965 | 0.707 | 1.069 | -4.859 | -39.673 |

</details>

<details><summary>constellation · calendar effects and recent growth</summary>

| group | target | profile_users | weekend_over_weekday | payday_over_other | aug_vs_jul_pct | aug_vs_mar_pct |
|---|---|---|---|---|---|---|
| 双子座 | total_purchase_amt | 2088 | 0.722 | 1.147 | 24.250 | 8.954 |
| 双子座 | total_redeem_amt | 2088 | 0.633 | 0.976 | -2.649 | -4.093 |
| 双鱼座 | total_purchase_amt | 2265 | 0.635 | 1.017 | 20.097 | -26.817 |
| 双鱼座 | total_redeem_amt | 2265 | 0.616 | 1.034 | -15.156 | -27.145 |
| 处女座 | total_purchase_amt | 2497 | 0.683 | 1.000 | -18.667 | -54.396 |
| 处女座 | total_redeem_amt | 2497 | 0.856 | 1.185 | -23.541 | -34.034 |
| 天秤座 | total_purchase_amt | 2910 | 0.538 | 1.156 | -12.817 | -19.690 |
| 天秤座 | total_redeem_amt | 2910 | 0.637 | 1.090 | -27.608 | -16.356 |
| 天蝎座 | total_purchase_amt | 2640 | 0.561 | 0.984 | 4.729 | -20.850 |
| 天蝎座 | total_redeem_amt | 2640 | 0.789 | 1.018 | 1.404 | -14.485 |
| 射手座 | total_purchase_amt | 2336 | 0.651 | 1.029 | 3.176 | -7.189 |
| 射手座 | total_redeem_amt | 2336 | 0.565 | 0.878 | -3.898 | -19.875 |
| 巨蟹座 | total_purchase_amt | 2202 | 0.600 | 1.361 | -5.768 | -27.906 |
| 巨蟹座 | total_redeem_amt | 2202 | 0.570 | 1.030 | -7.602 | -22.472 |
| 摩羯座 | total_purchase_amt | 2280 | 0.609 | 1.072 | 20.591 | -15.479 |
| 摩羯座 | total_redeem_amt | 2280 | 0.696 | 0.976 | 6.188 | -18.595 |
| 水瓶座 | total_purchase_amt | 2336 | 0.607 | 1.125 | 0.252 | -27.060 |
| 水瓶座 | total_redeem_amt | 2336 | 0.594 | 0.943 | -3.607 | 8.260 |
| 狮子座 | total_purchase_amt | 2387 | 0.730 | 1.070 | -6.384 | -37.677 |
| 狮子座 | total_redeem_amt | 2387 | 0.786 | 0.950 | -27.719 | -56.664 |
| 白羊座 | total_purchase_amt | 1992 | 0.708 | 1.001 | -2.594 | -24.331 |
| 白羊座 | total_redeem_amt | 1992 | 0.592 | 1.094 | 10.137 | 0.535 |
| 金牛座 | total_purchase_amt | 2108 | 0.630 | 1.000 | 9.846 | -27.428 |
| 金牛座 | total_redeem_amt | 2108 | 0.608 | 1.147 | 1.284 | -25.721 |

</details>

<details><summary>Cohort differences and sign consistency across six months</summary>

| field | comparison | target | metric | difference | months_with_same_sign | months_checked |
|---|---|---|---|---|---|---|
| sex | 1 minus 0 | total_purchase_amt | weekend_over_weekday | -0.007 | 3.000 | 6.000 |
| sex | 1 minus 0 | total_purchase_amt | payday_over_other | 0.031 | 4.000 | 6.000 |
| sex | 1 minus 0 | total_purchase_amt | aug_vs_jul_pct | 0.357 | — | — |
| sex | 1 minus 0 | total_redeem_amt | weekend_over_weekday | 0.024 | 5.000 | 6.000 |
| sex | 1 minus 0 | total_redeem_amt | payday_over_other | 0.043 | 3.000 | 6.000 |
| sex | 1 minus 0 | total_redeem_amt | aug_vs_jul_pct | 2.758 | — | — |
| city_sample_size | smaller minus larger | total_purchase_amt | weekend_over_weekday | -0.056 | 5.000 | 6.000 |
| city_sample_size | smaller minus larger | total_purchase_amt | payday_over_other | -0.155 | 4.000 | 6.000 |
| city_sample_size | smaller minus larger | total_purchase_amt | aug_vs_jul_pct | 14.982 | — | — |
| city_sample_size | smaller minus larger | total_redeem_amt | weekend_over_weekday | 0.069 | 4.000 | 6.000 |
| city_sample_size | smaller minus larger | total_redeem_amt | payday_over_other | 0.166 | 3.000 | 6.000 |
| city_sample_size | smaller minus larger | total_redeem_amt | aug_vs_jul_pct | 7.593 | — | — |

</details>

Weekend purchase intensity is similar across the two sex codes (0.64× and 0.63× their weekday levels). August purchase growth spans -1.4% to +13.5% across the three city sample-size groups. The sign-consistency table shows how often calendar differences recur in the individual months.

### Macro correlations

Pearson r pairs the target on t with the macro quote on t−lag (calendar days), across March–August. The main table uses observed quotes only, with pairwise deletion. JSON also gives past-only forward-filled quotes and seven-day changes of both series on the forward-filled calendar. Serial correlation, calendar effects and trends limit causal interpretation.

| target | macro | lag_days | n | r |
|---|---|---|---|---|
| consume_turnover | Interest_9_M | 14 | 127 | -0.634 |
| total_purchase_amt | Interest_3_M | 0 | 127 | 0.424 |
| total_purchase_turnover | Interest_3_M | 0 | 127 | 0.386 |
| direct_purchase_turnover | Interest_3_M | 0 | 127 | 0.383 |
| net_flow | Interest_3_M | 1 | 128 | 0.383 |
| total_redeem_turnover | Interest_1_M | 0 | 127 | 0.363 |
| total_redeem_amt | Interest_1_M | 0 | 127 | 0.350 |
| tftocard_turnover | Interest_1_M | 0 | 127 | 0.343 |

<details><summary>All observed-quote lag correlations · total_purchase_amt, total_redeem_amt, net_flow</summary>

| macro | lag_days | total_purchase_amt | total_redeem_amt | net_flow | paired days |
|---|---|---|---|---|---|
| Interest_1_M | 0 | -0.029 | 0.350 | -0.289 | 127 |
| Interest_1_M | 1 | -0.102 | 0.338 | -0.376 | 128 |
| Interest_1_M | 7 | 0.040 | 0.237 | -0.165 | 127 |
| Interest_1_M | 14 | 0.218 | -0.061 | 0.220 | 127 |
| Interest_1_M | 30 | 0.106 | 0.025 | 0.070 | 125 |
| Interest_1_W | 0 | -0.245 | -0.037 | -0.149 | 127 |
| Interest_1_W | 1 | -0.186 | -0.077 | -0.094 | 128 |
| Interest_1_W | 7 | -0.094 | -0.224 | 0.112 | 127 |
| Interest_1_W | 14 | 0.085 | -0.230 | 0.254 | 127 |
| Interest_1_W | 30 | 0.089 | 0.060 | 0.018 | 125 |
| Interest_1_Y | 0 | -0.078 | -0.082 | 0.007 | 127 |
| Interest_1_Y | 1 | 0.056 | -0.124 | 0.154 | 128 |
| Interest_1_Y | 7 | -0.031 | -0.063 | 0.028 | 127 |
| Interest_1_Y | 14 | -0.177 | -0.081 | -0.073 | 127 |
| Interest_1_Y | 30 | 0.018 | 0.081 | -0.068 | 125 |
| Interest_2_W | 0 | -0.235 | 0.131 | -0.271 | 127 |
| Interest_2_W | 1 | -0.217 | 0.035 | -0.215 | 128 |
| Interest_2_W | 7 | -0.115 | -0.127 | 0.015 | 127 |
| Interest_2_W | 14 | 0.102 | -0.187 | 0.232 | 127 |
| Interest_2_W | 30 | -0.041 | 0.050 | -0.090 | 125 |
| Interest_3_M | 0 | 0.424 | 0.016 | 0.295 | 127 |
| Interest_3_M | 1 | 0.372 | -0.076 | 0.383 | 128 |
| Interest_3_M | 7 | 0.340 | -0.078 | 0.332 | 127 |
| Interest_3_M | 14 | 0.357 | -0.049 | 0.320 | 127 |
| Interest_3_M | 30 | 0.274 | 0.051 | 0.196 | 125 |
| Interest_6_M | 0 | 0.388 | 0.029 | 0.258 | 127 |
| Interest_6_M | 1 | 0.334 | -0.052 | 0.330 | 128 |
| Interest_6_M | 7 | 0.290 | -0.013 | 0.238 | 127 |
| Interest_6_M | 14 | 0.294 | 0.067 | 0.175 | 127 |
| Interest_6_M | 30 | 0.203 | 0.131 | 0.048 | 125 |
| Interest_9_M | 0 | 0.371 | 0.106 | 0.187 | 127 |
| Interest_9_M | 1 | 0.317 | 0.019 | 0.255 | 128 |
| Interest_9_M | 7 | 0.276 | 0.078 | 0.151 | 127 |
| Interest_9_M | 14 | 0.277 | 0.111 | 0.127 | 127 |
| Interest_9_M | 30 | 0.194 | 0.124 | 0.047 | 125 |
| Interest_O_N | 0 | -0.408 | -0.045 | -0.260 | 127 |
| Interest_O_N | 1 | -0.376 | -0.020 | -0.305 | 128 |
| Interest_O_N | 7 | -0.358 | -0.105 | -0.194 | 127 |
| Interest_O_N | 14 | -0.271 | -0.174 | -0.070 | 127 |
| Interest_O_N | 30 | 0.114 | 0.032 | 0.071 | 125 |
| mfd_7daily_yield | 0 | 0.355 | 0.040 | 0.298 | 184 |
| mfd_7daily_yield | 1 | 0.354 | 0.046 | 0.291 | 184 |
| mfd_7daily_yield | 7 | 0.355 | 0.072 | 0.266 | 184 |
| mfd_7daily_yield | 14 | 0.361 | 0.078 | 0.266 | 184 |
| mfd_7daily_yield | 30 | 0.326 | 0.080 | 0.230 | 184 |
| mfd_daily_yield | 0 | 0.374 | 0.042 | 0.314 | 184 |
| mfd_daily_yield | 1 | 0.371 | 0.032 | 0.321 | 184 |
| mfd_daily_yield | 7 | 0.366 | 0.084 | 0.264 | 184 |
| mfd_daily_yield | 14 | 0.366 | 0.088 | 0.260 | 184 |
| mfd_daily_yield | 30 | 0.329 | 0.079 | 0.234 | 184 |

</details>

<details><summary>All observed-quote lag correlations · total_purchase_turnover, direct_purchase_turnover, total_redeem_turnover, consume_turnover, tftocard_turnover</summary>

| macro | lag_days | total_purchase_turnover | direct_purchase_turnover | total_redeem_turnover | consume_turnover | tftocard_turnover | paired days |
|---|---|---|---|---|---|---|---|
| Interest_1_M | 0 | -0.007 | -0.007 | 0.363 | 0.061 | 0.343 | 127 |
| Interest_1_M | 1 | -0.080 | -0.080 | 0.354 | 0.142 | 0.339 | 128 |
| Interest_1_M | 7 | 0.104 | 0.104 | 0.297 | 0.094 | 0.256 | 127 |
| Interest_1_M | 14 | 0.291 | 0.291 | 0.012 | -0.011 | -0.024 | 127 |
| Interest_1_M | 30 | 0.157 | 0.156 | 0.068 | -0.092 | 0.089 | 125 |
| Interest_1_W | 0 | -0.178 | -0.177 | 0.024 | 0.208 | -0.024 | 127 |
| Interest_1_W | 1 | -0.132 | -0.131 | -0.024 | 0.200 | -0.077 | 128 |
| Interest_1_W | 7 | -0.036 | -0.035 | -0.168 | 0.111 | -0.204 | 127 |
| Interest_1_W | 14 | 0.126 | 0.127 | -0.188 | 0.112 | -0.209 | 127 |
| Interest_1_W | 30 | 0.112 | 0.112 | 0.078 | -0.019 | 0.086 | 125 |
| Interest_1_Y | 0 | -0.111 | -0.111 | -0.117 | -0.134 | -0.094 | 127 |
| Interest_1_Y | 1 | 0.021 | 0.021 | -0.151 | -0.131 | -0.115 | 128 |
| Interest_1_Y | 7 | -0.071 | -0.071 | -0.101 | -0.027 | -0.086 | 127 |
| Interest_1_Y | 14 | -0.200 | -0.201 | -0.114 | -0.096 | -0.100 | 127 |
| Interest_1_Y | 30 | -0.012 | -0.012 | 0.053 | -0.120 | 0.079 | 125 |
| Interest_2_W | 0 | -0.172 | -0.171 | 0.187 | 0.205 | 0.142 | 127 |
| Interest_2_W | 1 | -0.165 | -0.164 | 0.084 | 0.249 | 0.033 | 128 |
| Interest_2_W | 7 | -0.045 | -0.044 | -0.061 | 0.213 | -0.131 | 127 |
| Interest_2_W | 14 | 0.160 | 0.161 | -0.128 | 0.117 | -0.170 | 127 |
| Interest_2_W | 30 | -0.000 | -0.000 | 0.085 | 0.077 | 0.077 | 125 |
| Interest_3_M | 0 | 0.386 | 0.383 | -0.009 | -0.558 | 0.095 | 127 |
| Interest_3_M | 1 | 0.344 | 0.341 | -0.102 | -0.521 | 0.010 | 128 |
| Interest_3_M | 7 | 0.294 | 0.291 | -0.113 | -0.586 | -0.001 | 127 |
| Interest_3_M | 14 | 0.296 | 0.293 | -0.099 | -0.601 | 0.021 | 127 |
| Interest_3_M | 30 | 0.193 | 0.190 | -0.021 | -0.519 | 0.084 | 125 |
| Interest_6_M | 0 | 0.295 | 0.292 | -0.051 | -0.594 | 0.067 | 127 |
| Interest_6_M | 1 | 0.263 | 0.260 | -0.123 | -0.574 | -0.002 | 128 |
| Interest_6_M | 7 | 0.194 | 0.191 | -0.100 | -0.607 | 0.018 | 127 |
| Interest_6_M | 14 | 0.190 | 0.187 | -0.030 | -0.598 | 0.084 | 127 |
| Interest_6_M | 30 | 0.108 | 0.106 | 0.046 | -0.496 | 0.146 | 125 |
| Interest_9_M | 0 | 0.263 | 0.260 | 0.010 | -0.608 | 0.126 | 127 |
| Interest_9_M | 1 | 0.235 | 0.232 | -0.063 | -0.580 | 0.055 | 128 |
| Interest_9_M | 7 | 0.173 | 0.170 | -0.017 | -0.630 | 0.097 | 127 |
| Interest_9_M | 14 | 0.173 | 0.171 | 0.012 | -0.634 | 0.123 | 127 |
| Interest_9_M | 30 | 0.104 | 0.102 | 0.043 | -0.513 | 0.144 | 125 |
| Interest_O_N | 0 | -0.325 | -0.323 | 0.027 | 0.436 | -0.056 | 127 |
| Interest_O_N | 1 | -0.316 | -0.314 | 0.040 | 0.433 | -0.055 | 128 |
| Interest_O_N | 7 | -0.290 | -0.288 | -0.043 | 0.462 | -0.126 | 127 |
| Interest_O_N | 14 | -0.193 | -0.191 | -0.105 | 0.448 | -0.196 | 127 |
| Interest_O_N | 30 | 0.169 | 0.170 | 0.077 | 0.200 | 0.028 | 125 |
| mfd_7daily_yield | 0 | 0.329 | 0.326 | 0.015 | -0.507 | 0.109 | 184 |
| mfd_7daily_yield | 1 | 0.328 | 0.325 | 0.021 | -0.507 | 0.115 | 184 |
| mfd_7daily_yield | 7 | 0.329 | 0.327 | 0.048 | -0.501 | 0.140 | 184 |
| mfd_7daily_yield | 14 | 0.336 | 0.333 | 0.055 | -0.494 | 0.142 | 184 |
| mfd_7daily_yield | 30 | 0.298 | 0.295 | 0.055 | -0.522 | 0.153 | 184 |
| mfd_daily_yield | 0 | 0.348 | 0.345 | 0.018 | -0.487 | 0.106 | 184 |
| mfd_daily_yield | 1 | 0.344 | 0.341 | 0.008 | -0.495 | 0.097 | 184 |
| mfd_daily_yield | 7 | 0.339 | 0.336 | 0.058 | -0.490 | 0.150 | 184 |
| mfd_daily_yield | 14 | 0.341 | 0.338 | 0.065 | -0.489 | 0.152 | 184 |
| mfd_daily_yield | 30 | 0.298 | 0.295 | 0.052 | -0.525 | 0.149 | 184 |

</details>
