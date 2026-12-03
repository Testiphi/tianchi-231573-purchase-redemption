# Wave 2 component forecasts

CV5 averages five calendar-month linear scores. CV10 averages ten overlapping 30-day forecasts. August is the August CV5 fold. These historical windows informed model development. September has forecasts only.

| Model | CV5 | CV10 | August |
| --- | --- | --- | --- |
| a1_eb_periodic_robust | 159.70 | 152.12 | 157.57 |
| w2_b1_comp_eb_simshare | 155.88 | 152.93 | 148.42 |
| w2_b4_comp_lgbm_resid_simshare | 152.65 | 148.88 | 152.13 |
| w2_b2_comp_huber_qend_simshare | 150.18 | 146.36 | 148.53 |
| comp_l1_simshare | 146.73 | 145.96 | 156.39 |
| comp_huber_simshare | 143.75 | 141.11 | 163.00 |
| w2_b3_comp_l1_qend_simshare | 142.91 | 138.71 | 136.82 |

## Ledger checks

Each distinct cutoff and horizon was refitted with all post-cutoff observations replaced in both inputs. The full ledgers matched exactly. Component sums, opening and closing balances, and rounded interest on the two-day-lagged opening balance matched to the fen on every day, including September.

| Model | CV5 share MAPE | CV10 share MAPE | Cutoff/horizon checks |
| --- | --- | --- | --- |
| w2_b1_comp_eb_simshare | 2.344% | 4.041% | 14 |
| w2_b2_comp_huber_qend_simshare | 2.559% | 4.440% | 14 |
| w2_b3_comp_l1_qend_simshare | 2.276% | 4.569% | 14 |
| w2_b4_comp_lgbm_resid_simshare | 2.689% | 4.464% | 14 |

The 2.8% target applies to pooled CV5 share MAPE across 153 forecasts. The per-model component score files also give each month's error.

## L1 accounting-sum bias

Volume bias divides the sum of forecasts by the sum of actuals and subtracts one. Daily relative bias averages each day's signed percentage error. Each CV10 origin contributes its own forecast for an overlapping date.

| Scheme | Total | Volume bias | Mean daily relative bias |
| --- | --- | --- | --- |
| CV5 | purchase | -0.34% | +1.55% |
| CV5 | redeem | +1.59% | +3.99% |
| CV10 | purchase | +1.22% | +3.30% |
| CV10 | redeem | +0.50% | +3.56% |

## September transfer assumptions

The structural quarter-end adjustment applies on official workdays in September. Balance transfers require positive historical contrasts in at least two quarters. Level and calendar estimates use the August 31 cutoff. The residual trees can make an additional correction to B4's structural forecast.

| Model | Transfer to balance | Transfer to card | Historical quarter contrasts |
| --- | --- | --- | --- |
| w2_b1_comp_eb_simshare | +8.28% | +25.06% | 3 |
| w2_b2_comp_huber_qend_simshare | +7.25% | +21.24% | 3 |
| w2_b3_comp_l1_qend_simshare | +8.29% | +22.94% | 3 |
| w2_b4_comp_lgbm_resid_simshare | +8.28% | +25.06% | 3 |

## Calendar slices

Cells show total linear score. Month start/end overlaps the other slices. Small counts are shown so the holiday scores can be interpreted.

### CV5

| Slice | Days | A1 | W1 L1 | W1 Huber | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| makeup_workday | 1 | 128.85 | 107.99 | 48.45 | 126.43 | 108.33 | 92.60 | 130.08 |
| month_start_end | 30 | 162.42 | 145.97 | 154.25 | 160.26 | 141.41 | 121.49 | 158.12 |
| normal_weekend | 38 | 151.85 | 150.98 | 123.13 | 159.08 | 155.27 | 150.53 | 157.94 |
| normal_workday | 100 | 166.60 | 149.52 | 156.57 | 157.70 | 149.09 | 141.03 | 152.79 |
| post_holiday_return | 2 | 99.02 | 102.94 | 52.76 | 48.34 | 80.02 | 98.98 | 50.90 |
| pre_holiday_workday | 3 | 183.28 | 63.97 | 137.41 | 145.40 | 189.20 | 112.10 | 119.93 |
| statutory_holiday | 9 | 126.39 | 141.88 | 123.68 | 154.93 | 150.34 | 160.20 | 167.56 |

### CV10

| Slice | Days | A1 | W1 L1 | W1 Huber | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| makeup_workday | 2 | 109.51 | 149.15 | 69.00 | 115.90 | 97.37 | 107.93 | 123.38 |
| month_start_end | 57 | 156.06 | 156.55 | 155.79 | 156.24 | 137.55 | 123.52 | 150.84 |
| normal_weekend | 74 | 140.83 | 148.71 | 116.74 | 152.35 | 149.17 | 143.12 | 148.84 |
| normal_workday | 197 | 159.43 | 148.80 | 154.74 | 155.27 | 145.67 | 136.80 | 150.13 |
| post_holiday_return | 4 | 72.79 | 84.15 | 45.63 | 39.72 | 61.58 | 94.68 | 42.24 |
| pre_holiday_workday | 6 | 165.26 | 97.42 | 136.86 | 147.37 | 198.64 | 138.63 | 129.50 |
| statutory_holiday | 17 | 135.59 | 132.34 | 121.67 | 161.24 | 149.30 | 155.63 | 169.57 |

### August

| Slice | Days | A1 | W1 L1 | W1 Huber | B1 | B2 | B3 | B4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| month_start_end | 6 | 128.24 | 112.85 | 135.33 | 136.92 | 128.20 | 122.20 | 146.72 |
| normal_weekend | 10 | 147.74 | 151.95 | 148.95 | 155.94 | 156.75 | 138.44 | 160.87 |
| normal_workday | 21 | 162.24 | 158.51 | 169.69 | 144.84 | 144.62 | 136.06 | 147.97 |

[All aggregate metrics](comparison.csv) · [All slice metrics](calendar_slices.csv)

- w2_b1_comp_eb_simshare · [CV5 ledger](../w2_b1_comp_eb_simshare/components_cv5.csv) · [CV10 ledger](../w2_b1_comp_eb_simshare/components_cv10.csv) · [September ledger](../w2_b1_comp_eb_simshare/components_201409.csv) · [Origin checks and transfer premiums](../w2_b1_comp_eb_simshare/origin_checks.json)
- w2_b2_comp_huber_qend_simshare · [CV5 ledger](../w2_b2_comp_huber_qend_simshare/components_cv5.csv) · [CV10 ledger](../w2_b2_comp_huber_qend_simshare/components_cv10.csv) · [September ledger](../w2_b2_comp_huber_qend_simshare/components_201409.csv) · [Origin checks and transfer premiums](../w2_b2_comp_huber_qend_simshare/origin_checks.json)
- w2_b3_comp_l1_qend_simshare · [CV5 ledger](../w2_b3_comp_l1_qend_simshare/components_cv5.csv) · [CV10 ledger](../w2_b3_comp_l1_qend_simshare/components_cv10.csv) · [September ledger](../w2_b3_comp_l1_qend_simshare/components_201409.csv) · [Origin checks and transfer premiums](../w2_b3_comp_l1_qend_simshare/origin_checks.json)
- w2_b4_comp_lgbm_resid_simshare · [CV5 ledger](../w2_b4_comp_lgbm_resid_simshare/components_cv5.csv) · [CV10 ledger](../w2_b4_comp_lgbm_resid_simshare/components_cv10.csv) · [September ledger](../w2_b4_comp_lgbm_resid_simshare/components_201409.csv) · [Origin checks and transfer premiums](../w2_b4_comp_lgbm_resid_simshare/origin_checks.json)
