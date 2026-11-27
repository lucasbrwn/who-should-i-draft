# Week 11 2026 graded (2026-11-27)

Rules locked before grading: see the docstring of src/backtest/grade_week.py.

## Which prediction run each game used (last run before kickoff)

| game | run |
|---|---|
| 2026_11_ARI_KC | 2026_wk11_20261122T164520Z |
| 2026_11_BAL_CAR | 2026_wk11_20261122T164520Z |
| 2026_11_CIN_WAS | 2026_wk11_20261122T164520Z |
| 2026_11_IND_HOU | 2026_wk11_20261119T220016Z |
| 2026_11_JAX_NYG | 2026_wk11_20261122T164520Z |
| 2026_11_LV_DEN | 2026_wk11_20261122T164520Z |
| 2026_11_MIA_BUF | 2026_wk11_20261122T164520Z |
| 2026_11_MIN_SF | 2026_wk11_20261122T164520Z |
| 2026_11_NO_CHI | 2026_wk11_20261122T164520Z |
| 2026_11_NYJ_LAC | 2026_wk11_20261122T164520Z |
| 2026_11_PIT_PHI | 2026_wk11_20261122T164520Z |
| 2026_11_TB_DET | 2026_wk11_20261122T164520Z |
| 2026_11_TEN_DAL | 2026_wk11_20261122T164520Z |

Players graded: 309 played and were projected; 296 have all four numbers. 95 projected players did not play (no snaps; not scored).

## 1. Average miss (MAE, PPR points; lower is better), same players for every source

| source | MAE (all) | QB | RB | WR | TE |
|---|---|---|---|---|---|
| blend (product) | 3.94 | 4.48 | 3.88 | 4.51 | 2.82 |
| ours alone | 4.00 | 4.48 | 3.78 | 4.58 | 3.02 |
| ESPN | 3.77 | 4.42 | 3.76 | 4.25 | 2.74 |
| FantasyPros | 4.31 | 5.21 | 4.39 | 4.89 | 2.88 |

## 2. Start/sit head-to-head (win rate when we disagree with the market; 50% = tie)

| test | disagreements | win rate | 95% CI |
|---|---|---|---|
| blend vs FantasyPros | 164 | 51.8% | [36.6%, 67.6%] |
| blend vs ESPN | 202 | 44.1% | [30.4%, 57.3%] |
| ours alone vs FantasyPros | 229 | 48.0% | [35.4%, 60.2%] |
| ours alone vs ESPN | 262 | 43.1% | [31.8%, 55.6%] |

One week is a small sample: a CI that includes 50% means no proven difference this week.

## 3. Lucas's gut calls (locked blind before kickoff)

| player | gut | blend | ours | ESPN | FP | actual |
|---|---|---|---|---|---|---|
| George Pickens | 13.8 | 15.6 | 15.0 | 15.7 | 16.0 | 23.8 |
| Trey McBride | 16.8 | 12.9 | 11.4 | 13.1 | 14.2 | 14.8 |
| J.J. McCarthy | 15.9 | 14.0 | 13.3 | 13.4 | 15.2 | 14.2 |
| Justin Jefferson | 16.5 | 17.8 | 14.5 | 20.0 | 18.9 | 13.7 |
| Josh Downs | 11.2 | 10.2 | 8.2 | 9.2 | 13.1 | 9.9 |
| Jonathan Taylor | 11.7 | 14.0 | 11.8 | 16.6 | 13.7 | 6.7 |
| Tyler Warren | 7.2 | 9.6 | 9.3 | 8.6 | 11.0 | 3.2 |
| Tyler Allgeier | 6.8 | 9.7 | 11.5 | 7.1 | 10.6 | 2.3 |

MAE on these players: gut 3.91, blend (product) 4.48, ours alone 4.50, ESPN 4.74, FantasyPros 5.11
(8 of 9 gut-call players matched and played)

## Test result

PASS: every source was graded and this report was written (software test). Accuracy above is reported as measured.