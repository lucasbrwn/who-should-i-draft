# Mock-draft test (2026-11-27)

Standard PPR, 12 teams, 2022-24 (2025 untouched). Opponents draft from preseason ECR + noise. Scored on each team's actual season (best lineup every week). Rules in src/backtest/mock_draft.py.

| drafter | drafts | avg points | edge vs league avg [95% CI] | finishes 1st | avg rank |
| --- | --- | --- | --- | --- | --- |
| sim | 360 | 1936 | 81.091 [66.233, 96.017] | 8.6% | 5.01 |
| vor | 360 | 1864 | 4.666 [-12.332, 20.827] | 5.0% | 6.49 |
| adp | 360 | 1855 | 8.452 [-13.366, 30.219] | 11.9% | 6.24 |

Paired differences (same drafts):

| comparison | edge difference [95% CI] |
| --- | --- |
| sim - vor | 76.425 [60.599, 92.888] |
| sim - adp | 72.639 [48.245, 96.671] |
| vor - adp | -3.787 [-29.280, 22.870] |

By season (edge vs league average):

| season | sim | vor | adp |
| --- | --- | --- | --- |
| 2022 | 122 | -11 | 144 |
| 2023 | 60 | 13 | -48 |
| 2024 | 61 | 12 | -70 |

Mistake audit (share of drafts with each error; target 0%):

| mistake | sim | vor | adp |
| --- | --- | --- | --- |
| QB in rounds 1-2 (1-QB league) | 4.2% | 33.3% | 16.4% |
| 2 QBs before round 6 | 1.4% | 0.0% | 34.2% |
| 2 TEs before round 6 | 5.0% | 11.7% | 4.2% |
| K/DST before the last 2 rounds | 0.0% | 0.0% | 0.0% |
| empty starting slot | 0.6% | 3.3% | 41.4% |
