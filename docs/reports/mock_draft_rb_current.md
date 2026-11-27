# Mock-draft test (2026-11-27)

Standard PPR, 12 teams, 2022-24 (2025 untouched). Opponents draft from preseason ECR + noise. Scored on each team's actual season (best lineup every week). Rules in src/backtest/mock_draft.py.

| drafter | drafts | avg points | edge vs league avg [95% CI] | finishes 1st | avg rank |
| --- | --- | --- | --- | --- | --- |
| sim | 360 | 1929 | 75.244 [59.608, 89.889] | 8.9% | 5.08 |
| vor | 360 | 1925 | 69.971 [56.028, 83.209] | 7.5% | 5.29 |
| adp | 360 | 1856 | 6.815 [-17.228, 29.046] | 10.8% | 6.25 |

Paired differences (same drafts):

| comparison | edge difference [95% CI] |
| --- | --- |
| sim - vor | 5.273 [-11.746, 20.178] |
| sim - adp | 68.430 [45.635, 92.456] |
| vor - adp | 63.157 [38.609, 88.240] |

By season (edge vs league average):

| season | sim | vor | adp |
| --- | --- | --- | --- |
| 2022 | 131 | 47 | 158 |
| 2023 | 104 | 84 | -53 |
| 2024 | -10 | 79 | -84 |

Mistake audit (share of drafts with each error; target 0%):

| mistake | sim | vor | adp |
| --- | --- | --- | --- |
| QB in rounds 1-2 (1-QB league) | 6.7% | 33.3% | 13.3% |
| 2 QBs before round 6 | 0.0% | 0.0% | 32.5% |
| 2 TEs before round 6 | 0.3% | 1.4% | 3.6% |
| K/DST before the last 2 rounds | 0.0% | 0.0% | 0.0% |
| empty starting slot | 0.0% | 0.0% | 37.2% |
