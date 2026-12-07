# Season projections backtest (2026-11-29)

Walk-forward: each season's boards use earlier seasons only. 2025 untouched. Standard PPR.
Spearman correlation with actual season points, within position, on the draft pool
(players any board ranks top 2x starters: QB 48, RB 72, WR 96, TE 36). Higher = better.

| position | naive | a_season | season_b | B - naive [95% CI over seasons x positions] |
| --- | --- | --- | --- | --- |
| QB | 0.487 | 0.718 | 0.722 | 0.234 [0.126, 0.406] |
| RB | 0.522 | 0.607 | 0.709 | 0.187 [0.018, 0.304] |
| WR | 0.493 | 0.565 | 0.712 | 0.219 [0.174, 0.263] |
| TE | 0.518 | 0.519 | 0.680 | 0.162 [0.109, 0.262] |
| ALL | 0.505 | 0.602 | 0.706 | 0.201 [0.144, 0.260] |

Per season:

| season | position | players | naive | a_season | season_b |
| --- | --- | --- | --- | --- | --- |
| 2022 | QB | 58 | 0.590 | 0.736 | 0.716 |
| 2022 | RB | 94 | 0.473 | 0.574 | 0.713 |
| 2022 | TE | 44 | 0.673 | 0.635 | 0.782 |
| 2022 | WR | 121 | 0.525 | 0.588 | 0.746 |
| 2023 | QB | 61 | 0.493 | 0.695 | 0.663 |
| 2023 | RB | 91 | 0.447 | 0.614 | 0.750 |
| 2023 | TE | 48 | 0.392 | 0.429 | 0.654 |
| 2023 | WR | 121 | 0.486 | 0.532 | 0.659 |
| 2024 | QB | 61 | 0.379 | 0.724 | 0.786 |
| 2024 | RB | 90 | 0.647 | 0.632 | 0.665 |
| 2024 | TE | 44 | 0.489 | 0.493 | 0.605 |
| 2024 | WR | 121 | 0.469 | 0.575 | 0.732 |
