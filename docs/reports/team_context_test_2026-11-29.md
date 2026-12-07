# Team-context A/B (2026-11-29)

Rules (LOCKED 2026-11-29 before any result was computed):
    boards    L0  current product (SeasonModel(), data from 2015, trained from 2016)
              T1  team context capped: SeasonModel(team_cap=0.10). Team inputs (season.TEAM_CONTEXT) may move a
                  projection at most 10% from the same player's projection with his team set to typical
              T2  team context dropped: SeasonModel(drop=TEAM_CONTEXT)
              every board for a season is trained on earlier seasons only. 2025 = seen.
    metrics   mock  mock-draft edge of the sim drafter vs L0, 2021-24 (ECR opponents, 20 reps x 12 slots,
                    same seeds -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool vs L0, 2018-24
    decision  1. best mean mock edge of T1/T2 ADOPTED if its mock CI vs L0 is entirely above 0 and its rank CI
                 is not entirely below 0.
              2. else T1 adopted as a product choice if not significantly worse than L0 on either metric (it
                 keeps the team information but stops the pile-on) - labelled a tie; else T2 on the same
                 condition; else L0 stays.
    reported  (no pass line) Bijan 2026 projection + RB rank on each board; "sunk elites" per board 2018-24:
              players with an ADP rank of 1-6 at their position projected outside their position's top 12,
              with their actual finish.

## Result

| board | mock edge vs L0 (2021-24) | by season | rank vs L0 (2018-24) |
| --- | --- | --- | --- |
| T1 | -0.922 [-13.125, 11.979] (960 paired drafts) | 2021 -73, 2022 +50, 2023 -2, 2024 +21 | 0.002 [-0.001, 0.005] |
| T2 | 38.093 [24.100, 52.400] (960 paired drafts) | 2021 -37, 2022 +95, 2023 +13, 2024 +81 | 0.003 [-0.006, 0.012] |

- best mean mock edge: T2
- **ADOPT T2 (significantly better mock drafts)**

## Reported (no pass line)

Bijan Robinson, 2026 board:

| board | Bijan projection | RB rank | Gibbs projection | pick-1 by points |
| --- | --- | --- | --- | --- |
| L0 | 186 | RB19 | 321 | Lamar Jackson |
| T1 | 242 | RB10 | 321 | Lamar Jackson |
| T2 | 208 | RB13 | 292 | Jalen Hurts |

Sunk elites (ADP top 6 at the position, projected outside the top 12), 2018-24:

- L0: 24: 2018 Russell Wilson (QB: ADP QB4, projected QB13, finished QB9); 2018 Deshaun Watson (QB: ADP QB3, projected QB18, finished QB4); 2018 Odell Beckham Jr. (WR: ADP WR3, projected WR13, finished WR15); 2019 Patrick Mahomes (QB: ADP QB1, projected QB15, finished QB7); 2019 Matt Ryan (QB: ADP QB5, projected QB17, finished QB11); 2019 David Johnson (RB: ADP RB5, projected RB13, finished RB36); 2019 Aaron Rodgers (QB: ADP QB3, projected QB18, finished QB9); 2019 Drew Brees (QB: ADP QB6, projected QB19, finished QB21)
- T1: 17: 2018 Deshaun Watson (QB: ADP QB3, projected QB18, finished QB4); 2019 Patrick Mahomes (QB: ADP QB1, projected QB15, finished QB7); 2019 Matt Ryan (QB: ADP QB5, projected QB17, finished QB11); 2019 David Johnson (RB: ADP RB5, projected RB14, finished RB36); 2019 Aaron Rodgers (QB: ADP QB3, projected QB18, finished QB9); 2019 Drew Brees (QB: ADP QB6, projected QB19, finished QB21); 2019 Davante Adams (WR: ADP WR2, projected WR16, finished WR23); 2019 O.J. Howard (TE: ADP TE5, projected TE14, finished TE29)
- T2: 21: 2018 Deshaun Watson (QB: ADP QB3, projected QB16, finished QB4); 2018 Aaron Rodgers (QB: ADP QB1, projected QB17, finished QB6); 2018 Todd Gurley (RB: ADP RB1, projected RB13, finished RB3); 2018 Jimmy Graham (TE: ADP TE4, projected TE18, finished TE12); 2019 Aaron Rodgers (QB: ADP QB3, projected QB16, finished QB9); 2019 Drew Brees (QB: ADP QB6, projected QB18, finished QB21); 2019 Matt Ryan (QB: ADP QB5, projected QB19, finished QB11); 2019 Davante Adams (WR: ADP WR2, projected WR14, finished WR23)
