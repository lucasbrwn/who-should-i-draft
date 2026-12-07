# Market-blend + no-cliff A/B (2026-11-29)

Rules (LOCKED 2026-11-29 before any of these boards was built or any result computed):
    boards    L0  current product: SeasonModel()
              M1  no cliff: SeasonModel(monotone=True). season.MONOTONE_UP inputs (last season's production:
                  yards, carries, targets, opportunity, expected TDs, points...) may only raise a projection
              B1  market blend: SeasonModel(market=0.5). Half the model, half AdpAnchor (what the player's ADP
                  slot at his position scored in the training seasons; undrafted -> position's undrafted average)
              MB  both: SeasonModel(monotone=True, market=0.5)
              the 0.5 is fixed in advance (not tuned). Every board for a season is trained on earlier seasons
              only. 2025 = seen. Team context stays in (that choice is open separately).
    metrics   mock  mock-draft edge of the sim drafter vs L0, 2021-24 (ECR opponents, 20 reps x 12 slots, same
                    seeds -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool vs L0, 2018-24
    decision  1. among M1, B1, MB the best mean mock edge is ADOPTED if its mock CI vs L0 is entirely above 0
                 and its rank CI vs L0 is not entirely below 0.
              2. else M1 is adopted as a product choice if it is not significantly worse than L0 on either
                 metric (its rule fixes a behaviour that is wrong on its face) - labelled a tie, not a model win.
                 The blends get no tie fallback (a bigger change; the earlier full ADP anchor lost badly).
              3. else L0 stays.
    reported  (no pass line) Bijan / Gibbs / McCaffrey 2026 + pick-1 by points per board; Bijan's 2026
              projection as his 2025 rushing yards/game is varied 50-95 (the cliff check); 2026 through Week 11
              (SEEN, partial season) Spearman next to ADP alone.

## Result

| board | mock edge vs L0 (2021-24) | by season | rank vs L0 (2018-24) |
| --- | --- | --- | --- |
| M1 | -19.616 [-35.037, -3.984] (960 paired drafts) | 2021 -68, 2022 -129, 2023 -59, 2024 +178 | -0.003 [-0.015, 0.010] |
| B1 | 1.495 [-14.080, 16.858] (960 paired drafts) | 2021 +25, 2022 -19, 2023 -61, 2024 +60 | 0.027 [0.015, 0.040] |
| MB | 35.241 [21.017, 49.204] (960 paired drafts) | 2021 +46, 2022 +31, 2023 -70, 2024 +134 | 0.025 [0.012, 0.039] |

- best mean mock edge: MB
- **ADOPT MB (significantly better mock drafts)**

## Reported (no pass line)

2026 board:

| board | Bijan (RB rank) | Jahmyr (RB rank) | Christian (RB rank) | pick-1 by points |
| --- | --- | --- | --- | --- |
| L0 | 186 (RB19) | 321 (RB1) | 192 (RB16) | Lamar Jackson |
| M1 | 217 (RB13) | 309 (RB1) | 249 (RB5) | Lamar Jackson |
| B1 | 225 (RB11) | 293 (RB1) | 228 (RB10) | Lamar Jackson |
| MB | 241 (RB6) | 287 (RB1) | 256 (RB4) | Lamar Jackson |

Cliff check - Bijan's 2026 projection as only his 2025 rushing yards/game changes:

| board | 50 yd/g | 60 yd/g | 65 yd/g | 70 yd/g | 75 yd/g | 80 yd/g | 87 yd/g | 95 yd/g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0 | 215 | 215 | 215 | 198 | 186 | 186 | 186 | 186 |
| M1 | 217 | 217 | 217 | 217 | 217 | 217 | 217 | 217 |
| B1 | 240 | 240 | 240 | 231 | 225 | 225 | 225 | 225 |
| MB | 241 | 241 | 241 | 241 | 241 | 241 | 241 | 241 |

2026 through Week 11 (SEEN data, partial season): Spearman with points so far, market top 2x starters:

| board | QB | RB | WR | TE | avg |
| --- | --- | --- | --- | --- | --- |
| L0 | 0.654 | 0.630 | 0.608 | 0.698 | 0.647 |
| M1 | 0.682 | 0.664 | 0.618 | 0.691 | 0.664 |
| B1 | 0.665 | 0.659 | 0.614 | 0.693 | 0.658 |
| MB | 0.679 | 0.670 | 0.611 | 0.686 | 0.661 |
| ADP alone | 0.669 | 0.668 | 0.591 | 0.692 | 0.655 |

