# Next Gen Stats A/B (2026-11-29)

Rules (LOCKED 2026-11-29 before any board with Next Gen Stats was built or any result computed):
    boards    L0  current product: SeasonModel()                (no Next Gen Stats)
              N1  L0 + last season's Next Gen Stats: SeasonModel(ngs=True)
              T2  team context dropped: SeasonModel(drop=TEAM_CONTEXT)   (team-context A/B winner, decision
                  still open with Lucas)
              N2  T2 + Next Gen Stats: SeasonModel(drop=TEAM_CONTEXT, ngs=True)
              every board for a season is trained on earlier seasons only. 2025 = seen. NGS starts in 2016, so
              its inputs exist for boards from 2017 (the 2016 training rows are blank, as for any missing input).
    metrics   mock  mock-draft edge of the sim drafter, 2021-24 (ECR opponents, 20 reps x 12 slots, same seeds
                    -> paired; src/backtest/draft_history_test.py mock_diff)
              rank  Spearman with actual season points within position on the draft pool, 2018-24
    decision  1. PRIMARY  N1 vs L0: Next Gen Stats ADOPTED if the mock CI is entirely above 0 and the rank CI
                 is not entirely below 0. Else REJECTED (a tie is a reject: the inputs are new complexity).
              2. N2 vs T2: same rule, reported, so the open team-context choice is made knowing whether Next
                 Gen Stats helps in that world too. It does not change rule 1.
    reported  (no pass line) Bijan / Gibbs / McCaffrey 2026 projections + RB rank and pick-1 by points on each
              board; RB-only mock-free check: rank Spearman for RBs alone, 2018-24; 2026 through Week 11
              (SEEN data, partial season): Spearman with points so far within position on the market top 2x
              starters, next to ADP alone.

## Result

| comparison | mock edge (2021-24) | by season | rank (2018-24) | RB rank only |
| --- | --- | --- | --- | --- |
| N1 - L0 | 11.970 [-2.371, 25.760] (960 paired drafts) | 2021 +1, 2022 +40, 2023 -43, 2024 +49 | 0.002 [-0.007, 0.012] | +0.010 (mean of 7 seasons) |
| N2 - T2 | -31.741 [-45.356, -17.300] (960 paired drafts) | 2021 -181, 2022 +53, 2023 -71, 2024 +71 | -0.007 [-0.017, 0.001] | -0.008 (mean of 7 seasons) |

1. **REJECT - Next Gen Stats not used (N1 not significantly better than L0)**
2. With team context dropped (N2 vs T2), Next Gen Stats does not significantly help (reported; informs the team-context choice)

## Reported (no pass line)

2026 board:

| board | Bijan (RB rank) | Jahmyr (RB rank) | Christian (RB rank) | pick-1 by points |
| --- | --- | --- | --- | --- |
| L0 | 186 (RB19) | 321 (RB1) | 192 (RB16) | Lamar Jackson |
| N1 | 194 (RB15) | 304 (RB1) | 186 (RB18) | Lamar Jackson |
| T2 | 208 (RB13) | 292 (RB1) | 180 (RB21) | Jalen Hurts |
| N2 | 233 (RB8) | 270 (RB1) | 223 (RB10) | Lamar Jackson |

2026 through Week 11 (SEEN data, partial season): Spearman with points so far, market top 2x starters:

| board | QB | RB | WR | TE | avg |
| --- | --- | --- | --- | --- | --- |
| L0 | 0.654 | 0.630 | 0.608 | 0.698 | 0.647 |
| N1 | 0.667 | 0.641 | 0.590 | 0.698 | 0.649 |
| T2 | 0.646 | 0.634 | 0.590 | 0.690 | 0.640 |
| N2 | 0.667 | 0.651 | 0.582 | 0.673 | 0.643 |
| ADP alone | 0.669 | 0.668 | 0.591 | 0.692 | 0.655 |

