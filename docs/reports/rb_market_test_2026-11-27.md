# D1: RB rankings lean on the market vs current draft board, [2022, 2023, 2024] (2026-11-27)

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Lets do it"):
    challenger  RB season points on the board = 50/50 average of the season model (season_b) and an
                ADP-implied number: ADP position rank -> actual season PPR points, isotonic (more ADP rank =
                fewer points), fit on EARLIER seasons only (2022 board learns from 2021, 2023 from 2021-22,
                2024 from 2021-23). Weight 0.5 fixed in advance (nothing tuned). RBs without ADP keep
                season_b. QB / WR / TE unchanged.
    champion    the current board (season model B), rebuilt here the same way into a scratch folder.
    seasons     2022-2024 (2025 is "seen": final exam).
    KEEP the RB market lean only if BOTH:
      1. mock draft (src/backtest/mock_draft.py, 12 teams standard PPR, 10 reps x 12 slots): the sim
         drafter's edge with the new board minus with the current board, paired on the same drafts,
         95% CI entirely above 0. (The ADP drafter and the ECR opponents don't read the board, so this
         is also the change in sim's edge over the ADP drafter.)
      2. close pairs vs ECR (src/backtest/vs_consensus.py): RB "right when we disagree" does not drop by
         more than 2 points.
    Otherwise (including any tie) the current board stays.

| board | RB close pairs | we disagree | **RB right when we disagree** [95% CI] | all positions |
| --- | --- | --- | --- | --- |
| current | 607 | 267 | **46.4%** [34.9%, 59.0%] | 47.5% |
| rb_market | 607 | 250 | **47.6%** [35.6%, 59.8%] | 47.9% |

- Rule 2 (RB win rate drops by no more than 2 pts): PASS (change +1.2%)

- Rule 1 mock draft, sim edge with the RB-market board minus the current board (360 paired drafts): 5.847 [-12.925, 25.525]
  by season: 2022 -9.2, 2023 -44.5, 2024 +71.3
- Rule 1: FAIL (needs the CI entirely above 0)
- **Verdict: REJECT, current board stays**
