# Draft rankings A/B: longer history + top-of-board fixes (2026-11-28)

Rules (LOCKED 2026-11-27 before any result was computed):
    worlds      CUR   the current product: data from 2020, season model trained from 2021
                LONG  data from 2015 (same nflverse sources + FantasyPros ADP 2015-19), season model from 2016,
                      targets of 16-game seasons (<= 2020) scaled to 17 games. Built in a separate copy of the
                      project, so the product is untouched until a verdict.
    boards      C0  current recipe in CUR                  L0  current recipe in LONG
                L1  L0 without the Week 1 implied total    L2  L0 anchored on ADP (SeasonModel(anchor=True))
                L3  L1 + L2
                every board for a season is trained on earlier seasons only (walk-forward). 2025 = seen.
    metrics     mock   mock-draft edge of the sim drafter (src/backtest/mock_draft.py, standard PPR, 12 teams,
                       ECR opponents, 20 reps x 12 slots per season, same seeds for every board -> paired).
                       ECR snapshots exist from 2021, so: 2022-24 for C0 vs L0, 2021-24 for L* vs L0.
                rank   Spearman with actual season points within position on the draft pool (season.evaluate),
                       CI over season x position cells. 2022-24 for C0 vs L0, 2018-24 for L* vs L0.
                reported, no pass line: first round (mean actual points of each board's top 12 by VOR) and
                       sanity (how many of each board's top 12 had ADP 25+ or none).
    step 1      LONG replaces CUR unless L0 is significantly WORSE than C0 on mock or rank (CI entirely below 0).
                (More data is the expected-good default and is what makes the stronger tests possible; it must
                not hurt.) If step 1 fails, the product keeps CUR and the fixes get re-tested there.
    step 2      among L1, L2, L3, the one with the highest mean mock edge over L0 is ADOPTED if its mock CI vs
                L0 is entirely above 0 and its rank CI vs L0 is not entirely below 0.
                If none passes: L3 is adopted as a product choice if it is not significantly worse than L0 on
                either metric (else L2 on the same condition, else L0 stays) - labelled a tie, not a model win.
                (Agreed with Lucas beforehand: equal accuracy with a market-consistent top is the better product.)

## Step 1: longer history (L0 minus C0, 2022-24)

- mock edge: 37.621 [22.252, 53.376] (720 paired drafts); by season 2022 -36.4, 2023 +107.5, 2024 +41.8
- rank (Spearman): 0.029 [-0.000, 0.069]
- **Step 1: PASS - longer history replaces the current data**

## Step 2: fixes vs L0

| board | mock edge vs L0 (2021-24) | by season | rank vs L0 (2018-24) |
| --- | --- | --- | --- |
| L1 | -6.356 [-19.639, 6.051] (960 paired drafts) | 2021 -82, 2022 +40, 2023 +17, 2024 -0 | 0.002 [-0.006, 0.009] |
| L2 | -77.383 [-93.246, -62.011] (960 paired drafts) | 2021 -54, 2022 -73, 2023 -170, 2024 -12 | 0.002 [-0.012, 0.015] |
| L3 | -51.117 [-65.163, -36.555] (960 paired drafts) | 2021 -59, 2022 -38, 2023 -169, 2024 +61 | -0.001 [-0.017, 0.013] |

- best mean mock edge: L1
- **Step 2: REJECT - L0 stays**

## Reported (no pass line): first round + sanity

| board | seasons | top-12 mean actual points | top-12 picks with ADP 25+ or none | examples |
| --- | --- | --- | --- | --- |
| C0 | 2022-2024 | 246 | 9 | 2022 George Kittle (ADP 39.8); 2022 Michael Pittman (ADP 33.5); 2022 Keenan Allen (ADP 28.3); 2023 Justin Herbert (ADP 43.5) |
| L0 | 2022-2024 | 255 | 6 | 2022 Tee Higgins (ADP 33.8); 2022 George Kittle (ADP 39.8); 2022 Michael Pittman (ADP 33.5); 2024 Sam LaPorta (ADP 31.8) |
| L0 | 2018-2024 | 257 | 16 | 2018 Tyreek Hill (ADP 26.8); 2019 Leonard Fournette (ADP 25.8); 2019 George Kittle (ADP 28.2); 2019 Keenan Allen (ADP 25.2) |
| L1 | 2018-2024 | 250 | 18 | 2018 Zach Ertz (ADP 35.0); 2019 Leonard Fournette (ADP 25.8); 2019 George Kittle (ADP 28.2); 2019 Keenan Allen (ADP 25.2) |
| L2 | 2018-2024 | 241 | 20 | 2018 Tyreek Hill (ADP 26.8); 2018 Stefon Diggs (ADP 29.8); 2018 Cam Newton (ADP 63.4); 2019 Keenan Allen (ADP 25.2) |
| L3 | 2018-2024 | 242 | 19 | 2018 Tyreek Hill (ADP 26.8); 2018 Stefon Diggs (ADP 29.8); 2018 Cam Newton (ADP 63.4); 2019 Kerryon Johnson (ADP 29.3) |

**Result: LONG history; board recipe L0.**

## Notes (written after scoring)

- **This is the second run.** The first run (same locked rules) was scored, then discarded: while applying it, two
  identical runs of the product gave 2026 projections up to 30 points apart. Cause: players tied on ADP (common in
  the 2015-19 files) got a random `adp_pos_rank` in every process (`unique()` without a fixed row order). Fixed in
  `adp_inputs` and `consensus.load_adp`; three separate runs now give identical projections. Everything was rebuilt
  and re-drafted with the fix. First run for the record: step 1 +74.9 [61.3, 89.3], L1 -18.8, L2 -81.5, L3 -88.3 -
  same verdicts, but the long-history gain was about half as big once the noise was removed.
- **Applied:** data from 2015, season model trained from 2016, board recipe unchanged (L0). The weekly start/sit model
  keeps training from 2020 (`WEEKLY_FIRST_SEASON` in `src/predict/week.py`): this test never measured it.
- **2026 pick 1 (draft room recommender, pick 1 of 12):** Jahmyr Gibbs in standard PPR, half PPR and standard.
  Amon-Ra St. Brown is 3rd-4th (WR3).
- **Not fixed: Bijan Robinson is RB19 (~180 points; on pace for ~290).** The season model stacks several Atlanta
  negatives (backup QB starting, new head coach, new QB, Week 1 implied total 17, win total 7.5, a new RB arriving).
  Dropping the implied total (L1) was a tie overall, not an improvement, so it is not adopted on his account.
- Data quirks: the 2016 Week 1 roster is pre-cutdown (~300 extra camp players with no ADP, ~0 points; training only).
  ADP top-200 match rate 2015-19: 192-199/200 (misses: players off rosters that year; FantasyPros lists Jordan Matthews as a TE).
- C0's 2022 board trained on a single season (2021, 590 rows), part of why longer history helps most in 2022-23.
