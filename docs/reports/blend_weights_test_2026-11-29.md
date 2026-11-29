# Per-position blend weights vs the equal blend (2026-11-29)

Rules (LOCKED 2026-11-29 before any weighted result was computed):
    data      the expert_blend backtest frame (src/backtest/expert_blend.py build): 2022-24, our expected
              points (walk-forward), ESPN historical projection, FantasyPros ECR -> points. 2025 = seen.
    weights   per position, (w_ours, w_espn, w_fp) on a 0.05 grid, each >= 0.05, summing to 1, chosen to
              minimise MAE on player-weeks with all three numbers. Leave-one-season-out: each season is
              scored with weights fit on the OTHER two seasons. Missing source -> renormalise over the
              ones present (same as the equal blend).
    capped    the same, but w_espn <= 1/3. Why: the backtest's ESPN number is ESPN's FINAL projection
              (can include late news); live we snapshot ESPN Thursday/Saturday, so the backtest flatters
              ESPN and fitted weights would lean on it more than live use deserves.
    metric    PRIMARY paired MAE (weighted minus equal) on all held-out player-weeks with all three
              numbers, player-level bootstrap 95% CI (negative = weighted better).
              GUARD   start/sit head-to-head vs FantasyPros and vs ESPN must not be significantly worse
              than 50% (CI upper bound above 50%), same pairs as the blend test.
    decision  1. "capped" is ADOPTED if its MAE CI is entirely below 0 and it passes the guard.
              2. else if the uncapped fit passes AND its weights never give ESPN more than 1/3, ADOPT it.
              3. else KEEP the equal blend. Uncapped results are always reported, never adopted on their
                 own when ESPN > 1/3 (the backtest bias above).
              If adopted: weights refit on all of 2022-24, saved to models/blend_weights.json, used live.

## capped

Weights used (ours, ESPN, FP), fit on the other two seasons:

| held-out season | QB | RB | WR | TE |
| --- | --- | --- | --- | --- |
| 2022 | 0.20 / 0.30 / 0.50 | 0.65 / 0.30 / 0.05 | 0.35 / 0.30 / 0.35 | 0.65 / 0.30 / 0.05 |
| 2023 | 0.15 / 0.30 / 0.55 | 0.50 / 0.30 / 0.20 | 0.40 / 0.30 / 0.30 | 0.65 / 0.30 / 0.05 |
| 2024 | 0.25 / 0.30 / 0.45 | 0.45 / 0.30 / 0.25 | 0.35 / 0.30 / 0.35 | 0.65 / 0.30 / 0.05 |

- MAE capped minus equal: **-0.0025 [-0.0088, +0.0038]** on 14,662 player-weeks (by position: QB -0.002, RB +0.003, WR +0.002, TE -0.016)
- start/sit vs FantasyPros 52.4% [50.3%, 54.3%]; vs ESPN 52.3% [50.7%, 53.9%] -> guard passed
- equal blend for reference: vs FP 53.0%, vs ESPN 52.9%

## uncapped

Weights used (ours, ESPN, FP), fit on the other two seasons:

| held-out season | QB | RB | WR | TE |
| --- | --- | --- | --- | --- |
| 2022 | 0.15 / 0.70 / 0.15 | 0.45 / 0.50 / 0.05 | 0.30 / 0.60 / 0.10 | 0.30 / 0.65 / 0.05 |
| 2023 | 0.15 / 0.60 / 0.25 | 0.30 / 0.65 / 0.05 | 0.35 / 0.45 / 0.20 | 0.40 / 0.55 / 0.05 |
| 2024 | 0.25 / 0.45 / 0.30 | 0.40 / 0.50 / 0.10 | 0.35 / 0.30 / 0.35 | 0.50 / 0.45 / 0.05 |

- MAE uncapped minus equal: **-0.0077 [-0.0154, -0.0001]** on 14,662 player-weeks (by position: QB -0.011, RB -0.021, WR +0.009, TE -0.021)
- start/sit vs FantasyPros 52.7% [50.9%, 54.7%]; vs ESPN 52.4% [50.6%, 54.2%] -> guard passed
- equal blend for reference: vs FP 53.0%, vs ESPN 52.9%

## Verdict (rules locked before the run)

**KEEP the equal blend**
