# Injury trend features vs current model, [2022, 2023, 2024] (2026-11-19)

Rules (LOCKED 2026-11-19 before any result was computed; Lucas chose option A):
    challenger  walk-forward boosting (tuned settings) on the current features + the 5 inj_* columns,
                shown as expected points = projection x chance he plays (same chance model as today)
    champion    current product: 1/3 blend of ours + ESPN + FantasyPros (src/backtest/expert_blend.py)
    seasons     2022-2024; 2025 is "seen" (final exam) and not used
    KEEP the new features only if BOTH:
      1. blend(challenger) vs FantasyPros "right when we disagree" is higher than blend(current) AND
         the two 95% CIs do not overlap
      2. blend(challenger) MAE is not worse than blend(current) by more than 0.02 points
    Otherwise (including any tie) the features are not added.
    REPORTED, not decisive: MAE on Questionable player-weeks only (where the weak point was).

| version | vs FantasyPros: disagreements | right [95% CI] | vs ESPN: disagreements | right [95% CI] |
| --- | --- | --- | --- | --- |
| blend_new | 8785 | **52.7%** [50.6%, 54.8%] | 13501 | **52.9%** [51.2%, 54.6%] |
| blend | 8823 | **53.0%** [50.9%, 55.0%] | 13516 | **52.9%** [51.2%, 54.6%] |
| challenger | 12394 | **49.8%** [48.1%, 51.5%] | 17890 | **50.7%** [49.4%, 52.3%] |
| expected | 12466 | **49.9%** [48.2%, 51.8%] | 17864 | **50.6%** [49.1%, 52.0%] |

MAE on 14,665 player-weeks with every source: blend_new 3.953, blend 3.953, challenger 4.099, expected 4.099

Questionable only (862 player-weeks, reported, not decisive): ours 4.658 / with trend 4.650; bias ours -2.44 / with trend -2.46

- Rule 1 (higher win rate, CIs don't overlap): FAIL
- Rule 2 (blend MAE not worse by > 0.02): PASS (+0.000)
- **Verdict: REJECT - features not added**
