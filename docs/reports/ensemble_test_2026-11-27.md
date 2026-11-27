# Ridge + boosting average vs boosting alone, [2022, 2023, 2024] (2026-11-27)

Rules (LOCKED 2026-11-19 before any result was computed; Lucas: "go"):
    challenger  ensemble = plain 50/50 average of ridge and boosting points-if-he-plays (walk-forward,
                same features, each week trained on earlier weeks only), x chance he plays.
                EQUAL WEIGHTS fixed in advance (nothing fitted, so nothing can overfit).
    champion    current product: 1/3 blend of boosting + ESPN + FantasyPros
    seasons     2022-2024; 2025 is "seen" (final exam) and not used
    KEEP the ensemble only if BOTH:
      1. blend(ensemble) vs FantasyPros "right when we disagree" is higher than blend(current) AND
         the two 95% CIs do not overlap
      2. blend(ensemble) MAE is not worse than blend(current) by more than 0.02 points
    Otherwise (including any tie) boosting alone stays.

| version | vs FantasyPros: disagreements | right [95% CI] | vs ESPN: disagreements | right [95% CI] |
| --- | --- | --- | --- | --- |
| blend_new | 8668 | **52.9%** [50.8%, 54.9%] | 13180 | **52.9%** [51.2%, 54.6%] |
| blend | 8823 | **53.0%** [50.8%, 55.0%] | 13516 | **52.9%** [51.2%, 54.5%] |
| ens | 12164 | **49.5%** [47.8%, 51.3%] | 17444 | **50.5%** [49.0%, 52.0%] |
| expected | 12466 | **49.9%** [48.3%, 51.6%] | 17864 | **50.6%** [49.0%, 52.0%] |
| ridge_exp | 12360 | **48.9%** [47.1%, 50.6%] | 17423 | **50.3%** [48.8%, 51.9%] |

MAE on 14,665 player-weeks with every source: blend_new 3.953, blend 3.953, ens 4.088, expected 4.099, ridge_exp 4.107

- Rule 1 (higher win rate, CIs don't overlap): FAIL
- Rule 2 (blend MAE not worse by > 0.02): PASS (+0.000)
- **Verdict: REJECT - boosting alone stays**
