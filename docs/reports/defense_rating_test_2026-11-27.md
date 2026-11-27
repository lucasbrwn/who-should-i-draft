# Defense rating A/B (2026-11-27)

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Sounds good"):
    base        the weekly model as decided by the weather A/B the same day (docs/reports/weather_test_*.md):
                Open-Meteo weather if that verdict is KEEP, nflverse weather otherwise. Both versions below
                use the same base, so this test measures the defense rating alone.
    champion    base without opp_def_rating
    challenger  base with opp_def_rating
    data        walk-forward harness, 2021-2024, standard PPR (2025 is "seen")
    KEEP the defense rating only if BOTH:
      1. at least one position's paired MAE difference (challenger - champion) has a 95% CI entirely below 0
      2. no position's CI is entirely above 0
    Otherwise (including any tie) it is not used.
    Reported, no pass line: MAE against the most extreme defenses (opponent rating in the top / bottom 20%
    for that position), where a defense effect should show most.

Base used: **Open-Meteo weather**.

| model | position | weeks | mae | spearman | top_n_hit |
| --- | --- | --- | --- | --- | --- |
| no_def_rating | QB | 72 | 5.817 [5.615, 6.043] | 0.572 [0.538, 0.603] | 0.541 [0.507, 0.573] |
| with_def_rating | QB | 72 | 5.825 [5.609, 6.046] | 0.571 [0.538, 0.605] | 0.539 [0.509, 0.572] |
| no_def_rating | RB | 72 | 4.335 [4.221, 4.447] | 0.715 [0.702, 0.729] | 0.617 [0.600, 0.635] |
| with_def_rating | RB | 72 | 4.337 [4.224, 4.445] | 0.716 [0.702, 0.729] | 0.616 [0.599, 0.633] |
| no_def_rating | TE | 72 | 2.888 [2.815, 2.967] | 0.668 [0.652, 0.683] | 0.499 [0.471, 0.527] |
| with_def_rating | TE | 72 | 2.888 [2.819, 2.963] | 0.668 [0.654, 0.684] | 0.495 [0.470, 0.520] |
| no_def_rating | WR | 72 | 4.233 [4.147, 4.318] | 0.689 [0.676, 0.702] | 0.477 [0.458, 0.496] |
| with_def_rating | WR | 72 | 4.234 [4.150, 4.323] | 0.689 [0.675, 0.702] | 0.478 [0.461, 0.496] |

## with_def_rating minus no_def_rating (paired over weeks; MAE: negative = better)

| position | mae_diff | spearman_diff |
| --- | --- | --- |
| QB | 0.008 [-0.001, 0.018] | -0.001 [-0.004, 0.002] |
| RB | 0.003 [-0.005, 0.010] | 0.000 [-0.001, 0.002] |
| WR | 0.000 [-0.003, 0.004] | 0.000 [-0.000, 0.001] |
| TE | 0.000 [-0.006, 0.006] | 0.000 [-0.001, 0.002] |

## Games against the most extreme defenses (top / bottom 20% rating; reported, no pass line)

| model | position | n | mae |
| --- | --- | --- | --- |
| no_def_rating | QB | 1031 | 5.853 |
| with_def_rating | QB | 1031 | 5.87 |
| no_def_rating | RB | 2441 | 4.376 |
| with_def_rating | RB | 2441 | 4.379 |
| no_def_rating | TE | 2586 | 2.872 |
| with_def_rating | TE | 2586 | 2.872 |
| no_def_rating | WR | 4355 | 4.146 |
| with_def_rating | WR | 4355 | 4.144 |

- Rule 1 (a position significantly better): FAIL (0 position(s))
- Rule 2 (no position significantly worse): PASS (0 position(s))
- **Verdict: REJECT - not used**
