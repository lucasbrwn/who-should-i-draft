# Weather A/B: Open-Meteo vs nflverse weather (2026-11-27)

Rules (LOCKED 2026-11-27 before any result was computed; Lucas: "Sounds good"):
    champion    boosting with nflverse temp / wind (gaps stay missing), no precipitation  (drops wx_*)
    challenger  boosting with Open-Meteo wx_temp / wx_wind / wx_precip  (drops nflverse temp / wind)
    data        same walk-forward harness as every feature test (src/backtest/harness.py, 2021-2024,
                standard PPR; 2025 is "seen"), same tuned settings, same everything else.
    KEEP the challenger only if BOTH:
      1. at least one position's paired MAE difference (challenger - champion) has a 95% CI entirely
         below 0, and
      2. no position's CI is entirely above 0.
    Otherwise (including any tie) the model keeps nflverse weather.
    Reported, no pass line: the same comparison on bad-weather games only (outdoors with Open-Meteo wind
    >= 15 mph, or precipitation >= 0.1 in, or temperature <= 32 F), since that's where weather should show.

| model | position | weeks | mae | spearman | top_n_hit |
| --- | --- | --- | --- | --- | --- |
| nflverse_weather | QB | 72 | 5.834 [5.615, 6.056] | 0.569 [0.535, 0.600] | 0.539 [0.508, 0.571] |
| open_meteo_weather | QB | 72 | 5.817 [5.606, 6.038] | 0.572 [0.538, 0.603] | 0.541 [0.509, 0.572] |
| nflverse_weather | RB | 72 | 4.338 [4.226, 4.448] | 0.715 [0.701, 0.728] | 0.616 [0.597, 0.634] |
| open_meteo_weather | RB | 72 | 4.335 [4.214, 4.445] | 0.715 [0.702, 0.729] | 0.617 [0.599, 0.635] |
| nflverse_weather | TE | 72 | 2.888 [2.820, 2.966] | 0.668 [0.652, 0.683] | 0.491 [0.463, 0.519] |
| open_meteo_weather | TE | 72 | 2.888 [2.818, 2.964] | 0.668 [0.652, 0.683] | 0.499 [0.471, 0.527] |
| nflverse_weather | WR | 72 | 4.242 [4.149, 4.331] | 0.688 [0.675, 0.702] | 0.478 [0.461, 0.495] |
| open_meteo_weather | WR | 72 | 4.233 [4.151, 4.319] | 0.689 [0.675, 0.702] | 0.477 [0.459, 0.496] |

## open_meteo_weather minus nflverse_weather (paired over weeks; MAE: negative = better)

| position | mae_diff | spearman_diff |
| --- | --- | --- |
| QB | -0.017 [-0.034, 0.000] | 0.003 [-0.001, 0.007] |
| RB | -0.004 [-0.012, 0.005] | 0.000 [-0.001, 0.002] |
| WR | -0.008 [-0.016, -0.001] | 0.001 [-0.000, 0.002] |
| TE | 0.000 [-0.007, 0.007] | -0.000 [-0.002, 0.001] |

## Bad-weather games only (reported, no pass line)

| model | position | n | mae |
| --- | --- | --- | --- |
| nflverse_weather | QB | 332 | 6.273 |
| open_meteo_weather | QB | 332 | 6.242 |
| nflverse_weather | RB | 815 | 4.308 |
| open_meteo_weather | RB | 815 | 4.295 |
| nflverse_weather | TE | 788 | 2.73 |
| open_meteo_weather | TE | 788 | 2.716 |
| nflverse_weather | WR | 1343 | 4.126 |
| open_meteo_weather | WR | 1343 | 4.108 |

- Rule 1 (a position significantly better): PASS (1 position(s))
- Rule 2 (no position significantly worse): PASS (0 position(s))
- **Verdict: KEEP Open-Meteo weather**
