"""W2: per-position blend weights vs the equal 1/3 blend (2026-11-29).

Why: the weekly number is a plain average of our model, ESPN and FantasyPros at every position. Sources
differ by position (Week 11 live: ESPN best at QB/WR, our model close at RB), so weights fitted per
position might lower the error. Lucas: "I want some time to be able to improve the model."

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

    python -m src.backtest.blend_weights_test
"""

import itertools
import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from src.backtest.expert_blend import SEASONS, build, head_to_head, paired_mae_diff
from src.backtest.weekly_vs_consensus import POOL

SRC = ["expected", "espn_proj", "fp_pts"]
STEP = 0.05
REPORT = Path(f"docs/reports/blend_weights_test_{date.today()}.md")
WEIGHTS_PATH = Path("models/blend_weights.json")


def grid(cap_espn: float | None) -> list[tuple[float, float, float]]:
    n = round(1 / STEP)
    out = []
    for a, b in itertools.product(range(1, n), repeat=2):
        c = n - a - b
        if c >= 1 and (cap_espn is None or b * STEP <= cap_espn + 1e-9):
            out.append((a * STEP, b * STEP, c * STEP))
    return out


def weighted(frame: pl.DataFrame, weights: dict[str, tuple[float, float, float]], name: str) -> pl.DataFrame:
    """Weighted average over the sources present, per position."""
    w = pl.DataFrame([{"position": p, "w0": ws[0], "w1": ws[1], "w2": ws[2]} for p, ws in weights.items()])
    f = frame.join(w, on="position", how="left")
    num = sum(pl.col(s).fill_null(0) * pl.col(f"w{i}") * pl.col(s).is_not_null() for i, s in enumerate(SRC))
    den = sum(pl.col(f"w{i}") * pl.col(s).is_not_null() for i, s in enumerate(SRC))
    return f.with_columns(pl.when(den > 0).then(num / den).alias(name)).drop("w0", "w1", "w2")


def fit(train: pl.DataFrame, cap_espn: float | None) -> dict[str, tuple[float, float, float]]:
    full = train.drop_nulls([*SRC, "actual"])
    out = {}
    for pos in POOL:
        p = full.filter(pl.col("position") == pos)
        X, y = p.select(SRC).to_numpy(), p["actual"].to_numpy()
        best = min(grid(cap_espn), key=lambda ws: np.abs(X @ np.array(ws) - y).mean())
        out[pos] = best
    return out


def loso(frame: pl.DataFrame, cap_espn: float | None, name: str) -> tuple[pl.DataFrame, dict]:
    parts, used = [], {}
    for s in SEASONS:
        ws = fit(frame.filter(pl.col("season") != s), cap_espn)
        used[s] = ws
        parts.append(weighted(frame.filter(pl.col("season") == s), ws, name))
    return pl.concat(parts), used


def main() -> None:
    frame = build(SEASONS)  # has "blend" = equal weights
    lines = [f"# Per-position blend weights vs the equal blend ({date.today()})", "", __doc__.split("\n\n")[2], ""]
    results = {}
    for name, cap in [("capped", 1 / 3), ("uncapped", None)]:
        f, used = loso(frame, cap, name)
        full = f.drop_nulls([*SRC, "actual"])
        d, lo, hi = paired_mae_diff(full, name, "blend")
        fp, es = head_to_head(f, "fp_rank", name), head_to_head(f, "espn_rank", name)
        guard = fp[3] > 0.5 and es[3] > 0.5
        espn_max = max(w[1] for ws in used.values() for w in ws.values())
        results[name] = dict(d=d, lo=lo, hi=hi, guard=guard, espn_max=espn_max)
        lines += [f"## {name}", "", "Weights used (ours, ESPN, FP), fit on the other two seasons:", "",
                  "| held-out season | " + " | ".join(POOL) + " |", "| --- |" + " --- |" * len(POOL)]
        lines += [f"| {s} | " + " | ".join(f"{ws[p][0]:.2f} / {ws[p][1]:.2f} / {ws[p][2]:.2f}" for p in POOL) + " |"
                  for s, ws in used.items()]
        by_pos = [f"{p} {paired_mae_diff(full.filter(pl.col('position') == p), name, 'blend')[0]:+.3f}" for p in POOL]
        lines += ["", f"- MAE {name} minus equal: **{d:+.4f} [{lo:+.4f}, {hi:+.4f}]** on {full.height:,} player-weeks "
                      f"(by position: {', '.join(by_pos)})",
                  f"- start/sit vs FantasyPros {fp[1]:.1%} [{fp[2]:.1%}, {fp[3]:.1%}]; vs ESPN {es[1]:.1%} "
                  f"[{es[2]:.1%}, {es[3]:.1%}] -> guard {'passed' if guard else 'FAILED'}",
                  f"- equal blend for reference: vs FP {head_to_head(frame, 'fp_rank', 'blend')[1]:.1%}, "
                  f"vs ESPN {head_to_head(frame, 'espn_rank', 'blend')[1]:.1%}", ""]
    c, u = results["capped"], results["uncapped"]
    if c["hi"] < 0 and c["guard"]:
        verdict, adopt = "ADOPT capped per-position weights", 1 / 3
    elif u["hi"] < 0 and u["guard"] and u["espn_max"] <= 1 / 3 + 1e-9:
        verdict, adopt = "ADOPT uncapped per-position weights (ESPN never above 1/3)", None
    else:
        verdict, adopt = "KEEP the equal blend", "keep"
    lines += ["## Verdict (rules locked before the run)", "", f"**{verdict}**"]
    if adopt != "keep":
        final = fit(frame, adopt)
        WEIGHTS_PATH.write_text(json.dumps({"fit_seasons": SEASONS, "order": ["ours", "espn", "fp"],
                                            "weights": {p: list(w) for p, w in final.items()}}, indent=1))
        lines += ["", "Final weights (fit on 2022-24): " + ", ".join(f"{p} {w}" for p, w in final.items()),
                  f"saved to {WEIGHTS_PATH}"]
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
