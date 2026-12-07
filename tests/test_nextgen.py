"""Next Gen Stats ingest + draft-board inputs (2026-11-29)."""

import polars as pl
import pytest

from src.ingest import nextgen


def rushing_raw(rows):
    base = {"season_type": "REG", "player_display_name": "X", "rush_yards_over_expected": 10.0,
            "rush_pct_over_expected": 0.4, "percent_attempts_gte_eight_defenders": 20.0, "avg_time_to_los": 2.8,
            "efficiency": 3.5}
    return pl.DataFrame([{**base, **r} for r in rows])


def test_season_totals_keep_only_regular_season_week0_rows():
    raw = rushing_raw([
        {"player_gsis_id": "a", "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 0.9},
        {"player_gsis_id": "a", "season": 2024, "week": 5, "rush_yards_over_expected_per_att": 3.0},  # one game
        {"player_gsis_id": "a", "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 9.0,
         "season_type": "POST"},                                                                       # playoffs
        {"player_gsis_id": None, "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 1.0},  # no ID
    ])
    out = nextgen.season_totals(raw, "rushing")
    assert out["player_id"].to_list() == ["a"]
    assert out["ngs_ryoe_per_att"].item() == pytest.approx(0.9)
    assert set(nextgen.COLUMNS["rushing"].values()) <= set(out.columns)


def test_check_flags_missing_ids_and_duplicates():
    raw = rushing_raw([
        {"player_gsis_id": "a", "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 0.9},
        {"player_gsis_id": "a", "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 0.8},
        {"player_gsis_id": None, "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 0.1},
    ])
    issues = nextgen.check_nextgen(raw, "rushing")
    assert any("without a player ID" in i for i in issues) and any("more than one" in i for i in issues)


def test_prev_season_inputs_use_only_the_season_before(tmp_path, monkeypatch):
    # what a draft board knows on draft day: the 2025 board gets 2024 stats, never 2025's own
    monkeypatch.setattr(nextgen, "RAW_DIR", tmp_path)
    rushing_raw([{"player_gsis_id": "a", "season": 2024, "week": 0, "rush_yards_over_expected_per_att": 0.9}]
                ).write_parquet(nextgen.season_path("rushing", 2024))
    rushing_raw([{"player_gsis_id": "a", "season": 2025, "week": 0, "rush_yards_over_expected_per_att": -2.0}]
                ).write_parquet(nextgen.season_path("rushing", 2025))
    out = nextgen.prev_season_inputs([2025])
    assert out["season"].to_list() == [2025]
    assert out["ngs_ryoe_per_att_prev"].item() == pytest.approx(0.9)
    assert set(nextgen.INPUTS) <= set(out.columns)       # receiving/passing files absent -> blank columns
    assert out["ngs_separation_prev"].item() is None


def test_season_model_ignores_next_gen_stats_unless_asked():
    from src.models.season import SeasonModel
    df = pl.DataFrame({"position": ["RB"] * 60, "games_last": [16.0] * 60, "actual": [float(i) for i in range(60)],
                       "ngs_ryoe_per_att_prev": [i / 60 for i in range(60)], "player_id": ["p"] * 60,
                       "season": [2023] * 60})
    assert "ngs_ryoe_per_att_prev" not in SeasonModel().fit(df).cols
    assert "ngs_ryoe_per_att_prev" in SeasonModel(ngs=True).fit(df).cols
