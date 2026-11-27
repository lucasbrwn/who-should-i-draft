"""What the web app's draft room needs, on top of the engine (SCRUM-62/63/65).

    board_for(config)        the league's draft board (VOR + tiers) and recommender pool. Cached per league
                             rules, since building it takes a second or two.
    auto_pick / advance      mock mode: the other teams pick like real drafters do, the same way the
                             recommender's simulations assume (first eligible player in noisy ADP order,
                             position caps, K/DST only when they must). Seeded by draft + pick number, so
                             undo and redo give the same picks.
    undo_my_last             undo back to before the user's last pick (in mock mode, the auto picks after
                             it go too).
    explain                  plain-English reasons for each recommendation.
    my_lineup                the user's roster laid out by starting slot, then bench.

Recommender = the simulation recommender (src/draft/recommender.py), Lucas 2026-11-27: "works as long
as the stats defend it". Final exam 2025: sim minus ADP drafter +60 [+17, +103] (dev +58 [+35, +82]).
No strategy presets in v1: always the best team possible.
"""

import json
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from src.draft.engine import KDST, Draft, Pick
from src.draft.recommender import ADP_NOISE, Pool, _eligible, position_caps
from src.draft.vor import vor_board
from src.scoring.config import LeagueConfig
from src.scoring.config import SLOT_ELIGIBILITY
from src.scoring.lineup import FILL_ORDER

BOARD_SEASON = 2026
BOARD_DIR = Path("data/processed/season_projections")


@lru_cache(maxsize=16)
def _board(config_json: str, season: int) -> tuple[pl.DataFrame, Pool]:
    config = LeagueConfig.from_dict(json.loads(config_json))
    raw = pl.read_parquet(BOARD_DIR / f"board_{season}.parquet")
    vb, _ = vor_board(raw, config)
    # ADP: the board already carries it (same FantasyPros file as src.ingest.consensus.load_adp, checked
    # identical 2026-11-27), so a fresh clone needs only the board file, not the raw roster data.
    return vb, Pool.build(vb.drop("adp"), vb.select("player_id", "adp"))


def board_for(config: LeagueConfig, season: int = BOARD_SEASON) -> tuple[pl.DataFrame, Pool]:
    return _board(json.dumps(config.to_dict(), sort_keys=True), season)


def _rng(draft: Draft, overall: int) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{draft.draft_id}-{overall}".encode()))


def auto_pick(draft: Draft, pool: Pool, config: LeagueConfig) -> Pick:
    """The team on the clock picks like a typical drafter."""
    team, overall = draft.on_clock, draft.next_overall
    name = draft.team_names[team]
    need = draft.must_fill_kdst(team, config)
    if need:
        return draft.make_pick(f"{need[0]}-{name}-{overall}", f"{name} {need[0]}", need[0])
    positions = [p.position for p in draft.roster(team)]
    counts = {p: positions.count(p) for p in set(positions)}
    caps = position_caps(config)
    noisy = pool.adp + _rng(draft, overall).normal(0, 1, len(pool.adp)) * ADP_NOISE(pool.adp)
    taken = draft.taken()
    for j in np.argsort(noisy):
        if pool.ids[j] not in taken and _eligible(pool.pos[j], counts, caps, []):
            return draft.make_pick(pool.ids[j], pool.names[j], pool.pos[j])
    # nothing eligible left (tiny pool): take a K/DST placeholder so the draft can finish
    pos = next((k for k in KDST if counts.get(k, 0) < getattr(config.roster, k)), "DST")
    return draft.make_pick(f"{pos}-{name}-{overall}", f"{name} {pos}", pos)


def user_team(draft: Draft) -> int:
    return draft.user_slot - 1


def advance(draft: Draft, pool: Pool, config: LeagueConfig) -> list[Pick]:
    """Mock mode: auto-pick for every other team until the user is on the clock (or the draft ends)."""
    made = []
    while draft.mock and not draft.is_complete and draft.on_clock != user_team(draft):
        made.append(auto_pick(draft, pool, config))
    return made


def undo_my_last(draft: Draft) -> list[Pick]:
    """Mock: remove picks back through the user's last pick. Manual: remove just the last pick."""
    if not draft.mock:
        last = draft.undo()
        return [last] if last else []
    me = user_team(draft)
    if not any(p.team == me for p in draft.picks):
        return []
    removed = []
    while draft.picks:
        p = draft.undo()
        removed.append(p)
        if p.team == me:
            break
    return removed


def explain(recs: list[dict], draft: Draft, board: pl.DataFrame) -> list[dict]:
    """Add 'reasons' (short plain-English lines) to the top recommendations."""
    if not recs or recs[0].get("player_id") is None:
        return [{**r, "reasons": [r.get("reason", "")]} for r in recs]
    me, now = user_team(draft), draft.next_overall
    nxt = draft.next_pick_for(me, after=now)
    taken = draft.taken()
    avail = board.filter(~pl.col("player_id").is_in(list(taken)))
    info = {r["player_id"]: r for r in board.select("player_id", "tier", "pos_rank", "team").to_dicts()}
    best = recs[0]
    out = []
    for k, r in enumerate(recs):
        i = info.get(r["player_id"], {})
        reasons = [f"Projected {r['points']:.0f} season pts in your scoring ({r['position']}{i.get('pos_rank', '')})"]
        if r["marginal"] >= 1:
            reasons.append(f"Adds {r['marginal']:.0f} pts to your best lineup right now")
        else:
            reasons.append("Mostly bench depth for your roster right now")
        tier = i.get("tier")
        if tier is not None:
            same = avail.filter((pl.col("position") == r["position"]) & (pl.col("tier") == tier)
                                & (pl.col("player_id") != r["player_id"])).height
            if same == 0:
                reasons.append(f"Last {r['position']} left in his tier: the next one is a step down")
            elif same <= 2:
                reasons.append(f"Only {same} other {r['position']}{'s' if same > 1 else ''} left in his tier")
        if nxt is not None:
            if r["adp"] < nxt:
                reasons.append(f"Usually drafted by pick {r['adp']:.0f}: unlikely to last to your next pick (#{nxt})")
            else:
                reasons.append(f"Often still there at your next pick (#{nxt}, his ADP {r['adp']:.0f})")
        if k == 0:
            reasons.append(f"Best final roster in {r['sims']} simulated drafts (avg {r['expected']:.0f} pts)")
        else:
            gap = best["expected"] - r["expected"]
            close = gap <= 2 * max(best["se"], r["se"])
            reasons.append(f"{gap:.0f} pts behind the top pick in simulations" + (" (practically a tie)" if close else ""))
        out.append({**r, "reasons": reasons})
    return out


def my_lineup(draft: Draft, config: LeagueConfig, points: dict[str, float]) -> list[dict]:
    """[{slot, pick or None, points}] for every starting slot, then bench, best players starting."""
    mine = sorted(draft.roster(user_team(draft)), key=lambda p: -points.get(p.player_id, 0.0))
    used, rows = set(), []
    for slot in FILL_ORDER:
        for _ in range(getattr(config.roster, slot, 0)):
            pick = next((p for p in mine if p.player_id not in used and p.position in SLOT_ELIGIBILITY[slot]), None)
            if pick:
                used.add(pick.player_id)
            rows.append({"slot": slot, "pick": pick, "points": points.get(pick.player_id) if pick else None})
    bench = [p for p in mine if p.player_id not in used]
    for p in bench:
        rows.append({"slot": "BN", "pick": p, "points": points.get(p.player_id)})
    for _ in range(max(0, config.roster.BENCH - len(bench))):  # open bench spots, so the user sees what's left
        rows.append({"slot": "BN", "pick": None, "points": None})
    return rows
