"""Fit the GW1 forecast and measure it on seasons it was not fitted to.

    PYTHONPATH=src python -m fpl_optimiser.forecast.opening_backtest

Each season's squad is picked before GW1 with weights fitted on the *other* seasons, then held for
GW1-7 with no transfers, with auto-subs and the captaincy fixed at GW1. Each forecast is jittered
by 2% and re-solved, because many squads are near-ties. The last line refits on every season: those
are the weights in `opening.py`.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from fpl_optimiser.api import fetch_bootstrap
from fpl_optimiser.backtest.carryover import rekey_players, unique_ids_by_name
from fpl_optimiser.backtest.history import GameweekRecord, load_season
from fpl_optimiser.backtest.scoring import score_gameweek
from fpl_optimiser.expected_points import StaticProvider
from fpl_optimiser.forecast.opening import (
    FEATURE_NAMES,
    OPENING_GAMEWEEKS,
    LastSeason,
    OpeningProvider,
    features,
    summarise_last_season,
)
from fpl_optimiser.optimise import optimise_squad
from fpl_optimiser.players import Player
from fpl_optimiser.rules import GameRules

SEASON_PAIRS = (("2022-23", "2023-24"), ("2023-24", "2024-25"), ("2024-25", "2025-26"))
RIDGE = 1.0
JITTER = 0.02


@dataclass(frozen=True)
class Opening:
    """One season as it stood before GW1, and what happened next."""

    season: str
    players: list[Player]
    last_season: dict[int, LastSeason]
    actuals: dict[int, dict[int, GameweekRecord]]

    def average_points(self, player_id: int) -> float:
        points = sum(week[player_id].total_points for week in self.actuals.values())
        return points / OPENING_GAMEWEEKS


def load_opening(previous: str, season: str, rules: GameRules) -> Opening:
    records = load_season(season)
    ids = unique_ids_by_name((r.name, r.player_id) for r in records)
    carried, _ = rekey_players(load_season(previous), ids)
    actuals: dict[int, dict[int, GameweekRecord]] = {}
    for record in records:
        if record.gameweek <= OPENING_GAMEWEEKS:
            actuals.setdefault(record.gameweek, {})[record.player_id] = record
    players = [
        Player(
            id=r.player_id,
            name=r.name,
            element_type=r.element_type,
            position=rules.position(r.element_type).short_name,
            team_id=r.team_id,
            team_name=r.team_name,
            cost_tenths=r.price_tenths,
            status="a",
            # The archive keeps no injury flags. FPL forecasting zero is the nearest thing.
            availability=float((r.fpl_expected_points or 0.0) > 0),
            ep_next=r.fpl_expected_points or 0.0,
            minutes=0,
            total_points=0,
        )
        for r in actuals[1].values()
        if r.opponents  # no fixture means a later signing, not in the game at GW1
    ]
    return Opening(season, players, summarise_last_season(carried), actuals)


def fit(openings: Sequence[Opening]) -> tuple[float, ...]:
    """Ridge regression of average GW1-7 points on the pre-season features."""
    rows = [
        (features(p.element_type, p.cost_tenths, o.last_season.get(p.id)), o.average_points(p.id))
        for o in openings
        for p in o.players
        if p.availability > 0
    ]
    x = np.array([row for row, _ in rows])
    y = np.array([target for _, target in rows])
    penalty = RIDGE * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    return tuple(float(w) for w in np.linalg.solve(x.T @ x + penalty, x.T @ y))


def held_squad_points(
    opening: Opening,
    forecast: Callable[[Player], float],
    rules: GameRules,
    *,
    draws: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Mean (GW1, GW1-7) points of the squad this forecast picks, over jittered re-solves."""
    base = {p.id: forecast(p) for p in opening.players}
    totals = []
    for _ in range(draws):
        points = {i: v * (1 + rng.normal(0, JITTER)) for i, v in base.items()}
        squad = optimise_squad(opening.players, rules, StaticProvider(points))
        totals.append(
            [score_gameweek(squad, week, rules, gw).points for gw, week in opening.actuals.items()]
        )
    scores = np.array(totals)
    return float(scores[:, 0].mean()), float(scores.sum(axis=1).mean())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and backtest the GW1 forecast.")
    parser.add_argument("--draws", type=int, default=20, help="Jittered re-solves per squad.")
    args = parser.parse_args(argv)

    rules = GameRules.from_bootstrap(fetch_bootstrap())
    openings = [load_opening(previous, season, rules) for previous, season in SEASON_PAIRS]
    rng = np.random.default_rng(42)
    out = sys.stdout
    out.write(f"{'season':<9}{'forecast':<10}{'rank GW1':>9}{'GW1 pts':>9}{'GW1-7 pts':>11}\n")
    for held_out in openings:
        weights = fit([o for o in openings if o is not held_out])
        forecasts: dict[str, Callable[[Player], float]] = {
            "ep_next": lambda p: max(0.0, p.ep_next),
            "opening": OpeningProvider(held_out.last_season, weights=weights),
        }
        first = [held_out.actuals[1][p.id].total_points for p in held_out.players]
        for name, forecast in forecasts.items():
            rank = spearmanr([forecast(p) for p in held_out.players], first)[0]
            gw1, total = held_squad_points(held_out, forecast, rules, draws=args.draws, rng=rng)
            out.write(f"{held_out.season:<9}{name:<10}{rank:>9.2f}{gw1:>9.0f}{total:>11.0f}\n")

    out.write("\nWeights fitted on every season:\n")
    for name, weight in zip(FEATURE_NAMES, fit(openings), strict=True):
        out.write(f"    {weight:.4f},  # {name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
