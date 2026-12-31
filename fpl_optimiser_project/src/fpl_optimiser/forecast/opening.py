"""The GW1 forecast: last season's chances and minutes, plus this season's price.

At GW1 nobody has played, and the squad picked then is mostly still there weeks later. So this
forecasts a player's average points per gameweek over GW1-7, not GW1 alone, from what is known
before the first deadline:

- the share of last season's minutes they played;
- their points per gameweek last season;
- their chances: expected goals and assists, in FPL points per gameweek;
- their price, by position, which is all there is to go on for a player new to the league.

The weights are frozen here and come from `opening_backtest.py`, which also measures the method on
seasons it was not fitted to.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fpl_optimiser.backtest.carryover import rekey_players, unique_ids_by_name
from fpl_optimiser.backtest.history import GameweekRecord, load_season
from fpl_optimiser.live import MIN_CARRYOVER_MATCH_RATE, previous_season_label
from fpl_optimiser.players import Player

logger = logging.getLogger(__name__)

OPENING_GAMEWEEKS = 7
"""How many gameweeks the forecast averages over."""

SEASON_GAMEWEEKS = 38
_FULL_SEASON_MINUTES = SEASON_GAMEWEEKS * 90
_GOAL_POINTS = {1: 10, 2: 6, 3: 5, 4: 4}
_ASSIST_POINTS = 3

FEATURE_NAMES = (
    "intercept",
    "has_history",
    "minutes_share",
    "points",
    "chances",
    "is_gkp",
    "is_def",
    "is_mid",
    "price",
    "price_gkp",
    "price_def",
    "price_mid",
)

WEIGHTS: tuple[float, ...] = (
    -1.7708,  # intercept
    -0.4572,  # has_history
    1.6546,  # minutes_share
    0.0451,  # points
    0.2609,  # chances
    -2.0950,  # is_gkp
    -0.3063,  # is_def
    0.3319,  # is_mid
    0.5491,  # price
    0.5469,  # price_gkp
    0.1592,  # price_def
    -0.0555,  # price_mid
)
"""Fitted on the GW1-7 results of 2023-24, 2024-25 and 2025-26. Refit with `opening_backtest.py`."""


@dataclass(frozen=True)
class LastSeason:
    """One player's previous season, per gameweek where that applies."""

    minutes_share: float
    points: float
    chances: float


def summarise_last_season(records: Iterable[GameweekRecord]) -> dict[int, LastSeason]:
    """Total each player's season. Ids must already be this season's."""
    totals: dict[int, list[float]] = {}
    for record in records:
        total = totals.setdefault(record.player_id, [0.0, 0.0, 0.0])
        total[0] += record.minutes
        total[1] += record.total_points
        total[2] += (
            _GOAL_POINTS[record.element_type] * record.expected_goals
            + _ASSIST_POINTS * record.expected_assists
        )
    return {
        player_id: LastSeason(
            minutes_share=minutes / _FULL_SEASON_MINUTES,
            points=points / SEASON_GAMEWEEKS,
            chances=chances / SEASON_GAMEWEEKS,
        )
        for player_id, (minutes, points, chances) in totals.items()
    }


def features(element_type: int, price_tenths: int, last: LastSeason | None) -> tuple[float, ...]:
    """The regression row for one player, in `FEATURE_NAMES` order."""
    price = price_tenths / 10
    gkp, defender, mid = (float(element_type == t) for t in (1, 2, 3))
    history = (0.0, 0.0, 0.0, 0.0)
    if last is not None:
        history = (1.0, last.minutes_share, last.points, last.chances)
    return (1.0, *history, gkp, defender, mid, price, gkp * price, defender * price, mid * price)


@dataclass(frozen=True)
class OpeningProvider:
    """Expected points per gameweek over the opening weeks, discounted by availability."""

    last_season: Mapping[int, LastSeason]
    apply_availability: bool = True
    weights: Sequence[float] = field(default=WEIGHTS)
    name: str = "opening"

    def __call__(self, player: Player) -> float:
        row = features(player.element_type, player.cost_tenths, self.last_season.get(player.id))
        points = sum(w * x for w, x in zip(self.weights, row, strict=True))
        if self.apply_availability:
            points *= player.availability
        return max(0.0, points)


def load_last_season(
    payload: dict[str, Any], *, cache_dir: Path | None = None, refresh: bool = False
) -> dict[int, LastSeason]:
    """Last season's summary for every live player whose name matches the archive.

    FPL reissues player ids every summer, so the join is by name. Only the player ids are
    re-keyed: a player who left a relegated club still has a season worth knowing about.

    Raises:
        ValueError: if too few live players match, which means the names have changed shape.
    """
    label = previous_season_label(payload)
    live_ids = unique_ids_by_name(
        (f"{element['first_name']} {element['second_name']}", int(element["id"]))
        for element in payload["elements"]
    )
    records, matched = rekey_players(
        load_season(label, cache_dir=cache_dir, refresh=refresh), live_ids
    )
    rate = matched / len(payload["elements"])
    logger.info("Matched %.0f%% of live players to the %s archive", rate * 100, label)
    if rate < MIN_CARRYOVER_MATCH_RATE:
        raise ValueError(
            f"Only {rate:.1%} of live players matched the {label} archive, below the "
            f"{MIN_CARRYOVER_MATCH_RATE:.0%} floor. Use --forecast ep_next to pick without it."
        )
    return summarise_last_season(records)
