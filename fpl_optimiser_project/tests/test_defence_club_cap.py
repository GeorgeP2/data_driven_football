"""The optional cap on goalkeepers and defenders held from one club.

Three defenders from one club share a clean sheet, so they score or blank together. The cap is
off by default; switched on, it must stop a stack being built without forcing the sale of one
the manager already holds.
"""

from __future__ import annotations

from collections import Counter

import pytest
from fpl_helpers import make_player
from fpl_optimiser.backtest.history import Fixture
from fpl_optimiser.backtest.planner import DEFENSIVE_POSITIONS, plan_transfers
from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.backtest.strength import TeamRatings
from fpl_optimiser.model import Squad
from fpl_optimiser.rules import GameRules, TransferRules

TRANSFER_RULES = TransferRules(sell_on_fee=0.5, max_free_transfers=5)
STAR_CLUB = 99
SHAPE = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]


def _pool():
    """A spread squad of fifteen, three star defenders at one club, and a decent spare."""
    held = [make_player(i + 1, et, cost_tenths=45, team_id=i + 1) for i, et in enumerate(SHAPE)]
    stars = [make_player(101 + i, 2, cost_tenths=45, team_id=STAR_CLUB) for i in range(3)]
    spare = make_player(200, 2, cost_tenths=45, team_id=50)
    return (*held, *stars, spare)


def _plan(rules: GameRules, *, owned: set[int], cap: int | None, free_transfers: int = 5):
    pool = _pool()
    fixtures: dict[int, tuple[Fixture, ...]] = {p.id: () for p in pool}
    view = GameweekView(
        gameweek=1,
        pool=pool,
        lagged={},
        fixtures=fixtures,
        team_ratings=TeamRatings({}, {}, 1.4),
        teams={p.id: p.team_id for p in pool},
    )
    points = {1: {p.id: {STAR_CLUB: 9.0, 50: 6.0}.get(p.team_id, 2.0) for p in pool}}
    return plan_transfers(
        [view],
        points,
        rules,
        TRANSFER_RULES,
        current_squad_ids=owned,
        purchase_prices={i: 45 for i in owned},
        bank_tenths=0,
        free_transfers=free_transfers,
        defence_club_cap=cap,
    )


def _star_defence(squad: Squad) -> int:
    counts = Counter(p.team_id for p in squad.players if p.position in DEFENSIVE_POSITIONS)
    return counts[STAR_CLUB]


SPREAD = set(range(1, 16))


def test_off_by_default_the_planner_builds_the_stack(rules: GameRules) -> None:
    assert _star_defence(_plan(rules, owned=SPREAD, cap=None).squad) == 3


def test_the_cap_stops_a_stack_being_built(rules: GameRules) -> None:
    decision = _plan(rules, owned=SPREAD, cap=2)
    assert _star_defence(decision.squad) == 2
    assert 200 in decision.squad.player_ids  # the third slot goes to the next-best defender


def test_a_stack_already_held_is_not_forced_out(rules: GameRules) -> None:
    stacked = (SPREAD - {3, 4, 5}) | {101, 102, 103}
    decision = _plan(rules, owned=stacked, cap=2)
    assert _star_defence(decision.squad) == 3
    assert not decision.hits


def test_at_the_cap_a_third_cannot_be_bought(rules: GameRules) -> None:
    # Holding two stars already at the cap, the third may not be bought.
    two_held = (SPREAD - {3, 4}) | {101, 102}
    assert _star_defence(_plan(rules, owned=two_held, cap=2).squad) == 2


def test_a_cap_below_one_is_rejected(rules: GameRules) -> None:
    with pytest.raises(ValueError, match="defence_club_cap"):
        _plan(rules, owned=SPREAD, cap=0)
