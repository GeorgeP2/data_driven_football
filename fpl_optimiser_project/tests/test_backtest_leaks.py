"""Planning ahead and the FPL benchmark must both stop at the deadline."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from fpl_helpers import record
from fpl_optimiser.backtest.engine import run_season
from fpl_optimiser.backtest.evaluate import rebuilt_ep_next
from fpl_optimiser.backtest.history import Fixture
from fpl_optimiser.backtest.season import SeasonHistory
from fpl_optimiser.backtest.suspension import suspension_at
from fpl_optimiser.expected_points import StaticProvider
from fpl_optimiser.rules import TransferRules

SHAPE = [1] * 4 + [2] * 8 + [3] * 8 + [4] * 5
START = datetime(2025, 8, 16, 14, tzinfo=UTC)


def _match(days: int) -> Fixture:
    return Fixture(
        opponent_team_id=20,
        was_home=True,
        goals_for=1,
        goals_against=1,
        kickoff=START + timedelta(days=days),
    )


def _season(points: dict[int, int], *, every: int = 7) -> list:
    return [
        record(1, gw, points=scored, opponents=(_match(every * (gw - 1)),))
        for gw, scored in points.items()
    ]


def test_the_plan_never_sees_the_weeks_in_between(rules):
    records = [
        record(i + 1, gw, element_type=element_type, points=gw, team_id=i % 10 + 1)
        for gw in range(1, 6)
        for i, element_type in enumerate(SHAPE)
    ]
    seen = []

    class Watching:
        name = "watching"

        def build(self, view, history):
            seen.append((view.gameweek, len(view.stats(1).points)))
            return StaticProvider({p.id: 1.0 for p in view.pool})

    run_season(
        SeasonHistory(records, rules),
        rules,
        TransferRules(sell_on_fee=0.5, max_free_transfers=5),
        Watching(),
        horizon=3,
        timeout_seconds=5,
    )

    # Each deadline builds its own week first, then the weeks it plans over.
    deadline = 0
    for gameweek, weeks_known in seen:
        if weeks_known == gameweek - 1:
            deadline = gameweek
        assert weeks_known == deadline - 1
    assert max(gameweek - known for gameweek, known in seen) == 3


def test_a_later_price_is_not_known(rules):
    records = [record(1, gw, price=50 + gw) for gw in range(1, 6)]
    history = SeasonHistory(records, rules)
    assert history.view_at(5, known_through=1).pool[0].cost_tenths == 52
    assert history.view_at(5).pool[0].cost_tenths == 55


def test_a_later_move_of_club_is_not_known(rules):
    old_club, new_club = (_match(28), _match(31)), (_match(30),)
    records = [record(1, gw, team_id=1 if gw < 4 else 2, team="ARS") for gw in range(1, 6)]
    records[4] = replace(records[4], opponents=new_club)
    records += [record(2, gw, team_id=1) for gw in range(1, 5)]
    records.append(record(2, 5, team_id=1, opponents=old_club))
    history = SeasonHistory(records, rules)

    ahead = history.view_at(5, known_through=1)
    assert ahead.teams[1] == ahead.pool[0].team_id == 1
    assert ahead.fixtures[1] == old_club
    assert history.view_at(5).fixtures[1] == new_club


def test_cards_in_the_weeks_between_are_not_known():
    records = [record(1, gw) for gw in range(1, 6)]
    records[2] = replace(records[2], red_cards=1)
    assert suspension_at(records, 4).total_matches > 0
    assert suspension_at(records, 4, known_through=2).total_matches == 0


def test_a_known_ban_is_still_served_in_the_weeks_between():
    records = [record(1, gw) for gw in range(1, 12)]
    records[1] = replace(records[1], red_cards=1)
    assert suspension_at(records, 3, known_through=2).total_matches > 0
    assert suspension_at(records, 11, known_through=2).total_matches == 0


def test_rebuilt_forecast_is_the_mean_of_the_last_thirty_days(rules):
    history = SeasonHistory(_season({1: 20, 2: 2, 3: 4, 4: 6, 5: 8, 6: 99}), rules)
    # GW1 was 35 days before GW6, so it has dropped out; GW6's own 99 must not appear.
    assert rebuilt_ep_next(history, 6)[1] == pytest.approx((2 + 4 + 6 + 8) / 4)


def test_rebuilt_forecast_ignores_its_own_result(rules):
    quiet, haul = (
        rebuilt_ep_next(SeasonHistory(_season({1: 3, 2: result}), rules), 2) for result in (0, 20)
    )
    assert quiet == haul == {1: 3.0}


def test_rebuilt_forecast_counts_both_matches_of_a_double(rules):
    records = _season({1: 3, 2: 5})
    records[1] = replace(records[1], opponents=(_match(7), _match(10)))
    assert rebuilt_ep_next(SeasonHistory(records, rules), 2)[1] == pytest.approx(6.0)


def test_no_rebuilt_forecast_without_earlier_matches_or_kickoffs(rules):
    assert rebuilt_ep_next(SeasonHistory(_season({1: 3}), rules), 1) == {}
    assert rebuilt_ep_next(SeasonHistory([record(1, 1), record(1, 2)], rules), 2) == {}
