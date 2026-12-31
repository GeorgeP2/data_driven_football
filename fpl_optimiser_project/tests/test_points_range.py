"""The full range of scores must be a real distribution and follow FPL's scoring rules."""

from __future__ import annotations

import csv
from dataclasses import replace

import pytest
from fpl_helpers import make_player, record
from fpl_optimiser.backtest.history import Fixture
from fpl_optimiser.backtest.points_model import build_priors, expected_points
from fpl_optimiser.backtest.points_range import PointsRange, points_range
from fpl_optimiser.backtest.season import SeasonHistory
from fpl_optimiser.backtest.suspension import Suspension
from fpl_optimiser.forecast.ranges import format_table, write_csv

HOME = Fixture(opponent_team_id=20, was_home=True, goals_for=1, goals_against=1)
AWAY = Fixture(opponent_team_id=20, was_home=False, goals_for=1, goals_against=1)
WEEKS = 8


def _view(rules, *, fixtures=(HOME,), minutes=90, xg=0.4, saves=0, contribution=0):
    """One regular in each position, seen after seven identical matches."""
    records = []
    for gameweek in range(1, WEEKS + 1):
        for element_type in (1, 2, 3, 4):
            row = record(
                element_type,
                gameweek,
                element_type=element_type,
                minutes=minutes,
                opponents=fixtures if gameweek == WEEKS else (HOME,),
            )
            records.append(
                replace(row, expected_goals=xg, saves=saves, defensive_contribution=contribution)
            )
    return SeasonHistory(records, rules).view_at(WEEKS)


def _range(view, element_type, **kwargs) -> PointsRange:
    return points_range(make_player(element_type, element_type), view, build_priors(view), **kwargs)


@pytest.mark.parametrize("element_type", [1, 2, 3, 4])
@pytest.mark.parametrize("fixtures", [(HOME,), (HOME, AWAY)])
def test_chances_sum_to_one(rules, element_type, fixtures):
    chances = _range(_view(rules, fixtures=fixtures, saves=3), element_type).chances
    assert sum(chances.values()) == pytest.approx(1)
    assert min(chances.values()) >= 0


def test_average_stays_close_to_the_points_model(rules):
    view = _view(rules)
    for element_type in (2, 3, 4):
        model = expected_points(make_player(element_type, element_type), view, build_priors(view))
        assert _range(view, element_type).mean == pytest.approx(model, rel=0.2)


def test_blank_gameweek_is_certain_zero(rules):
    view = replace(_view(rules), fixtures={})
    assert _range(view, 3).chances == {0: 1.0}


def test_ruled_out_player_scores_nothing(rules):
    assert _range(_view(rules), 4, injury_availability=0.0).at_least(1) == 0


def test_probable_ban_moves_the_chance_to_zero(rules):
    view = _view(rules)
    banned = replace(view, suspended={4: Suspension(certain_matches=0, probable_matches=1)})
    ban = banned.suspended[4]
    assert _range(banned, 4).at_least(5) == pytest.approx(
        _range(view, 4).at_least(5) * ban.availability
    )


def test_better_scorer_hauls_more_often(rules):
    weak, strong = (_range(_view(rules, xg=xg), 4) for xg in (0.1, 0.9))
    assert strong.at_least(10) > 2 * weak.at_least(10)


def test_double_gameweek_adds_the_matches(rules):
    single = _range(_view(rules), 3)
    double = _range(_view(rules, fixtures=(HOME, HOME)), 3)
    assert double.mean == pytest.approx(2 * single.mean)
    assert double.at_least(10) > single.at_least(10)


def test_defensive_contribution_can_be_switched_off(rules):
    view = _view(rules, contribution=14)
    without = _range(view, 2, defensive_contribution=False)
    assert _range(view, 2).mean > without.mean + 1


def test_quantiles_and_tails():
    r = PointsRange({0: 0.1, 2: 0.6, 6: 0.2, 12: 0.1})
    assert r.mean == pytest.approx(3.6)
    assert (r.quantile(0.1), r.quantile(0.5), r.quantile(0.9)) == (0, 2, 6)
    assert r.at_least(6) == pytest.approx(0.3)


def test_table_and_csv(tmp_path):
    player = make_player(3, 3)
    ranges = {3: PointsRange({0: 0.1, 2: 0.6, 6: 0.2, 12: 0.1})}
    row = format_table([player], ranges).splitlines()[1]
    assert row.split() == ["p3", "(T1)", "3.6", "70%", "30%", "10%", "0%", "0", "and", "6"]
    write_csv(tmp_path / "new" / "ranges.csv", [player], ranges)
    header, values = csv.reader((tmp_path / "new" / "ranges.csv").open())
    assert header[5:] == ["0", "2", "6", "12"]
    assert [float(v) for v in values[5:]] == [0.1, 0.6, 0.2, 0.1]
