"""The weekly split: its parts must add up, and it must not claim more than the evidence shows."""

from __future__ import annotations

import pytest
from fpl_helpers import make_player
from fpl_optimiser.forecast.split import (
    NO_ERROR,
    Outcome,
    RepeatingError,
    Tendency,
    advised_ids,
    best_lineup,
    repeating_error,
    split_week,
    week_line,
)

SHAPE = [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]
SQUAD = [make_player(i + 1, element_type) for i, element_type in enumerate(SHAPE)]
XP = {p.id: 2.0 + p.id / 10 for p in SQUAD}
ROWS = [{"id": i, "xp": xp, "ep_next": xp + 1} for i, xp in XP.items()]
PLAYED = {p.id: Outcome(total_points=p.id, minutes=90) for p in SQUAD}


def _split(rules, *, actual=100, outcomes=PLAYED, error=NO_ERROR, hit_points=0, chip=None):
    return split_week(
        10,
        squad=SQUAD,
        rows=ROWS,
        outcomes=outcomes,
        error=error,
        rules=rules,
        hit_points=hit_points,
        chip=chip,
        actual=actual,
    )


def test_lineup_is_the_best_legal_eleven(rules):
    lineup = best_lineup(SQUAD, XP, rules)
    assert lineup.formation == "3-4-3"
    assert lineup.player_ids == {p.id for p in SQUAD}
    assert (lineup.captain.id, lineup.vice_captain.id) == (15, 14)
    assert [p.id for p in lineup.bench] == [1, 8, 4, 3]


def test_parts_add_up_to_the_actual_score(rules):
    error = RepeatingError(Tendency(0.5, 0.0), Tendency(0.1, 0.0), 8)
    week = _split(rules, actual=70, error=error, hit_points=4)
    assert week.forecast + week.repeating + week.decisions + week.luck == pytest.approx(70)
    # Eleven starters plus the armband, each corrected by 0.5 + 0.1 * 1.
    assert week.repeating == pytest.approx(12 * 0.6)


def test_following_the_advice_leaves_no_decision_points(rules):
    lineup = best_lineup(SQUAD, XP, rules)
    advised = sum(p.id for p in lineup.starting_xi) + lineup.captain.id
    assert _split(rules, actual=advised).decisions == 0
    assert _split(rules, actual=advised - 5).decisions == -5


def test_absent_starter_is_replaced_before_decisions_are_judged(rules):
    outcomes = {**PLAYED, 9: Outcome(total_points=0, minutes=0)}
    lineup = best_lineup(SQUAD, XP, rules)
    advised = sum(p.id for p in lineup.starting_xi) + 15 - 9 + 8
    assert _split(rules, actual=advised, outcomes=outcomes).decisions == 0


def test_chips_count_in_the_forecast(rules):
    plain = _split(rules).forecast
    assert _split(rules, chip="3xc").forecast == pytest.approx(plain + XP[15])
    assert _split(rules, chip="bboost").forecast == pytest.approx(
        plain + XP[1] + XP[8] + XP[4] + XP[3]
    )


def test_noise_is_not_applied_and_steady_error_is():
    noisy = repeating_error([(1.0, 0.2), (-1.0, -0.2), (1.1, 0.2), (-1.0, -0.2)])
    assert noisy.correction(4.0, 5.0) == 0.0
    steady = repeating_error([(0.50, 0.2), (0.52, 0.21), (0.48, 0.19), (0.50, 0.2)])
    assert steady.correction(4.0, 5.0) == pytest.approx(0.7, abs=0.01)


def test_too_few_weeks_claim_nothing():
    assert repeating_error([(0.5, 0.2)] * 3) is NO_ERROR


def test_week_line_ignores_players_not_expected_to_play():
    rows = [{"id": i, "xp": 3.0, "ep_next": 3.0 + i} for i in range(1, 5)]
    outcomes = {i: Outcome(total_points=4 + 2 * i, minutes=90) for i in range(1, 5)}
    fringe = {"id": 9, "xp": 0.5, "ep_next": 0.0}
    line = week_line([*rows, fringe], {**outcomes, 9: Outcome(20, 90)})
    assert line == pytest.approx((1.0, 2.0))


def test_advised_squad_follows_the_plan_not_the_fielded_team():
    plan = {"transfers": [{"out_id": 1, "in_id": 9}], "hits": 0}
    assert advised_ids({1, 2}, {2, 9}, plan, None) == ({2, 9}, "")
    squad, note = advised_ids({1, 2}, {1, 2}, plan, None)
    assert squad == {2, 9} and "differed" in note


@pytest.mark.parametrize(
    ("plan", "chip"),
    [
        (None, None),
        ({"transfers": [{"out_id": 1, "in_id": 9}]}, "freehit"),
        ({"transfers": [{"out_id": 7, "in_id": 9}]}, None),
    ],
)
def test_advised_squad_says_when_it_is_assumed(plan, chip):
    squad, note = advised_ids({1, 2}, {3, 4}, plan, chip)
    assert squad == {3, 4} and "taken as advised" in note
