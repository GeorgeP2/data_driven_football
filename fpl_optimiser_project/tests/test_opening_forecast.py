"""The GW1 forecast: last season joined by name, and used only to pick the opening squad."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from fpl_helpers import make_player, record
from fpl_optimiser import cli
from fpl_optimiser.forecast import opening
from fpl_optimiser.forecast.opening import (
    FEATURE_NAMES,
    WEIGHTS,
    LastSeason,
    OpeningProvider,
    features,
    load_last_season,
    summarise_last_season,
)

REGULAR = LastSeason(minutes_share=0.9, points=4.5, chances=2.5)
FRINGE = LastSeason(minutes_share=0.1, points=0.3, chances=0.1)


def payload(next_gameweek: int, *names: tuple[int, str, str]) -> dict[str, Any]:
    return {
        "events": [
            {"id": gw, "deadline_time": "2027-08-20T17:30:00Z", "is_next": gw == next_gameweek}
            for gw in (1, 2)
        ],
        "elements": [{"id": i, "first_name": a, "second_name": b} for i, a, b in names],
    }


def test_there_is_a_weight_for_every_feature() -> None:
    assert len(WEIGHTS) == len(FEATURE_NAMES) == len(features(4, 100, REGULAR))


def test_last_season_is_totalled_per_gameweek() -> None:
    week = replace(record(7, 1, points=8), expected_goals=0.5, expected_assists=0.2)

    summary = summarise_last_season([week, replace(week, gameweek=2)])[7]

    assert summary.minutes_share == pytest.approx(180 / 3420)
    assert summary.points == pytest.approx(16 / 38)
    # A midfielder's goal is worth 5 and an assist 3.
    assert summary.chances == pytest.approx(2 * (0.5 * 5 + 0.2 * 3) / 38)


def test_a_regular_beats_a_fringe_player_at_the_same_price() -> None:
    forecast = OpeningProvider({1: REGULAR, 2: FRINGE})

    assert forecast(make_player(1, 3, cost_tenths=70)) > forecast(make_player(2, 3, cost_tenths=70))


def test_a_player_new_to_the_league_is_judged_on_price() -> None:
    forecast = OpeningProvider({})

    assert forecast(make_player(1, 4, cost_tenths=100)) > forecast(
        make_player(2, 4, cost_tenths=60)
    )


def test_an_injured_player_is_worth_nothing_unless_told_to_ignore_it() -> None:
    injured = make_player(1, 4, cost_tenths=140, availability=0.0)

    assert OpeningProvider({1: REGULAR})(injured) == 0.0
    assert OpeningProvider({1: REGULAR}, apply_availability=False)(injured) > 0.0


def test_history_follows_the_name_not_the_reissued_id(monkeypatch) -> None:
    # The July bug: id 1 was Saka last season and is Raya this season.
    archive = [
        replace(record(1, 1, points=10), name="Bukayo Saka"),
        replace(record(2, 1, points=2), name="David Raya"),
    ]
    monkeypatch.setattr(opening, "load_season", lambda *_, **__: archive)

    last = load_last_season(payload(1, (1, "David", "Raya"), (2, "Bukayo", "Saka")))

    assert last[1].points == pytest.approx(2 / 38)
    assert last[2].points == pytest.approx(10 / 38)


def test_too_few_matches_is_an_error(monkeypatch) -> None:
    monkeypatch.setattr(opening, "load_season", lambda *_, **__: [record(1, 1)])

    with pytest.raises(ValueError, match="matched"):
        load_last_season(payload(1, (1, "David", "Raya")))


@pytest.mark.parametrize(
    ("source", "gameweek", "expected"),
    [
        ("auto", 1, "opening"),
        ("auto", 2, "ep_next"),
        ("ep_next", 1, "ep_next"),
        ("opening", 2, "opening"),
    ],
)
def test_the_squad_picker_uses_it_only_before_gw1(monkeypatch, source, gameweek, expected) -> None:
    monkeypatch.setattr(cli, "load_last_season", lambda *_, **__: {})

    chosen = cli.choose_forecast(payload(gameweek), source, apply_availability=True)

    assert chosen.name == expected
