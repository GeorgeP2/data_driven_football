import re
from datetime import date

import numpy as np
import pandas as pd
import pytest
from football_stats.relegation import RelegationModel
from football_stats.site import (
    TEAMS,
    forecast_page,
    index_page,
    lede,
    percent,
    points_lines_page,
    team_paths,
    upcoming_fixtures,
)


def simulation(promoted=("Team 18",)):
    """A table where team i is most likely to finish i-th; Team 1 leads by three points."""
    rng = np.random.default_rng(0)
    teams = [f"Team {i}" for i in range(1, TEAMS + 1)]
    probs = rng.dirichlet(np.ones(TEAMS) * 0.3, TEAMS) + np.eye(TEAMS) * 5
    probs /= probs.sum(axis=1, keepdims=True)
    sim = pd.DataFrame(
        {
            "season": "2026-27",
            "team": teams,
            "gameweek": 15,
            "points": [40 - 2 * i - (i > 0) for i in range(TEAMS)],
            "goal_difference": list(range(10, 10 - TEAMS, -1)),
            "position": range(1, TEAMS + 1),
            "last_season_finish": [np.nan if t in promoted else i for i, t in enumerate(teams, 1)],
            "rating": np.linspace(1750, 1400, TEAMS),
            "expected_points": np.linspace(80, 30, TEAMS),
        }
    )
    return pd.concat([sim, pd.DataFrame(probs, columns=[str(i) for i in range(1, 21)])], axis=1)


ERRORS = pd.DataFrame(
    {
        "points_error": np.linspace(8, 1, 37),
        "position_error": np.linspace(3, 0.5, 37),
        "favourite_wins": np.linspace(0.3, 1, 37),
        "top4_right": np.linspace(2.5, 4, 37),
        "relegation_right": np.linspace(1.4, 3, 37),
    },
    index=pd.Index(range(1, 38), name="gameweek"),
)


def test_percent_keeps_tiny_chances_visible():
    assert percent(0) == "0%"
    assert percent(0.001) == "<1%"
    assert percent(0.744) == "74%"


def test_lede_names_leader_gap_and_relegation_favourites():
    sim = simulation()
    text = lede(sim)
    assert text.startswith("Team 1 lead by 3 points")
    bottom = sim.assign(r=sim[["18", "19", "20"]].sum(axis=1)).nlargest(3, "r")["team"]
    for team in bottom:
        assert team in text


def test_forecast_page_fills_every_placeholder():
    model = RelegationModel(intercept=-1.6, per_point=-0.44, per_gameweek=0.45)
    page = forecast_page(simulation(), ERRORS, model, date(2026, 12, 14))
    assert not re.search(r"__[A-Z_]+__", page)
    assert "14 December 2026" in page
    assert page.count("<tr") >= 2 * TEAMS
    assert "<td>Promoted</td>" in page


def test_index_links_every_page():
    page = index_page("Updated 14 December 2026")
    assert not re.search(r"__[A-Z_]+__", page)
    for href in ("forecast.html", "points_lines.html", "man_utd_relegation.html"):
        assert f'href="{href}"' in page


def fixture(home, away, kickoff, finished=False):
    return {
        "team_h": home,
        "team_a": away,
        "kickoff_time": kickoff,
        "finished": finished,
        "finished_provisional": finished,
    }


def test_upcoming_fixtures_in_kickoff_order_from_both_sides():
    teams = {1: "Arsenal", 2: "Coventry City", 3: "Hull City"}
    payload = [
        fixture(2, 1, "2026-12-27T15:00:00Z"),
        fixture(1, 3, "2026-12-20T20:00:00Z"),
        fixture(3, 2, "2026-12-13T15:00:00Z", finished=True),
        fixture(1, 2, None),  # not scheduled yet
    ]
    out = upcoming_fixtures(payload, teams, {"Arsenal", "Coventry", "Hull"})
    assert out["Arsenal"] == [["Sun 20 Dec", "Hull (H)"], ["Sun 27 Dec", "Coventry (A)"]]
    assert out["Coventry"] == [["Sun 27 Dec", "Arsenal (H)"]]
    assert out["Hull"] == [["Sun 20 Dec", "Arsenal (A)"]]


def test_points_lines_page_refuses_a_stale_simulation():
    sim = simulation()
    current = pd.DataFrame(
        [
            {"team": team, "gameweek": g, "points": g}
            for team in sim["team"]
            for g in range(1, 17)  # one match more than the simulation has seen
        ]
    )
    xgb = sim[["team"]].assign(
        played=16, title_probability=0.0, top4_probability=0.0, relegation_probability=0.0
    )
    with pytest.raises(ValueError, match="simulation table is not from the same results"):
        points_lines_page(pd.DataFrame(), current, sim, xgb, {}, date(2026, 12, 14))


def test_team_paths_are_matches_played_and_points():
    current = pd.DataFrame({"team": ["A", "A", "B"], "gameweek": [2, 1, 1], "points": [4, 3, 0]})
    assert team_paths(current) == {"A": [[1, 3], [2, 4]], "B": [[1, 0]]}
