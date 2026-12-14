import re
from datetime import date

import numpy as np
import pandas as pd
from football_stats.relegation import RelegationModel
from football_stats.site import TEAMS, forecast_page, index_page, lede, percent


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
