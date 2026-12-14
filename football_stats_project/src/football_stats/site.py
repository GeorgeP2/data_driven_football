"""Build the public stats site: an index page and the season forecast page.

The forecast page is rendered from ``outputs/simulation.csv`` (``football_stats.simulation``),
``outputs/backtest_by_gameweek.csv`` (``--backtest``) and ``outputs/relegation_model.json``
(``football_stats.relegation``). The other pages on the site are one-off snapshots that live only
in the site repo; ``PAGES`` lists them so the index can link to them.

Run from the project folder, after the simulation:
    PYTHONPATH=src python -m football_stats.site
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from football_stats.relegation import RelegationModel
from football_stats.standings import OUTPUTS

SITE_NAME = "Second Ball"
TAGLINE = "Premier League stats and forecasts, by George Priestley."
TEAMS = 20
COLUMNS = [
    *("Pos", "Team", "Played", "Points", "Goal diff", "Last season", "Rating"),
    *("Expected points", "Expected finish", "Title", "Top four", "Relegation"),
]


@dataclass(frozen=True)
class Page:
    file: str
    title: str
    blurb: str
    when: str  # shown on the index; the forecast's date is filled in at build time


FORECAST = Page(
    "forecast.html",
    "Where every team is likely to finish",
    "The rest of the season played out 10,000 times: title, top four, relegation and every "
    "position in between, with how far the forecast can be trusted.",
    "",
)
PAGES = [
    Page(
        "points_lines.html",
        "Points of no return",
        "How many points a team needs after each game to stay up, make the top four or win the "
        "title, from 31 seasons of tables. Pick any team and line.",
        "Snapshot, 3 December 2026",
    ),
    Page(
        "man_utd_relegation.html",
        "Why Man Utd were 19th but only 16% to go down",
        "Three models, three answers, and how much one input (last season's finish) moves them.",
        "Snapshot, 22 November 2026",
    ),
]

TEMPLATES = Path(__file__).parent / "templates"


def long_date(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def percent(p: float) -> str:
    """Whole percent; "<1%" for a chance that happened but rounds to nothing."""
    if p == 0:
        return "0%"
    return "<1%" if p < 0.005 else f"{p:.0%}"


def positions(sim: pd.DataFrame) -> np.ndarray:
    """Teams x finishing positions 1..20 probability matrix."""
    return sim[[str(i) for i in range(1, TEAMS + 1)]].to_numpy(float)


def lede(sim: pd.DataFrame) -> str:
    probs = positions(sim)
    table = sim.assign(title=probs[:, 0], relegation=probs[:, TEAMS - 3 :].sum(axis=1)).sort_values(
        "position"
    )
    leader, second = table.iloc[0], table.iloc[1]
    gap = int(leader["points"] - second["points"])
    lead = (
        f"{escape(leader['team'])} lead by {gap} point{'s' if gap != 1 else ''}"
        if gap
        else f"{escape(leader['team'])} top the table on goal difference"
    )
    down = table.nlargest(3, "relegation")
    names = [f"{escape(t.team)} ({t.relegation:.0%})" for t in down.itertuples()]
    return (
        f"{lead} and win the title in {leader['title']:.0%} of simulated seasons. "
        f"{names[0]}, {names[1]} and {names[2]} are the most likely to go down."
    )


def prob_cell(team: str, p: float, what: str) -> str:
    return (
        f'<td class="prob" title="{escape(team)}: {p:.1%} {what}"><div class="pb"><div class="pt">'
        f'<div class="pf" style="width:{p:.1%}"></div></div><span>{percent(p)}</span></div></td>'
    )


def forecast_table(sim: pd.DataFrame) -> str:
    probs = positions(sim)
    expected_finish = probs @ np.arange(1, TEAMS + 1)
    rows = []
    for i, t in enumerate(sim.itertuples()):
        team = str(t.team)
        last = "Promoted" if pd.isna(t.last_season_finish) else int(t.last_season_finish)
        cut = ' class="cut"' if t.position in (5, TEAMS - 2) else ""
        rows.append(
            f'<tr{cut}><td>{t.position}</td><td class="team">{escape(team)}</td>'
            f"<td>{t.gameweek}</td><td>{t.points}</td><td>{t.goal_difference:+d}</td>"
            f"<td>{last}</td><td>{t.rating:.0f}</td><td>{t.expected_points:.0f}</td>"
            f"<td>{expected_finish[i]:.1f}</td>"
            + prob_cell(team, probs[i, 0], "to win the title")
            + prob_cell(team, probs[i, :4].sum(), "to finish in the top four")
            + prob_cell(team, probs[i, TEAMS - 3 :].sum(), "to be relegated")
            + "</tr>"
        )
    head = "".join(
        '<th class="team">Team</th>' if h == "Team" else f"<th>{h}</th>" for h in COLUMNS
    )
    return (
        f'<div class="scroll forecast"><table><thead><tr>{head}</tr></thead>\n<tbody>\n'
        + "\n".join(rows)
        + "\n</tbody></table></div>"
    )


def position_grid(sim: pd.DataFrame) -> str:
    probs = positions(sim)
    head = "".join(f'<th scope="col">{i}</th>' for i in range(1, TEAMS + 1))
    rows = []
    for i, team in enumerate(sim["team"]):
        cells = []
        for j, p in enumerate(probs[i], start=1):
            shade = p**0.6  # lifts small chances so they stay visible
            classes = "c" + (" hi" if shade > 0.5 else "")
            classes += " z4" if j == 4 else " z17" if j == TEAMS - 3 else ""
            shown = "" if p < 0.005 else f"{p:.0%}".rstrip("%")
            cells.append(
                f'<td class="{classes}" style="--m:{shade:.0%}" '
                f'title="{escape(team)} finishing {j}: {p:.1%}">{shown}</td>'
            )
        rows.append(f'<tr><th scope="row">{escape(team)}</th>{"".join(cells)}</tr>')
    return (
        f'<div class="scroll grid"><table><thead><tr><th scope="col">Final position</th>{head}'
        "</tr></thead>\n<tbody>\n" + "\n".join(rows) + "\n</tbody></table></div>"
    )


def error_chart(errors: pd.DataFrame) -> tuple[str, str]:
    """Points error by gameweek as an SVG line chart, and the data for its hover readout."""
    width, left, right, top, bottom, y_max = 720, 44, 704, 14, 266, 10
    last = int(errors.index.max())

    def x(g: float) -> float:
        return left + (g - 1) / (last - 1) * (right - left)

    def y(v: float) -> float:
        return bottom - v / y_max * (bottom - top)

    parts = []
    for v in range(0, y_max + 1, 2):
        parts.append(
            f'<line class="g" x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}"></line>'
            f'<text class="t" x="36" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>'
        )
    for g in sorted({1, *range(5, last, 5), last}):
        parts.append(f'<text class="t" x="{x(g):.1f}" y="284" text-anchor="middle">{g}</text>')
    parts.append(
        f'<text class="t" x="{(left + right) / 2:.0f}" y="298" text-anchor="middle">Gameweek</text>'
    )
    points = " ".join(f"{x(g):.1f},{y(v):.1f}" for g, v in errors["points_error"].items())
    parts.append(
        f'<polygon class="a" points="{x(1):.1f},{bottom} {points} {x(last):.1f},{bottom}">'
        "</polygon>"
        f'<polyline class="l" points="{points}"></polyline>'
        f'<line id="errrule" class="r" y1="{top}" y2="{bottom}" x1="-10" x2="-10"></line>'
        '<circle id="errdot" class="d" r="5" cx="-10" cy="-10"></circle>'
    )
    first_err, last_err = errors["points_error"].iloc[0], errors["points_error"].iloc[-1]
    label = (
        f"Line chart: average error in predicted final points falls from {first_err:.1f} after "
        f"gameweek 1 to {last_err:.1f} after gameweek {last}."
    )
    data = [
        [
            int(g),
            round(r.points_error, 1),
            round(r.position_error, 1),
            round(r.favourite_wins * 100),
            round(r.top4_right, 1),
            round(r.relegation_right, 1),
            round(x(g), 1),
            round(y(r.points_error), 1),
        ]
        for g, r in errors.iterrows()
    ]
    chart = (
        '<div class="linechart"><h3>Average error in predicted final points, per team</h3>'
        f'<svg id="errsvg" viewBox="0 0 {width} 300" role="img" aria-label="{label}">'
        + "".join(parts)
        + '</svg><div id="errtip" hidden></div></div>'
    )
    return chart, json.dumps(data)


def error_table(errors: pd.DataFrame) -> str:
    last = int(errors.index.max())
    rows = []
    for g in sorted({1, *range(5, last, 5), last}):
        r = errors.loc[g]
        rows.append(
            f"<tr><td>{g}</td><td>{r.points_error:.1f}</td><td>{r.position_error:.1f}</td>"
            f"<td>{r.favourite_wins:.0%}</td><td>{r.top4_right:.1f}</td>"
            f"<td>{r.relegation_right:.1f}</td></tr>"
        )
    return (
        '<div class="scroll narrow"><table><thead><tr><th>After gameweek</th><th>Points error</th>'
        "<th>Position error</th><th>Title favourite wins</th><th>Top-four picks right (of 4)</th>"
        "<th>Relegation picks right (of 3)</th></tr></thead>\n<tbody>\n"
        + "\n".join(rows)
        + "\n</tbody></table></div>"
    )


def lookup_grid(model: RelegationModel) -> tuple[str, float]:
    """Relegation chance by points and matches played, and the chance for 8 points after 10."""
    played = [5, 10, 15, 20, 25, 30, 35, 38]
    head = "".join(f'<th scope="col">{g}</th>' for g in played)
    rows = []
    for pts in range(0, 45, 4):
        cells = []
        for g in played:
            p = float(model.predict(pts, g))
            cells.append(
                f'<td class="c{" hi" if p >= 0.5 else ""}" style="--m:{p:.0%}" '
                f'title="{pts} points after {g} matches: {p:.0%} relegated">{p * 100:.0f}</td>'
            )
        rows.append(f'<tr><th scope="row">{pts}</th>{"".join(cells)}</tr>')
    eight = float(model.predict(8, 10))
    table = (
        '<div class="scroll grid lookup"><table><thead><tr><th scope="col">Points \\ matches '
        f"played</th>{head}</tr></thead>\n<tbody>\n" + "\n".join(rows) + "\n</tbody></table></div>"
    )
    return table, eight


def fill(template: str, **values: str) -> str:
    """Replace each ``__KEY__`` in a template under ``templates/``."""
    out = (TEMPLATES / template).read_text()
    for key, value in values.items():
        out = out.replace(f"__{key.upper()}__", value)
    return out


def forecast_page(
    sim: pd.DataFrame, errors: pd.DataFrame, model: RelegationModel, as_of: date
) -> str:
    sim = sim.sort_values("position").reset_index(drop=True)
    chart, error_data = error_chart(errors)
    lookup, eight = lookup_grid(model)
    played = sim["gameweek"].to_numpy()
    unequal = (
        " Teams have not all played the same number of matches."
        if (played != played[0]).any()
        else ""
    )
    return fill(
        "forecast.html",
        title=f"{FORECAST.title} · {SITE_NAME}",
        site=SITE_NAME,
        season=str(sim["season"].iloc[0]),
        date=long_date(as_of),
        heading=FORECAST.title,
        lede=lede(sim),
        forecast_table=forecast_table(sim),
        unequal=unequal,
        position_grid=position_grid(sim),
        error_chart=chart,
        error_table=error_table(errors),
        error_data=error_data,
        eight=f"{eight:.0%}",
        lookup=lookup,
    )


def index_page(forecast_when: str) -> str:
    pages = [Page(FORECAST.file, FORECAST.title, FORECAST.blurb, forecast_when), *PAGES]
    cards = "\n".join(
        f'<li><a class="card" href="{p.file}"><b>{escape(p.title)}</b>'
        f"<span>{escape(p.blurb)}</span><small>{escape(p.when)}</small></a></li>"
        for p in pages
    )
    return fill("index.html", title=SITE_NAME, site=SITE_NAME, tagline=TAGLINE, cards=cards)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--simulation", type=Path, default=OUTPUTS / "simulation.csv")
    ap.add_argument("--backtest", type=Path, default=OUTPUTS / "backtest_by_gameweek.csv")
    ap.add_argument("--model", type=Path, default=OUTPUTS / "relegation_model.json")
    ap.add_argument(
        "--date", type=date.fromisoformat, help="date of the table (default: the simulation file's)"
    )
    ap.add_argument("--out", type=Path, default=OUTPUTS / "site")
    args = ap.parse_args()

    sim = pd.read_csv(args.simulation)
    errors = pd.read_csv(args.backtest, index_col="gameweek")
    model = RelegationModel(**json.loads(args.model.read_text()))
    as_of = args.date or date.fromtimestamp(args.simulation.stat().st_mtime)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / FORECAST.file).write_text(forecast_page(sim, errors, model, as_of))
    (args.out / "index.html").write_text(index_page(f"Updated {long_date(as_of)}"))
    print(f"-> {args.out / FORECAST.file}\n-> {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
