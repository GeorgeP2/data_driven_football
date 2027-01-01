"""Show each player's full range of scores for the next gameweek, not just the average.

    PYTHONPATH=src python -m fpl_optimiser.forecast.ranges --team-id <id>

Prints your squad and the players with the best chance of a haul, and writes the chance of every
score for every player to outputs/ranges_gw<NN>.csv.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from fpl_optimiser.api import fetch_bootstrap
from fpl_optimiser.backtest.points_model import build_priors
from fpl_optimiser.backtest.points_range import PointsRange, points_range
from fpl_optimiser.live import (
    fetch_squad,
    injury_availability,
    load_live_history,
    load_previous_season,
    next_gameweek,
)
from fpl_optimiser.players import Player
from fpl_optimiser.rules import GameRules

OUTPUT_DIR = Path("outputs")
BLANK = 2
"""Two points or fewer: turned up and did nothing, or did not turn up."""
HAUL = 10
TOP_PLAYERS = 15


def format_table(players: Sequence[Player], ranges: Mapping[int, PointsRange]) -> str:
    lines = [
        f"{'':<20} {'average':>7} {'blank':>6} {'5+':>5} {'10+':>5} {'15+':>5}  8 in 10 between"
    ]
    for player in players:
        r = ranges[player.id]
        lines.append(
            f"{player.name + ' (' + player.team_name + ')':<20.20} {r.mean:>7.1f} "
            f"{1 - r.at_least(BLANK + 1):>6.0%} {r.at_least(5):>5.0%} {r.at_least(HAUL):>5.0%} "
            f"{r.at_least(15):>5.0%}  {r.quantile(0.1)} and {r.quantile(0.9)}"
        )
    return "\n".join(lines)


def write_csv(path: Path, players: Sequence[Player], ranges: Mapping[int, PointsRange]) -> None:
    scores = sorted({score for r in ranges.values() for score in r.chances})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "name", "position", "team", "average", *scores])
        for p in players:
            r = ranges[p.id]
            writer.writerow(
                [p.id, p.name, p.position, p.team_name, round(r.mean, 3)]
                + [round(r.chances.get(score, 0.0), 5) for score in scores]
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--team-id", type=int, help="Also show this team's squad.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    payload = fetch_bootstrap()
    gameweek = next_gameweek(payload)
    if gameweek is None:
        raise SystemExit("There is no upcoming gameweek.")
    history = load_live_history(
        payload,
        GameRules.from_bootstrap(payload),
        gameweek=gameweek,
        previous_season=load_previous_season(payload),
    )
    view = replace(
        history.view_at(gameweek, known_through=gameweek - 1),
        injury_availability=injury_availability(payload),
    )
    priors = build_priors(view)
    ranges = {
        p.id: points_range(p, view, priors, injury_availability=view.injury_availability.get(p.id))
        for p in view.pool
    }
    ranked = sorted(view.pool, key=lambda p: (-ranges[p.id].mean, p.id))

    if args.team_id is not None:
        squad = set(fetch_squad(args.team_id, gameweek - 1, payload)[0])
        print(f"Your squad, GW{gameweek}\n")
        print(format_table([p for p in ranked if p.id in squad], ranges) + "\n")
    hauls = sorted(ranked, key=lambda p: -ranges[p.id].at_least(HAUL))[:TOP_PLAYERS]
    print(f"Best chances of {HAUL}+, GW{gameweek}\n")
    print(format_table(hauls, ranges))
    path = args.output_dir / f"ranges_gw{gameweek:02d}.csv"
    write_csv(path, ranked, ranges)
    print(f"\nEvery player's full range: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
