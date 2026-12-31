"""Split each finished gameweek into forecast, repeating model error, decisions and luck.

    PYTHONPATH=src python -m fpl_optimiser.forecast.split --team-id <id>

    points = forecast + repeating error + decisions + luck

  * forecast        — what the model expected of the team the advisor picked, less its hits.
  * repeating error — what the model's misses in *earlier* weeks said to add to that forecast.
  * decisions       — points scored by the team actually fielded, less the advisor's team.
  * luck            — whatever is left. Really "not predictable by us yet", not proven chance.

One manager's scores cannot separate a repeating error from luck inside a season: at about 12
points of luck a week, a 2-point error needs some 280 gameweeks to confirm. So the repeating
error is estimated from every player the model expects to play, about 200 a week, and only the
share the evidence supports is applied. Waiting for significance would mean never acting.

The advisor's team is rebuilt from the previous squad, the saved plan's transfers and the logged
forecast. Plans do not record chips, so the chip that was played counts as the advisor's.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fpl_optimiser.backtest.scoring import score_gameweek
from fpl_optimiser.leagues.gameweeks import cached_json, get_json
from fpl_optimiser.model import Squad
from fpl_optimiser.players import Player, parse_players
from fpl_optimiser.rules import GameRules

LOG_DIR = Path("outputs/forecast_log")
RECORDS_DIR = Path("records")
TOTAL_GAMEWEEKS = 38
POINTS_PER_HIT = 4

MIN_XP = 2.0
"""Below this a player is not expected to play much. That under-forecast is known and harmless
(docs/forecast-log.md), and would swamp the errors on players who could be picked."""

MIN_WEEKS = 4
"""Fewer earlier weeks than this and no repeating error is claimed."""

SQUAD_REBUILDING_CHIPS = ("wildcard", "freehit")


@dataclass(frozen=True)
class Outcome:
    """The two facts `score_gameweek` reads about a player's week."""

    total_points: int
    minutes: int


@dataclass(frozen=True)
class Tendency:
    """A weekly quantity's mean, its standard error, and how much of the mean to believe."""

    mean: float
    standard_error: float

    @property
    def share(self) -> float:
        """0 when the mean is within its own noise, approaching 1 as the evidence builds."""
        if self.mean == 0:
            return 0.0
        return max(0.0, 1 - (self.standard_error / self.mean) ** 2)

    @property
    def believed(self) -> float:
        return self.mean * self.share


@dataclass(frozen=True)
class RepeatingError:
    """error = level + gap * (ep_next - xp), each averaged over weeks."""

    level: Tendency
    gap: Tendency
    weeks: int

    def correction(self, xp: float, ep_next: float) -> float:
        if xp < MIN_XP:
            return 0.0
        return self.level.believed + self.gap.believed * (ep_next - xp)


NO_ERROR = RepeatingError(Tendency(0.0, 0.0), Tendency(0.0, 0.0), 0)


@dataclass(frozen=True)
class WeekSplit:
    gameweek: int
    forecast: float
    repeating: float
    decisions: int
    actual: int
    note: str = ""

    @property
    def luck(self) -> float:
        return self.actual - self.forecast - self.repeating - self.decisions


def week_line(
    rows: Sequence[Mapping[str, Any]], outcomes: Mapping[int, Outcome]
) -> tuple[float, float] | None:
    """One week's least-squares (level, gap) for the model's misses."""
    kept = [r for r in rows if r["xp"] >= MIN_XP and r["id"] in outcomes]
    gaps = [r["ep_next"] - r["xp"] for r in kept]
    if len(kept) < 3 or len(set(gaps)) < 2:
        return None
    errors = [outcomes[r["id"]].total_points - r["xp"] for r in kept]
    slope, intercept = statistics.linear_regression(gaps, errors)
    return intercept, slope


def _tendency(values: Sequence[float]) -> Tendency:
    return Tendency(statistics.fmean(values), statistics.stdev(values) / len(values) ** 0.5)


def repeating_error(lines: Sequence[tuple[float, float]]) -> RepeatingError:
    """Treat each week as one observation: its players' misses are correlated."""
    if len(lines) < MIN_WEEKS:
        return NO_ERROR
    return RepeatingError(
        _tendency([line[0] for line in lines]), _tendency([line[1] for line in lines]), len(lines)
    )


def best_lineup(squad: Sequence[Player], xp: Mapping[int, float], rules: GameRules) -> Squad:
    """The highest-forecast legal XI from fifteen, captained by its highest forecast."""
    points = {p.id: xp.get(p.id, 0.0) for p in squad}
    ranked = sorted(squad, key=lambda p: (-points[p.id], p.id))
    limits = {rule.element_type: rule for rule in rules.positions}
    chosen: list[Player] = []
    for element_type, rule in limits.items():
        chosen += [p for p in ranked if p.element_type == element_type][: rule.min_play]
    for player in ranked:
        used = sum(p.element_type == player.element_type for p in chosen)
        if (
            len(chosen) < rules.starting_size
            and player not in chosen
            and used < limits[player.element_type].max_play
        ):
            chosen.append(player)
    starters = [p for p in ranked if p in chosen]
    # The reserve keeper always takes the first bench slot.
    bench = sorted((p for p in ranked if p not in chosen), key=lambda p: p.position != "GKP")
    return Squad(tuple(starters), tuple(bench), starters[0], starters[1], points)


def split_week(
    gameweek: int,
    *,
    squad: Sequence[Player],
    rows: Sequence[Mapping[str, Any]],
    outcomes: Mapping[int, Outcome],
    error: RepeatingError,
    rules: GameRules,
    hit_points: int,
    chip: str | None,
    actual: int,
    note: str = "",
) -> WeekSplit:
    """Split one week, given the fifteen the advisor would have held."""
    xp = {r["id"]: r["xp"] for r in rows}
    corrections = {r["id"]: error.correction(r["xp"], r["ep_next"]) for r in rows}
    lineup = best_lineup(squad, xp, rules)
    counted = lineup.players if chip == "bboost" else lineup.starting_xi
    multiplier = 3 if chip == "3xc" else 2

    def total(values: Mapping[int, float]) -> float:
        armband = (multiplier - 1) * values.get(lineup.captain.id, 0.0)
        return sum(values.get(p.id, 0.0) for p in counted) + armband

    advised = score_gameweek(
        lineup,
        outcomes,  # type: ignore[arg-type]  # reads only total_points and minutes
        rules,
        gameweek,
        transfer_hit_points=hit_points,
        bench_boost=chip == "bboost",
        captain_multiplier=multiplier,
    ).points
    return WeekSplit(
        gameweek, total(xp) - hit_points, total(corrections), actual - advised, actual, note
    )


def load_forecasts(directories: Sequence[Path]) -> dict[int, list[dict[str, Any]]]:
    """Each gameweek's own forecast rows, from every pool log found."""
    forecasts: dict[int, list[dict[str, Any]]] = {}
    for directory in directories:
        for path in sorted(directory.glob("pool_gw*.json")):
            payload = json.loads(path.read_text())
            forecasts[payload["forecast_for_gameweek"]] = [
                row for row in payload["rows"] if row["horizon_depth"] == 0
            ]
    return forecasts


def load_plan(records: Path, gameweek: int) -> dict[str, Any] | None:
    paths = sorted(records.glob(f"plan_gw{gameweek:02d}_*.json"))
    if not paths:
        return None
    week: dict[str, Any] = json.loads(paths[-1].read_text())["weeks"][0]
    return week


def advised_ids(
    previous: set[int], fielded: set[int], plan: dict[str, Any] | None, chip: str | None
) -> tuple[set[int], str]:
    """The fifteen the advisor would have held, with a note when that had to be assumed."""
    if chip in SQUAD_REBUILDING_CHIPS:
        return fielded, f"{chip}: squad taken as advised"
    if plan is None:
        return fielded, "no saved plan: transfers taken as advised"
    outs = {t["out_id"] for t in plan["transfers"]}
    if not outs <= previous:
        return fielded, "plan does not fit last week's squad: transfers taken as advised"
    advised = (previous - outs) | {t["in_id"] for t in plan["transfers"]}
    return advised, "" if advised == fielded else "transfers differed from the plan"


def print_report(
    splits: Sequence[WeekSplit], error: RepeatingError, better: int, tried: int
) -> None:
    print("Points = forecast + repeating error + decisions + luck\n")
    print(
        f"{'GW':>4} {'forecast':>9} {'repeating':>10} {'decisions':>10} {'luck':>7} {'actual':>7}"
    )
    for s in splits:
        print(
            f"{s.gameweek:>4} {s.forecast:>9.1f} {s.repeating:>+10.1f} {s.decisions:>+10d} "
            f"{s.luck:>+7.1f} {s.actual:>7}{'  ' + s.note if s.note else ''}"
        )
    print(
        f"{'all':>4} {sum(s.forecast for s in splits):>9.1f} "
        f"{sum(s.repeating for s in splits):>+10.1f} {sum(s.decisions for s in splits):>+10d} "
        f"{sum(s.luck for s in splits):>+7.1f} {sum(s.actual for s in splits):>7}"
    )
    if len(splits) > 1:
        spread = statistics.stdev(s.luck for s in splits)
        print(
            f"\nLuck swings by about {spread:.0f} points a week, so a total within "
            f"+-{2 * spread * len(splits) ** 0.5:.0f} over {len(splits)} weeks is ordinary."
        )

    print(f"\nRepeating model error, from players forecast {MIN_XP:g}+ points:")
    if not error.weeks:
        print(f"  needs {MIN_WEEKS} finished weeks of forecasts")
        return
    left = max(0, TOTAL_GAMEWEEKS - max(s.gameweek for s in splits))
    shrink = (error.weeks / (error.weeks + left)) ** 0.5
    for label, t in (
        ("every player", error.level),
        ("per point FPL rates them higher", error.gap),
    ):
        print(
            f"  {label:<32} {t.mean:+.2f} +-{2 * t.standard_error:.2f}   "
            f"applying {t.share:.0%} of it   (+-{2 * t.standard_error * shrink:.2f} by GW38)"
        )
    if tried:
        print(
            f"  Applied using earlier weeks only, it would have improved {better} of {tried} weeks."
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--team-id", type=int, required=True)
    parser.add_argument("--log-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--records-dir", type=Path, default=RECORDS_DIR)
    args = parser.parse_args(argv)

    payload = get_json("bootstrap-static/")
    rules = GameRules.from_bootstrap(payload)
    players = {p.id: p for p in parse_players(payload, rules)}
    # `finished` can be set before bonus is final; `data_checked` means the points will not move.
    done = {e["id"] for e in payload["events"] if e["finished"] and e["data_checked"]}
    forecasts = load_forecasts([args.records_dir, args.log_dir])
    gameweeks = sorted(done & set(forecasts))
    if not gameweeks:
        raise SystemExit("No finished gameweek has a logged forecast yet.")

    def picks(gameweek: int) -> dict[str, Any]:
        key = f"picks_{args.team_id}_gw{gameweek:02d}"
        result: dict[str, Any] = cached_json(
            f"entry/{args.team_id}/event/{gameweek}/picks/", key, True
        )
        return result

    def ids(gameweek: int) -> set[int]:
        return {p["element"] for p in picks(gameweek)["picks"]}

    def held_before(gameweek: int) -> set[int]:
        earlier = gameweek - 1
        # A free hit's squad is handed back, so the one before it is what carries over.
        while earlier > 1 and picks(earlier)["active_chip"] == "freehit":
            earlier -= 1
        return ids(earlier) if earlier else set()

    splits: list[WeekSplit] = []
    lines: list[tuple[float, float]] = []
    better = tried = 0
    for gameweek in gameweeks:
        rows = forecasts[gameweek]
        live = cached_json(f"event/{gameweek}/live/", f"live_gw{gameweek:02d}", True)
        outcomes = {
            e["id"]: Outcome(e["stats"]["total_points"], e["stats"]["minutes"])
            for e in live["elements"]
        }
        error = repeating_error(lines)
        week = picks(gameweek)
        chip, history = week["active_chip"], week["entry_history"]
        plan = load_plan(args.records_dir, gameweek)
        advised, note = advised_ids(held_before(gameweek), ids(gameweek), plan, chip)
        planned = plan is not None and "taken as advised" not in note
        splits.append(
            split_week(
                gameweek,
                squad=[players[i] for i in sorted(advised)],
                rows=rows,
                outcomes=outcomes,
                error=error,
                rules=rules,
                hit_points=(
                    plan["hits"] * POINTS_PER_HIT
                    if plan is not None and planned
                    else history["event_transfers_cost"]
                ),
                chip=chip,
                actual=history["points"] - history["event_transfers_cost"],
                note=note,
            )
        )
        if error.weeks:
            scored = [r for r in rows if r["xp"] >= MIN_XP and r["id"] in outcomes]
            misses = [(outcomes[r["id"]].total_points - r["xp"], r) for r in scored]
            raw = sum(miss**2 for miss, _ in misses)
            fixed = sum((miss - error.correction(r["xp"], r["ep_next"])) ** 2 for miss, r in misses)
            tried += 1
            better += fixed < raw
        line = week_line(rows, outcomes)
        if line is not None:
            lines.append(line)

    print_report(splits, repeating_error(lines), better, tried)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
