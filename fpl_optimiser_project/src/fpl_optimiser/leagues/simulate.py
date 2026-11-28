"""Monte Carlo of one gameweek for every mini-league manager, and the standings it leads to.

The points model gives each player an *expected* score. This turns the same components (minutes,
per-90 rates, team strength) into draws, so a manager's squad gets a distribution rather than a
number. Match scores are drawn once per fixture and shared: a clean sheet lands on every defender
of that team at once, and two managers who own the same players move together.

Forecast output, so terminal only — none of it goes on the league pages (docs/league-pages.md).

Usage, from the project folder, once the deadline has passed and picks are public:
    PYTHONPATH=src python -m fpl_optimiser.leagues.simulate              # the current gameweek
    PYTHONPATH=src python -m fpl_optimiser.leagues.simulate --gameweek 12
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from fpl_optimiser.backtest import points_model as pm
from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.leagues.export import load_leagues
from fpl_optimiser.leagues.gameweeks import get_json
from fpl_optimiser.live import injury_availability, load_live_history, load_previous_season

N_SIMS = 10_000
SEED = 42
SNAPSHOT_DIR = Path("outputs/snapshots")

GAP_WIDEN = 1.24
"""How much to stretch simulated gaps between managers before ranking them.

Measured by `sim_backtest` over GW2-11 of 2026-27: real head-to-head gaps were 1.24 standard
deviations of the simulated gap, not 1. Bonus is drawn independently of goals, and there is no
model of penalties or hauls, so the simulation's tails are too thin. Re-measure as weeks accrue."""

MIN_IN_XI = {2: 3, 3: 2, 4: 1}
"""Formation floors an auto-sub must respect: 3 defenders, 2 midfielders, 1 forward."""

HALF_MATCH = 0.5
"""Share of a match played by a starter withdrawn before the hour."""

Draws = tuple[np.ndarray, np.ndarray]
"""(goals for, goals against) per simulation, from one team's side of one match."""


@dataclass(frozen=True)
class FixtureParams:
    team_id: int
    opponent_id: int
    at_home: bool
    scored: float
    """Goals the player's team is expected to score here."""
    attack_multiplier: float


@dataclass(frozen=True)
class PlayerParams:
    """Everything `points_model.expected_points` uses for one player, before it takes the mean."""

    element_type: int
    probability_starts: float
    probability_plays: float
    sixty_given_start: float
    expected_minutes: float
    start_minutes: float
    goals_per_90: float
    assists_per_90: float
    bps_per_90: float
    saves_per_90: float
    dc_per_90: float
    availability: float
    fixtures: tuple[FixtureParams, ...]


def player_params(
    view: GameweekView, priors: pm.PositionPriors, player_id: int
) -> PlayerParams | None:
    """Mirror `expected_points`'s set-up for one player. None means no points are possible."""
    player = next((p for p in view.pool if p.id == player_id), None)
    if player is None:
        return None
    fixtures = view.fixtures.get(player_id, ())
    availability = 1.0
    ban = view.suspended.get(player_id)
    if fixtures and ban is not None:
        if ban.certain_matches:
            fixtures = fixtures[ban.certain_matches :]
        if fixtures and ban.probable_matches >= len(fixtures):
            availability = ban.availability
    if not fixtures:
        return None

    stats = view.stats(player_id)
    minutes = pm.forecast_minutes(
        stats,
        view.gameweek,
        injury_availability=view.injury_availability.get(player_id),
        days_rest=view.days_rest.get(player_id),
    )
    if minutes.expected_minutes <= 0:
        return None

    et, nineties = player.element_type, stats.nineties

    def rate(total: float, prior: dict[int, float]) -> float:
        return pm._shrunk_rate(float(total), nineties, prior[et])

    ps, pp = minutes.probability_starts, minutes.probability_plays
    # forecast_minutes does not expose what a start is worth; recover it from its own mean.
    cameo = (pp - ps) * pm.CAMEO_MINUTES
    start_minutes = (minutes.expected_minutes - cameo) / ps if ps > 0 else 0.0

    ratings, team = view.team_ratings, view.teams[player_id]
    fixture_params = []
    for fixture in fixtures:
        scored, _ = ratings.expected_goals(team, fixture.opponent_team_id, at_home=fixture.was_home)
        fixture_params.append(
            FixtureParams(
                team_id=team,
                opponent_id=fixture.opponent_team_id,
                at_home=fixture.was_home,
                scored=scored,
                attack_multiplier=scored / ratings.league_mean if ratings.league_mean else 1.0,
            )
        )
    return PlayerParams(
        element_type=et,
        probability_starts=ps,
        probability_plays=pp,
        sixty_given_start=minutes.sixty_given_start,
        expected_minutes=minutes.expected_minutes,
        start_minutes=start_minutes,
        goals_per_90=rate(sum(stats.expected_goals), priors.expected_goals),
        assists_per_90=rate(sum(stats.expected_assists), priors.expected_assists),
        bps_per_90=rate(sum(stats.bps), priors.bps),
        saves_per_90=rate(sum(stats.saves), priors.saves),
        dc_per_90=rate(sum(stats.defensive_contribution), priors.defensive_contribution),
        availability=availability,
        fixtures=tuple(fixture_params),
    )


class MatchScores:
    """One draw of every match's score, shared by everyone who plays in it."""

    def __init__(self, view: GameweekView, n: int, rng: np.random.Generator) -> None:
        self._ratings, self._n, self._rng = view.team_ratings, n, rng
        self._draws: dict[tuple[int, int, bool], Draws] = {}

    def get(self, team_id: int, opponent_id: int, at_home: bool) -> Draws:
        key = (team_id, opponent_id, at_home)
        if key not in self._draws:
            home, away = (team_id, opponent_id) if at_home else (opponent_id, team_id)
            home_rate, away_rate = self._ratings.expected_goals(home, away, at_home=True)
            home_goals = self._rng.poisson(home_rate, self._n)
            away_goals = self._rng.poisson(away_rate, self._n)
            self._draws[(home, away, True)] = (home_goals, away_goals)
            self._draws[(away, home, False)] = (away_goals, home_goals)
        return self._draws[key]


def simulate_player(
    params: PlayerParams | None, matches: MatchScores, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """(points, played) per simulation. Each term's mean matches `expected_points`'s."""
    points, played = np.zeros(n), np.zeros(n, dtype=bool)
    if params is None:
        return points, played
    et = params.element_type
    ps, pp = params.probability_starts, params.probability_plays
    for fixture in params.fixtures:
        goals_for, goals_against = matches.get(
            fixture.team_id, fixture.opponent_id, fixture.at_home
        )
        u = rng.random(n)
        here = rng.random(n) < params.availability
        start = (u < ps) & here
        cameo = (u >= ps) & (u < pp) & here
        sixty = start & (rng.random(n) < params.sixty_given_start)
        share = np.where(
            sixty,
            min(params.start_minutes, 90) / 90,
            np.where(start, HALF_MATCH, np.where(cameo, pm.CAMEO_MINUTES / 90, 0.0)),
        )
        # Rescale so the mean share is exactly the model's expected_minutes / 90.
        mean_share = float(share.mean())
        share = share * ((params.expected_minutes / 90) / mean_share) if mean_share else share
        on = start | cameo

        fixture_points = on.astype(float) + sixty.astype(float)
        if fixture.scored > 0:
            # Each team goal is the player's with probability (their expected goals / team's).
            per_goal = fixture.attack_multiplier * share / fixture.scored
            scorer = np.clip(params.goals_per_90 * per_goal, 0, 1)
            assister = np.clip(params.assists_per_90 * per_goal, 0, 1)
            fixture_points += rng.binomial(goals_for, scorer) * pm.GOAL_POINTS[et]
            fixture_points += rng.binomial(goals_for, assister) * pm.ASSIST_POINTS
        fixture_points += sixty * (goals_against == 0) * pm.CLEAN_SHEET_POINTS[et]
        if et in (1, 2):
            conceded_on_pitch = rng.binomial(goals_against, np.clip(share, 0, 1))
            fixture_points -= conceded_on_pitch // 2
        if et == 1:
            fixture_points += rng.poisson(params.saves_per_90 * share) // 3
        threshold = pm.DEFENSIVE_CONTRIBUTION_THRESHOLD.get(et)
        if threshold is not None:
            clears = rng.poisson(params.dc_per_90, n) >= threshold
            fixture_points += sixty * clears * pm.DEFENSIVE_CONTRIBUTION_POINTS
        bonus = min(pm._expected_bonus(params.bps_per_90 * fixture.attack_multiplier, et), 3.0)
        fixture_points += sixty * rng.binomial(3, bonus / 3, n)

        points += fixture_points
        played |= on
    return points, played


def manager_score(
    picks: Mapping[str, Any],
    sims: Mapping[int, tuple[np.ndarray, np.ndarray]],
    element_types: Mapping[int, int],
    n: int,
) -> np.ndarray:
    """A manager's gameweek score per simulation: auto-subs, armband, chips, minus hits."""
    ordered = sorted(picks["picks"], key=lambda q: q["position"])
    chip = picks.get("active_chip")
    ids = [q["element"] for q in ordered]
    points = np.stack([sims[i][0] for i in ids])
    played = np.stack([sims[i][1] for i in ids])
    positions = [element_types.get(i, 0) for i in ids]
    captain = next(j for j, q in enumerate(ordered) if q["is_captain"])
    vice = next(j for j, q in enumerate(ordered) if q["is_vice_captain"])

    if chip == "bboost":
        counts = np.ones((15, n), dtype=bool)
    else:
        counts = np.zeros((15, n), dtype=bool)
        counts[:11] = True
        # The reserve keeper only ever replaces the starting keeper.
        swap = ~played[0] & played[11]
        counts[0] &= ~swap
        counts[11] |= swap
        for bench in range(12, 15):
            for starter in range(1, 11):
                can = counts[starter] & ~played[starter] & played[bench] & ~counts[bench]
                if not can.any():
                    continue
                position = positions[starter]
                if positions[bench] != position and position in MIN_IN_XI:
                    remaining = sum(
                        counts[j] & played[j] for j in range(1, 15) if positions[j] == position
                    )
                    can &= remaining >= MIN_IN_XI[position]
                counts[starter] &= ~can
                counts[bench] |= can

    total = (points * counts).sum(axis=0)
    extra = 2 if chip == "3xc" else 1
    armband = np.where(
        played[captain], points[captain], np.where(counts[vice] & played[vice], points[vice], 0)
    )
    total += extra * armband
    return total - picks["entry_history"]["event_transfers_cost"]


def simulate_gameweek(
    view: GameweekView,
    picks_by_entry: Mapping[int, Mapping[str, Any]],
    *,
    n: int = N_SIMS,
    seed: int = SEED,
) -> dict[int, np.ndarray]:
    """Every manager's simulated score, all drawn from the same match results."""
    rng = np.random.default_rng(seed)
    priors = pm.build_priors(view)
    matches = MatchScores(view, n, rng)
    ids = sorted({q["element"] for p in picks_by_entry.values() for q in p["picks"]})
    sims = {i: simulate_player(player_params(view, priors, i), matches, n, rng) for i in ids}
    element_types = {p.id: p.element_type for p in view.pool}
    return {e: manager_score(p, sims, element_types, n) for e, p in picks_by_entry.items()}


def rank_distribution(
    totals_before: np.ndarray, scores: np.ndarray, *, widen: float = GAP_WIDEN
) -> np.ndarray:
    """P(each manager finishes in each place), shape (managers, places). Ties share the place.

    `scores` is (managers, sims). Gaps around each simulation's league mean are stretched by
    `widen`, which leaves every manager's mean untouched.
    """
    mean = scores.mean(axis=0)
    totals = totals_before[:, None] + mean + (scores - mean) * widen
    # Ties take the better place, as FPL ranks them.
    rank = (totals[None, :, :] > totals[:, None, :]).sum(axis=1)
    managers = len(totals_before)
    return np.stack([np.bincount(r, minlength=managers) for r in rank]) / scores.shape[1]


def pre_deadline_flags(
    payload: Mapping[str, Any], gameweek: int, snapshot_dir: Path = SNAPSHOT_DIR
) -> dict[int, float] | None:
    """Injury flags as they stood at the deadline, from the advisor's saved snapshots.

    Flags are overwritten in place by FPL, so after the deadline the live payload is the wrong
    source for anything but the current week. None when no pre-deadline snapshot exists.
    """
    deadline = next(e["deadline_time"] for e in payload["events"] if e["id"] == gameweek)
    cutoff = datetime.fromisoformat(deadline.replace("Z", "+00:00")).strftime("%Y%m%dT%H%M%SZ")
    snapshots = sorted(
        path
        for path in snapshot_dir.glob(f"bootstrap_gw{gameweek:02d}_*.json.gz")
        if path.name.removesuffix(".json.gz").rsplit("_", 1)[-1] < cutoff
    )
    if not snapshots:
        return None
    with gzip.open(snapshots[-1]) as fh:
        return injury_availability(json.load(fh))


def gameweek_view(
    payload: dict[str, Any],
    rules: Any,
    gameweek: int,
    previous: Any,
    flags: Mapping[int, float] | None,
) -> GameweekView:
    """The model's view of `gameweek` as of its deadline: results through the week before."""
    history = load_live_history(
        payload, rules, gameweek=gameweek, horizon=1, previous_season=previous
    )
    view = history.view_at(gameweek, known_through=gameweek - 1)
    return replace(view, injury_availability=dict(flags)) if flags is not None else view


def main(argv: list[str] | None = None) -> None:
    from fpl_optimiser.api import fetch_bootstrap
    from fpl_optimiser.rules import GameRules

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gameweek", type=int, default=None, help="Default: the current one.")
    parser.add_argument("--sims", type=int, default=N_SIMS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    payload = fetch_bootstrap()
    gameweek = args.gameweek or next(e["id"] for e in payload["events"] if e["is_current"])
    flags = pre_deadline_flags(payload, gameweek)
    if flags is None:
        # Only right if the deadline has just passed; FPL moves the flags on soon after.
        flags = injury_availability(payload)
    rules = GameRules.from_bootstrap(payload)
    view = gameweek_view(payload, rules, gameweek, load_previous_season(payload), flags)

    leagues = load_leagues()
    entries = sorted({e for cfg in leagues.values() for e in cfg["entries"]})
    picks = {e: get_json(f"entry/{e}/event/{gameweek}/picks/") for e in entries}
    scores = simulate_gameweek(view, picks, n=args.sims)
    before = {}
    for e in entries:
        history = get_json(f"entry/{e}/history/")["current"]
        before[e] = next((r["total_points"] for r in history if r["event"] == gameweek - 1), 0)

    for name, cfg in leagues.items():
        league = list(cfg["entries"])
        names = [cfg["entries"][e] for e in league]
        labels = [cfg["labels"].get(name, name.capitalize()) for name in names]
        totals = np.array([before[e] for e in league], dtype=float)
        stacked = np.stack([scores[e] for e in league])
        places = rank_distribution(totals, stacked)
        print(f"\n{name}: GW{gameweek}, {args.sims:,} sims (gaps widened x{GAP_WIDEN})")
        columns = [("before", 7), ("GW mean", 8), ("p10", 5), ("p90", 5), ("top wk", 7)]
        columns += [("P(1st)", 7), ("P(last)", 8)]
        print(f"{'':10}" + "".join(f"{label:>{width}}" for label, width in columns))
        week_top = stacked == stacked.max(axis=0)
        p_top_week = (week_top / week_top.sum(axis=0)).mean(axis=1)
        for i in np.argsort(-totals):
            p10, p90 = np.percentile(stacked[i], [10, 90])
            print(
                f"{labels[i]:10}{totals[i]:7.0f}{stacked[i].mean():8.1f}{p10:5.0f}{p90:5.0f}"
                f"{p_top_week[i]:7.0%}{places[i, 0]:7.0%}{places[i, -1]:8.0%}"
            )


if __name__ == "__main__":
    main()
