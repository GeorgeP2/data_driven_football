"""Score the gameweek simulation against what actually happened, week by week.

Each finished gameweek is re-simulated from the model's view at that deadline (results through
the week before, injury flags from the advisor's saved snapshot where one exists) and every
manager's real picks. What it reports:

- per manager-week: bias, MAE, and how often the score landed in the simulated 50% and 80% ranges
- within a week: does the simulation order the managers? (week means removed)
- head to head against one manager: Brier score of P(beat) against a coin, and the ratio of real
  gap spread to simulated gap spread — the number `simulate.GAP_WIDEN` is set from

Usage, from the project folder:
    PYTHONPATH=src python -m fpl_optimiser.leagues.sim_backtest --team-id <your-entry-id>
    PYTHONPATH=src python -m fpl_optimiser.leagues.sim_backtest --team-id <id> --first 8 --last 11
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fpl_optimiser.leagues.export import load_leagues
from fpl_optimiser.leagues.gameweeks import GameweekSource
from fpl_optimiser.leagues.simulate import (
    N_SIMS,
    gameweek_view,
    pre_deadline_flags,
    simulate_gameweek,
)

Z_80 = 1.2816
Z_50 = 0.6745


@dataclass(frozen=True)
class ManagerWeek:
    gameweek: int
    entry: int
    actual: float
    mean: float
    q10: float
    q25: float
    q75: float
    q90: float
    flags: bool
    """Whether pre-deadline injury flags were available for this week."""


@dataclass(frozen=True)
class HeadToHead:
    gameweek: int
    rival: int
    p_beat: float
    gap_mean: float
    gap_sd: float
    gap_actual: float


def actual_score(picks: Mapping[str, Any]) -> float:
    history = picks["entry_history"]
    return float(history["points"] - history["event_transfers_cost"])


def score_week(
    gameweek: int,
    scores: Mapping[int, np.ndarray],
    picks: Mapping[int, Mapping[str, Any]],
    *,
    team_id: int | None,
    flags: bool,
) -> tuple[list[ManagerWeek], list[HeadToHead]]:
    weeks, pairs = [], []
    for entry, sim in scores.items():
        q10, q25, q75, q90 = np.percentile(sim, [10, 25, 75, 90])
        weeks.append(
            ManagerWeek(
                gameweek,
                entry,
                actual_score(picks[entry]),
                float(sim.mean()),
                float(q10),
                float(q25),
                float(q75),
                float(q90),
                flags,
            )
        )
    if team_id is not None and team_id in scores:
        mine = actual_score(picks[team_id])
        for rival, sim in scores.items():
            if rival == team_id:
                continue
            gap = scores[team_id] - sim
            pairs.append(
                HeadToHead(
                    gameweek,
                    rival,
                    p_beat=float((gap > 0).mean() + 0.5 * (gap == 0).mean()),
                    gap_mean=float(gap.mean()),
                    gap_sd=float(gap.std()),
                    gap_actual=mine - actual_score(picks[rival]),
                )
            )
    return weeks, pairs


def summarise_weeks(weeks: Sequence[ManagerWeek]) -> dict[str, float]:
    actual = np.array([w.actual for w in weeks])
    mean = np.array([w.mean for w in weeks])
    error = actual - mean
    by_week: dict[int, list[int]] = {}
    for i, w in enumerate(weeks):
        by_week.setdefault(w.gameweek, []).append(i)
    # Remove each week's league-wide level, which no squad choice controls.
    rel_actual, rel_mean = actual.copy(), mean.copy()
    for rows in by_week.values():
        rel_actual[rows] -= actual[rows].mean()
        rel_mean[rows] -= mean[rows].mean()
    return {
        "n": float(len(weeks)),
        "bias": float(error.mean()),
        "mae": float(np.abs(error).mean()),
        "in_50": float(np.mean([w.q25 <= w.actual <= w.q75 for w in weeks])),
        "in_80": float(np.mean([w.q10 <= w.actual <= w.q90 for w in weeks])),
        "within_week_corr": float(np.corrcoef(rel_actual, rel_mean)[0, 1]),
    }


def summarise_head_to_head(pairs: Sequence[HeadToHead]) -> dict[str, float]:
    p = np.array([h.p_beat for h in pairs])
    won = np.array([1.0 if h.gap_actual > 0 else 0.5 if h.gap_actual == 0 else 0.0 for h in pairs])
    z = np.array([(h.gap_actual - h.gap_mean) / h.gap_sd for h in pairs if h.gap_sd > 0])
    return {
        "n": float(len(pairs)),
        "brier": float(((p - won) ** 2).mean()),
        "brier_coin": float(((0.5 - won) ** 2).mean()),
        "gap_spread_ratio": float(z.std()),
        "in_80": float((np.abs(z) < Z_80).mean()),
        "in_50": float((np.abs(z) < Z_50).mean()),
    }


def main(argv: list[str] | None = None) -> None:
    from fpl_optimiser.api import fetch_bootstrap
    from fpl_optimiser.live import load_previous_season
    from fpl_optimiser.rules import GameRules

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--team-id", type=int, default=None, help="Entry to score head to head.")
    parser.add_argument("--first", type=int, default=2, help="First gameweek (default 2).")
    parser.add_argument("--last", type=int, default=None, help="Default: the last finished one.")
    parser.add_argument("--sims", type=int, default=N_SIMS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    payload = fetch_bootstrap()
    rules = GameRules.from_bootstrap(payload)
    previous = load_previous_season(payload)
    source = GameweekSource()
    last = args.last or max(e["id"] for e in payload["events"] if e["finished"])
    entries = sorted({e for cfg in load_leagues().values() for e in cfg["entries"]})

    weeks: list[ManagerWeek] = []
    pairs: list[HeadToHead] = []
    for gameweek in range(args.first, last + 1):
        flags = pre_deadline_flags(payload, gameweek)
        view = gameweek_view(payload, rules, gameweek, previous, flags)
        picks = {e: source.picks(e, gameweek) for e in entries}
        scores = simulate_gameweek(view, picks, n=args.sims)
        w, h = score_week(gameweek, scores, picks, team_id=args.team_id, flags=flags is not None)
        weeks += w
        pairs += h
        print(f"GW{gameweek}: simulated ({'with' if flags is not None else 'no'} injury flags)")

    print("\nManager-weeks")
    for label, rows in [
        ("all", weeks),
        ("with flags", [w for w in weeks if w.flags]),
        ("no flags", [w for w in weeks if not w.flags]),
    ]:
        if len(rows) < 2:
            continue
        s = summarise_weeks(rows)
        print(
            f"  {label:11} n={s['n']:.0f}  bias {s['bias']:+.1f}  MAE {s['mae']:.1f}  "
            f"in 50% {s['in_50']:.0%}  in 80% {s['in_80']:.0%}  "
            f"within-week corr {s['within_week_corr']:.2f}"
        )
    if pairs:
        s = summarise_head_to_head(pairs)
        print(
            f"\nHead to head, n={s['n']:.0f}: "
            f"Brier {s['brier']:.3f} vs coin {s['brier_coin']:.3f}; "
            f"real/simulated gap spread {s['gap_spread_ratio']:.2f}; "
            f"in 50% {s['in_50']:.0%}, in 80% {s['in_80']:.0%}"
        )


if __name__ == "__main__":
    main()
