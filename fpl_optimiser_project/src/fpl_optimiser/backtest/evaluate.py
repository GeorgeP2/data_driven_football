"""Score the *forecast*, not just the season.

A season simulation produces one number. Ten hyperparameters were tuned against that one number,
which is not model selection — it is curve-fitting, and it is why the current system's 20-point
margin over a decent human cannot be trusted.

But the forecast underneath makes a prediction for every player in every gameweek: roughly thirty
thousand of them, each with a known answer. That is the signal we should have been steering by all
along. It is three orders of magnitude more evidence, it takes seconds rather than ten minutes to
compute, and — unlike a season total — an improvement in it cannot be an accident of solver
tie-breaks or a lucky captain pick.

Three things are measured here:

- **Rank correlation** between forecast and actual points. This is the metric that matters, more
  than absolute error: the optimiser never needs to know that Haaland will score 7.3, only that he
  will out-score Wissa. A model with a large bias but the right ordering picks the right squad.
- **Calibration of the minutes model** — the component the backtest identified as the biggest
  lever, and one that has never been checked. When it says "70% chance of starting", do 70% of
  them start? An over-confident minutes model is how a squad ends up full of players who never
  take the pitch.
- **FPL's own forecast**, as an external benchmark: if our model cannot out-forecast the one FPL
  ships for free, we have built nothing. It is rebuilt from earlier results (`rebuilt_ep_next`),
  because the archive's own copy was saved after the matches and has their results in it.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta

from fpl_optimiser.backtest.points_model import PointsModel, forecast_minutes
from fpl_optimiser.backtest.season import SeasonHistory

logger = logging.getLogger(__name__)

POSITION_NAMES = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}

EP_NEXT_WINDOW = timedelta(days=30)
EP_NEXT_LEAD = timedelta(days=1)
"""FPL's form is a player's mean points over the last 30 days, read about a day before the first
kickoff."""


@dataclass
class ForecastScore:
    """How good a forecast was, across every player and gameweek it covered."""

    name: str
    observations: int = 0
    absolute_error: float = 0.0
    _pairs: list[tuple[float, float]] = field(default_factory=list)

    def add(self, forecast: float, actual: float) -> None:
        self.observations += 1
        self.absolute_error += abs(forecast - actual)
        self._pairs.append((forecast, actual))

    @property
    def mean_absolute_error(self) -> float:
        return self.absolute_error / self.observations if self.observations else 0.0

    @property
    def rank_correlation(self) -> float:
        """Spearman: does the forecast get the *ordering* right?"""
        if len(self._pairs) < 2:
            return 0.0
        forecasts = _ranks([f for f, _ in self._pairs])
        actuals = _ranks([a for _, a in self._pairs])
        return _pearson(forecasts, actuals)

    @property
    def correlation(self) -> float:
        if len(self._pairs) < 2:
            return 0.0
        return _pearson([f for f, _ in self._pairs], [a for _, a in self._pairs])


@dataclass
class Calibration:
    """Is a probability honest? Bucketed predicted-vs-observed, plus a Brier score."""

    buckets: int = 10
    _sum_predicted: list[float] = field(default_factory=list)
    _sum_observed: list[float] = field(default_factory=list)
    _counts: list[int] = field(default_factory=list)
    squared_error: float = 0.0
    observations: int = 0

    def __post_init__(self) -> None:
        self._sum_predicted = [0.0] * self.buckets
        self._sum_observed = [0.0] * self.buckets
        self._counts = [0] * self.buckets

    def add(self, predicted: float, happened: bool) -> None:
        index = min(self.buckets - 1, int(predicted * self.buckets))
        self._sum_predicted[index] += predicted
        self._sum_observed[index] += 1.0 if happened else 0.0
        self._counts[index] += 1
        self.squared_error += (predicted - (1.0 if happened else 0.0)) ** 2
        self.observations += 1

    @property
    def brier_score(self) -> float:
        """Mean squared error of the probability. Lower is better; 0.25 is a coin flip."""
        return self.squared_error / self.observations if self.observations else 0.0

    def reliability(self) -> list[tuple[float, float, int]]:
        """(mean predicted, observed rate, count) per bucket. Perfect calibration is y = x."""
        rows = []
        for index in range(self.buckets):
            count = self._counts[index]
            if not count:
                continue
            rows.append(
                (
                    self._sum_predicted[index] / count,
                    self._sum_observed[index] / count,
                    count,
                )
            )
        return rows


@dataclass
class Evaluation:
    """Everything measured in one pass over a season."""

    season: str
    overall: ForecastScore
    by_position: dict[int, ForecastScore]
    minutes: Calibration
    fpl_benchmark: ForecastScore | None
    """FPL's own forecast, rebuilt, on exactly the same rows as ours — or None if there were no
    kickoff times to rebuild it from."""

    ours_on_benchmark_rows: ForecastScore | None
    """Our forecast, restricted to the rows where FPL made one. The only fair comparison."""


def evaluate_season(
    history: SeasonHistory,
    season: str,
    model: PointsModel,
    *,
    gameweeks: Sequence[int] | None = None,
) -> Evaluation:
    """Forecast every player in every gameweek, then compare against what happened.

    Only players with a fixture are scored. A blank gameweek is a guaranteed zero for both the
    model and reality, and including those rows would inflate every correlation with thousands of
    free correct answers.
    """
    weeks = list(history.gameweeks if gameweeks is None else gameweeks)

    overall = ForecastScore("points-model")
    by_position = {t: ForecastScore(POSITION_NAMES[t]) for t in POSITION_NAMES}
    minutes = Calibration()
    fpl = ForecastScore("fpl-ep_next")
    ours_paired = ForecastScore("points-model")

    for gameweek in weeks:
        view = history.view_at(gameweek)
        actuals = history.actuals_at(gameweek)
        forecast = model.build(view, history)

        ep_next = rebuilt_ep_next(history, gameweek)

        for player in view.pool:
            if view.fixture_count(player.id) == 0:
                continue
            record = actuals[player.id]
            predicted = float(forecast(player))
            actual = float(record.total_points)

            overall.add(predicted, actual)
            by_position[player.element_type].add(predicted, actual)

            # Did they start? Scored per fixture, since a double gives two chances to.
            starts = forecast_minutes(view.stats(player.id), gameweek)
            for _ in range(record.fixture_count):
                minutes.add(starts.probability_starts, record.started > 0)

            if player.id in ep_next:
                fpl.add(ep_next[player.id], actual)
                ours_paired.add(predicted, actual)

    has_benchmark = fpl.observations > 0
    return Evaluation(
        season=season,
        overall=overall,
        by_position=by_position,
        minutes=minutes,
        fpl_benchmark=fpl if has_benchmark else None,
        ours_on_benchmark_rows=ours_paired if has_benchmark else None,
    )


def rebuilt_ep_next(history: SeasonHistory, gameweek: int) -> dict[int, float]:
    """FPL's `ep_next` as it stood before this deadline, from earlier results alone.

    The archive's `xP` column cannot be used after GW1. It tracks the *result* of its own gameweek
    with a correlation of 0.54-0.59 among players who played, where values logged live before
    the deadline manage 0.17, and none of that is explained by past points.

    `ep_next` turns out to be little more than form: this rebuild matches the values logged live
    in GW8-17 2026-27 at a correlation of 0.98 for fit players with one fixture. It has no injury
    flags, so like our own backtest forecast it is blind to them. That makes it a fair opponent
    but a weaker one than the real `ep_next`.

    Empty when the gameweek has no kickoff times, or nothing has been played in the window.
    """
    kickoffs = [
        fixture.kickoff
        for record in history.actuals_at(gameweek).values()
        for fixture in record.opponents
        if fixture.kickoff is not None
    ]
    if not kickoffs:
        return {}
    read_at = min(kickoffs) - EP_NEXT_LEAD
    points: dict[int, int] = {}
    matches: dict[int, int] = {}
    for earlier in (gw for gw in history.gameweeks if gw < gameweek):
        for player_id, record in history.actuals_at(earlier).items():
            played = [f.kickoff for f in record.opponents if f.kickoff is not None]
            if played and read_at - EP_NEXT_WINDOW <= min(played) and max(played) < read_at:
                points[player_id] = points.get(player_id, 0) + record.total_points
                matches[player_id] = matches.get(player_id, 0) + len(played)
    if not matches:
        return {}
    return {
        player_id: record.fixture_count * points.get(player_id, 0) / matches.get(player_id, 1)
        for player_id, record in history.actuals_at(gameweek).items()
    }


def _ranks(values: list[float]) -> list[float]:
    """Fractional ranks, averaging ties — which matter here, since most players score 0 or 1."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(order):
        stop = index
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[index]]:
            stop += 1
        average = (index + stop) / 2 + 1
        for position in range(index, stop + 1):
            ranks[order[position]] = average
        index = stop + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    variance_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(variance_x * variance_y)
    return covariance / denominator if denominator else 0.0


def format_evaluation(evaluation: Evaluation) -> str:
    lines = [f"Forecast quality — {evaluation.season}", ""]

    overall = evaluation.overall
    lines.append(
        f"  points forecast   n={overall.observations:>6}  "
        f"rank-corr {overall.rank_correlation:>5.3f}  "
        f"corr {overall.correlation:>5.3f}  MAE {overall.mean_absolute_error:>5.2f}"
    )
    for _element_type, score in sorted(evaluation.by_position.items()):
        if not score.observations:
            continue
        lines.append(
            f"    {score.name:<14} n={score.observations:>6}  "
            f"rank-corr {score.rank_correlation:>5.3f}  "
            f"corr {score.correlation:>5.3f}  MAE {score.mean_absolute_error:>5.2f}"
        )

    lines.append("")
    lines.append(
        f"  minutes model     n={evaluation.minutes.observations:>6}  "
        f"Brier {evaluation.minutes.brier_score:.4f}  (0.25 = a coin flip; lower is better)"
    )
    lines.append("    P(start) says ... they actually started")
    for predicted, observed, count in evaluation.minutes.reliability():
        drift = observed - predicted
        flag = "  <-- over-confident" if drift < -0.08 else ""
        lines.append(f"      {predicted:>5.0%}  ->  {observed:>5.0%}   (n={count:>5}){flag}")

    lines.append("")
    if evaluation.fpl_benchmark is None or evaluation.ours_on_benchmark_rows is None:
        lines.append("  FPL benchmark     unavailable — no kickoff times to rebuild ep_next from.")
    else:
        theirs = evaluation.fpl_benchmark
        ours = evaluation.ours_on_benchmark_rows
        lines.append(f"  Head to head, on the {ours.observations} rows with a rebuilt ep_next:")
        lines.append(
            f"    ours            rank-corr {ours.rank_correlation:>5.3f}   "
            f"MAE {ours.mean_absolute_error:>5.2f}"
        )
        lines.append(
            f"    FPL's ep_next   rank-corr {theirs.rank_correlation:>5.3f}   "
            f"MAE {theirs.mean_absolute_error:>5.2f}"
        )
        delta = ours.rank_correlation - theirs.rank_correlation
        verdict = "we beat it" if delta > 0 else "WE LOSE TO IT"
        lines.append(f"    -> {verdict} by {delta:+.3f} on rank correlation")

    return "\n".join(lines)
