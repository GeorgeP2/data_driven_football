"""Every score a player might get in a gameweek, with its probability.

`points_model.expected_points` works out each part of a player's score and adds up the averages.
An average cannot say how likely a haul is, and FPL scores are nothing like a bell curve: most
starters get 2, a few get 10 or more. This keeps the parts as probabilities and combines them.

It uses the same minutes, rates and team ratings as the points model, but the real scoring rules
where that model uses straight lines (a point per two goals conceded and per three saves), and
three things the model leaves out or treats as an average: cards, assists FPL awards that xA
misses, and bonus that follows from what the player did. So `PointsRange.mean` is close to the
model's forecast but not equal to it.

The constants were measured on 2023-24 and 2024-25.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from fpl_optimiser.backtest.points_model import (
    ASSIST_POINTS,
    CAMEO_MINUTES,
    CLEAN_SHEET_POINTS,
    DEFENSIVE_CONTRIBUTION_POINTS,
    DEFENSIVE_CONTRIBUTION_THRESHOLD,
    GOAL_POINTS,
    PlayerRates,
    PositionPriors,
    forecast_minutes,
    playable_fixtures,
    player_rates,
    poisson_at_least,
)
from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.players import Player

Distribution = dict[int, float]

MATCH_MINUTES = 90.0
SAVES_PER_POINT = 3
CONCEDED_PER_POINT = 2

ASSISTS_PER_XA = {1: 1.0, 2: 1.25, 3: 1.35, 4: 2.1}
"""FPL assists per expected assist. FPL also pays for rebounds, deflections and penalties won,
which xA does not count, and forwards get most of those. 2025-26 gave 1.28, 1.32 and 2.12."""

YELLOW_CARD = {1: 0.08, 2: 0.17, 3: 0.17, 4: 0.12}
"""Chance of a booking for a player who reaches the hour."""
YELLOW_CARD_SHORT = 0.085

RETURN_BANDS = (0, 3, 5, 8, 11)
"""Upper edges of the bands of points from goals, assists and a clean sheet that set the odds of
bonus. Anything above the last edge is one more band."""

BONUS_ODDS = {
    1: (
        (0.024, 0.009, 0.007),
        (0.155, 0.180, 0.113),
        (0.155, 0.180, 0.113),
        (0.200, 0.200, 0.400),
        (0.200, 0.200, 0.400),
        (0.200, 0.200, 0.400),
    ),
    2: (
        (0.004, 0.002, 0.000),
        (0.162, 0.102, 0.023),
        (0.137, 0.101, 0.052),
        (0.176, 0.210, 0.169),
        (0.096, 0.289, 0.494),
        (0.000, 0.125, 0.750),
    ),
    3: (
        (0.009, 0.002, 0.000),
        (0.040, 0.026, 0.012),
        (0.167, 0.170, 0.167),
        (0.171, 0.301, 0.254),
        (0.094, 0.203, 0.652),
        (0.000, 0.114, 0.886),
    ),
    4: (
        (0.001, 0.000, 0.000),
        (0.008, 0.016, 0.008),
        (0.185, 0.284, 0.244),
        (0.094, 0.205, 0.632),
        (0.059, 0.176, 0.765),
        (0.000, 0.000, 1.000),
    ),
}
"""P(1, 2, 3 bonus) by position and return band, for players who reach the hour."""

BONUS_ODDS_SHORT = (
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    (0.16, 0.17, 0.05),
    (0.08, 0.22, 0.35),
    (0.10, 0.25, 0.65),
    (0.10, 0.25, 0.65),
)
"""The same for anyone on the pitch for less than an hour, all positions together."""


@dataclass(frozen=True)
class PointsRange:
    """A probability for every score, summing to 1."""

    chances: Mapping[int, float]

    @property
    def mean(self) -> float:
        return sum(points * chance for points, chance in self.chances.items())

    def at_least(self, points: int) -> float:
        return sum(chance for score, chance in self.chances.items() if score >= points)

    def quantile(self, share: float) -> int:
        """The lowest score that `share` of outcomes do not exceed."""
        total = 0.0
        for score in sorted(self.chances):
            total += self.chances[score]
            if total >= share - 1e-9:
                return score
        return max(self.chances)


def points_range(
    player: Player,
    view: GameweekView,
    priors: PositionPriors,
    *,
    injury_availability: float | None = None,
    defensive_contribution: bool = True,
) -> PointsRange:
    """The chance of every score for one player in one gameweek, over all their fixtures.

    Takes the same arguments as `points_model.expected_points`. Matches in a double gameweek are
    treated as independent.
    """
    fixtures, ban_discount = playable_fixtures(player, view)
    if not fixtures:
        return PointsRange({0: 1.0})

    stats = view.stats(player.id)
    minutes = forecast_minutes(
        stats,
        view.gameweek,
        injury_availability=injury_availability,
        days_rest=view.days_rest.get(player.id),
    )
    rates = player_rates(stats, player.element_type, priors)
    ratings = view.team_ratings

    sixty = minutes.probability_sixty
    short = max(0.0, minutes.probability_plays - sixty)
    # Split the expected minutes between the two kinds of appearance, so they still add up.
    long_minutes = short_minutes = CAMEO_MINUTES
    if sixty > 0:
        long_minutes = min(
            MATCH_MINUTES, (minutes.expected_minutes - short * CAMEO_MINUTES) / sixty
        )

    total: Distribution = {0: 1.0}
    for fixture in fixtures:
        scored, conceded = ratings.expected_goals(
            view.teams[player.id], fixture.opponent_team_id, at_home=fixture.was_home
        )
        attack = scored / ratings.league_mean if ratings.league_mean else 1.0
        match: Distribution = {0: 1.0 - sixty - short}
        for chance, played, reaches_hour in (
            (sixty, long_minutes, True),
            (short, short_minutes, False),
        ):
            if chance <= 0:
                continue
            outcome = _appearance(
                player.element_type,
                rates,
                share=played / MATCH_MINUTES,
                attack=attack,
                conceded=conceded,
                reaches_hour=reaches_hour,
                defensive_contribution=defensive_contribution,
            )
            for points, probability in outcome.items():
                match[points] = match.get(points, 0.0) + chance * probability
        total = _add(total, match)

    if ban_discount < 1:
        total = {points: chance * ban_discount for points, chance in total.items()}
        total[0] = total.get(0, 0.0) + 1 - ban_discount
    return PointsRange(total)


def _appearance(
    element_type: int,
    rates: PlayerRates,
    *,
    share: float,
    attack: float,
    conceded: float,
    reaches_hour: bool,
    defensive_contribution: bool,
) -> Distribution:
    """Scores for a player who is on the pitch for `share` of one match."""
    goals = _poisson(rates.goals * share * attack)
    assists = _poisson(rates.assists * share * attack * ASSISTS_PER_XA[element_type])
    # A clean sheet is judged on the whole match, as in the points model.
    against = _poisson(conceded if reaches_hour else conceded * share)
    bonus_odds = BONUS_ODDS[element_type] if reaches_hour else BONUS_ODDS_SHORT

    # Bonus follows from the returns, so these four are worked out together.
    joint: Distribution = {}
    for let_in, p_let_in in enumerate(against):
        clean_sheet = CLEAN_SHEET_POINTS[element_type] if reaches_hour and let_in == 0 else 0
        penalty = let_in // CONCEDED_PER_POINT if element_type in (1, 2) else 0
        for scored, p_scored in enumerate(goals):
            for assisted, p_assisted in enumerate(assists):
                chance = p_let_in * p_scored * p_assisted
                returns = (
                    scored * GOAL_POINTS[element_type] + assisted * ASSIST_POINTS + clean_sheet
                )
                odds = bonus_odds[sum(returns > edge for edge in RETURN_BANDS)]
                points = (2 if reaches_hour else 1) + returns - penalty
                for bonus, p_bonus in enumerate((1 - sum(odds), *odds)):
                    if p_bonus > 0:
                        key = points + bonus
                        joint[key] = joint.get(key, 0.0) + chance * p_bonus

    booked = YELLOW_CARD[element_type] if reaches_hour else YELLOW_CARD_SHORT
    result = _add(joint, {0: 1 - booked, -1: booked})
    if element_type == 1:
        saves: Distribution = {}
        for made, chance in enumerate(_poisson(rates.saves * share)):
            points = made // SAVES_PER_POINT
            saves[points] = saves.get(points, 0.0) + chance
        result = _add(result, saves)
    threshold = DEFENSIVE_CONTRIBUTION_THRESHOLD.get(element_type)
    if defensive_contribution and reaches_hour and threshold is not None:
        clears = poisson_at_least(threshold, rates.defensive_contribution)
        result = _add(result, {0: 1 - clears, DEFENSIVE_CONTRIBUTION_POINTS: clears})
    return result


def _poisson(mean: float) -> list[float]:
    """P(0), P(1), ... until what is left is negligible, which goes in the last entry."""
    chances = [math.exp(-mean)]
    left = 1 - chances[0]
    while left > 1e-4:
        chances.append(chances[-1] * mean / len(chances))
        left -= chances[-1]
    chances[-1] += left
    return chances


def _add(first: Distribution, second: Distribution) -> Distribution:
    """The distribution of the sum of two independent scores."""
    result: Distribution = {}
    for a, p in first.items():
        for b, q in second.items():
            result[a + b] = result.get(a + b, 0.0) + p * q
    return result
