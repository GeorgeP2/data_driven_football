"""Plan transfers over several gameweeks at once, not just the next one.

The one-week planner has a specific, expensive failure: it panics at blank gameweeks. When half
your squad has no fixture it sees a wall of zeroes, takes four transfers to chase players who do
play, pays a 16-point hit, and churns straight back the following week. Across the run-in of
2025-26 that cost 48 points in hits alone.

The fix is to look further ahead. This plans over a rolling horizon — solve for the next H
gameweeks together, but only *execute* the first one, then re-plan next week with fresh
information. That is a standard receding-horizon controller, and it changes the character of the
decisions: a player who blanks this week but has a double next week is worth keeping, and the
planner can now see that.

Two approximations, both deliberate and both conservative:

- **Prices are held fixed across the horizon.** Predicting price rises is a separate forecasting
  problem, and getting it wrong is worse than ignoring it.
- **Future gameweeks are discounted.** A point three weeks out is worth less than a point now,
  because the forecast decays and the plan will be revised anyway. Without this the planner
  over-commits to distant fixtures it will never actually play.

The plan is a mixed-integer linear program solved by HiGHS, which proves the best five-week plan in
a few seconds. An earlier version used CP-SAT, which hit its 30-second limit unproven most weeks.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.backtest.transfers import PlannedGameweek, TransferDecision
from fpl_optimiser.model import (
    DEFAULT_BENCH_WEIGHTS,
    DEFAULT_SOLVER_TIMEOUT_SECONDS,
    GOALKEEPER,
    BenchWeights,
    arrange_squad,
)
from fpl_optimiser.players import Player
from fpl_optimiser.rules import GameRules, TransferRules

logger = logging.getLogger(__name__)

DEFAULT_HORIZON = 5
"""Gameweeks to plan over. Long enough to see past a blank and to bank a transfer for a double;
short enough that the forecast is still worth something at the far end."""

DEFAULT_DISCOUNT = 0.85
"""How much a point next gameweek is worth relative to this one. Compounds across the horizon,
so week 5 counts for about half of week 1."""

CANDIDATES_PER_POSITION = 40
"""The pool is ~840 players and the model is solving 15 x H binary decisions over it. Restricting
each position to its most promising candidates (by best expected points anywhere in the horizon),
plus everyone currently owned, keeps the solve fast without meaningfully changing the answer —
the 41st-best midfielder was never going into the squad."""

DEFENSIVE_POSITIONS = (GOALKEEPER, "DEF")
"""The positions that share a clean sheet, and so score or blank together."""

TRANSFER_TIEBREAK = 0.01
"""Points docked per transfer, to break ties toward holding rather than churning."""

OPTIMALITY_GAP = 1e-4
"""Stop once the plan is proven within this share of the best possible: about 0.02 points."""

_TIMED_OUT = 1
"""scipy's `milp` status for running out of time."""


def _shortlist(
    views: Sequence[GameweekView],
    points: dict[int, dict[int, float]],
    rules: GameRules,
    owned: set[int],
) -> list[Player]:
    """Everyone worth considering: the best candidates per position, plus the current squad.

    The squad must always be in the pool — you cannot plan around players you are not allowed to
    keep — and dropping the no-hopers is what makes a 5-gameweek solve tractable.
    """
    by_id = {p.id: p for p in views[0].pool}  # only players who can be bought today
    best: dict[int, float] = {}
    for player_id in by_id:
        best[player_id] = max(points[view.gameweek].get(player_id, 0.0) for view in views)

    shortlisted: set[int] = set(owned)
    for rule in rules.positions:
        candidates = sorted(
            (p for p in by_id.values() if p.element_type == rule.element_type),
            key=lambda p: (-best[p.id], p.id),
        )
        shortlisted.update(p.id for p in candidates[:CANDIDATES_PER_POSITION])

    return [by_id[i] for i in sorted(shortlisted) if i in by_id]


class _Program:
    """Collects the linear constraints of one plan, then hands them to HiGHS."""

    def __init__(self, variables: int) -> None:
        self.gain = np.zeros(variables)
        self.upper = np.ones(variables)
        self.integral = np.zeros(variables)
        self._rows: list[np.ndarray] = []
        self._columns: list[np.ndarray] = []
        self._values: list[np.ndarray] = []
        self._low: list[float] = []
        self._high: list[float] = []

    def add(self, terms: Sequence[tuple[np.ndarray, Any]], low: float, high: float) -> None:
        """One constraint: `low <= sum(value * variable) <= high`."""
        for columns, values in terms:
            self._rows.append(np.full(len(columns), len(self._low)))
            self._columns.append(columns)
            self._values.append(np.broadcast_to(np.asarray(values, dtype=float), len(columns)))
        self._low.append(low)
        self._high.append(high)

    def add_each(self, terms: Sequence[tuple[np.ndarray, float]], low: Any, high: Any) -> None:
        """The same constraint once per player, lining the terms up element by element."""
        count = len(terms[0][0])
        for columns, value in terms:
            self._rows.append(len(self._low) + np.arange(count))
            self._columns.append(columns)
            self._values.append(np.full(count, float(value)))
        self._low.extend(np.broadcast_to(low, count))
        self._high.extend(np.broadcast_to(high, count))

    def maximise(self, timeout_seconds: float) -> Any:
        matrix = csr_matrix(
            (
                np.concatenate(self._values),
                (np.concatenate(self._rows), np.concatenate(self._columns)),
            ),
            shape=(len(self._low), len(self.gain)),
        )
        return milp(
            -self.gain,
            constraints=LinearConstraint(matrix, self._low, self._high),
            bounds=Bounds(0, self.upper),
            integrality=self.integral,
            options={"time_limit": timeout_seconds, "mip_rel_gap": OPTIMALITY_GAP},
        )


def _cap_defence_per_club(
    program: _Program,
    pool: Sequence[Player],
    squad: np.ndarray,
    spare: np.ndarray,
    cap: int,
    owned: set[int],
) -> None:
    """Hold at most `cap` goalkeepers and defenders from any one club in this week of the plan.

    A club the manager already holds more than `cap` from is treated differently, because a hard
    limit there would force a sale, and usually a hit, the week the option is switched on. For
    that club the plan may either get down to the cap or buy nobody new into that defence: the
    stack can be kept or run down, never topped up.

    Args:
        squad: This week's squad variables, in pool order.
        spare: One spare yes/no variable per club, "is this defence within the cap?".
    """
    for within_cap, team_id in zip(spare, sorted({p.team_id for p in pool}), strict=True):
        defence = [
            i
            for i, p in enumerate(pool)
            if p.team_id == team_id and p.position in DEFENSIVE_POSITIONS
        ]
        held = squad[defence]
        size = len(defence)
        if sum(1 for i in defence if pool[i].id in owned) <= cap:
            program.add([(held, 1)], 0, cap)
            continue
        newcomers = squad[[i for i in defence if pool[i].id not in owned]]
        switch = np.array([within_cap])
        program.integral[switch] = 1
        program.add([(held, 1), (switch, size)], -np.inf, cap + size)
        program.add([(newcomers, 1), (switch, -size)], -np.inf, 0)


def plan_transfers(
    views: Sequence[GameweekView],
    points_by_gameweek: dict[int, dict[int, float]],
    rules: GameRules,
    transfer_rules: TransferRules,
    *,
    current_squad_ids: set[int],
    purchase_prices: dict[int, int],
    bank_tenths: int,
    free_transfers: int,
    wildcard: bool = False,
    defence_club_cap: int | None = None,
    bench_weights: BenchWeights = DEFAULT_BENCH_WEIGHTS,
    discount: float = DEFAULT_DISCOUNT,
    timeout_seconds: float = DEFAULT_SOLVER_TIMEOUT_SECONDS,
) -> TransferDecision:
    """Solve the horizon, return only the first gameweek's decision.

    Args:
        views: This gameweek's view first, then the next few. Prices come from the first.
        points_by_gameweek: Expected points per player, per gameweek in the horizon.
        current_squad_ids: The 15 you own going in.
        free_transfers: Free transfers available *now*.
        wildcard: Play a wildcard in the first gameweek of the horizon — that week's transfers
            are unlimited and free, and the banked allowance is *frozen* across it (FPL neither
            drains it nor adds the usual one). Passing a large
            `free_transfers` instead is not the same: it spends the bank as well.
        defence_club_cap: The most goalkeepers and defenders to hold from one club. None, the
            default, leaves only the game's own per-club limit. A defence shares its clean
            sheet, so three from one club score or blank together; capping at two trades almost
            no forecast points for steadier weeks. Replayed over 2024-25 and 2025-26 the capped
            planner forecast 14 fewer and 6 more points and scored 6 fewer and 52 more, neither
            distinguishable from noise, with slightly better worst weeks. A squad already over
            the cap is not forced to sell: see `_cap_defence_per_club`.

    Raises:
        ValueError: if the current squad is not a legal starting point, or the cap is below one.
    """
    if not views:
        raise ValueError("Cannot plan over an empty horizon")
    if defence_club_cap is not None and defence_club_cap < 1:
        raise ValueError(f"defence_club_cap must be at least 1, got {defence_club_cap}")
    if len(current_squad_ids) != rules.squad_size:
        raise ValueError(
            f"The current squad must hold {rules.squad_size} players, got {len(current_squad_ids)}"
        )

    now = views[0]
    pool = _shortlist(views, points_by_gameweek, rules, current_squad_ids)
    by_id = {p.id: p for p in pool}

    missing = current_squad_ids - by_id.keys()
    if missing:
        ids = ", ".join(str(i) for i in sorted(missing))
        raise ValueError(f"Owned players are absent from the pool: {ids}")

    # Prices are this gameweek's, held fixed across the horizon. A player you own effectively
    # costs their selling price: keeping them means declining to bank that money.
    sell_prices = {
        player_id: transfer_rules.selling_price(
            purchase_prices[player_id], by_id[player_id].cost_tenths
        )
        for player_id in current_squad_ids
    }
    prices = {p.id: sell_prices[p.id] if p.id in current_squad_ids else p.cost_tenths for p in pool}
    funds = bank_tenths + sum(sell_prices.values())

    price = np.array([prices[p.id] for p in pool], dtype=float)
    held = np.array([p.id in current_squad_ids for p in pool], dtype=float)
    keeper = np.array([p.position == GOALKEEPER for p in pool])
    element_type = np.array([p.element_type for p in pool])
    team = np.array([p.team_id for p in pool])
    teams = np.unique(team)
    bench_weight = np.where(keeper, bench_weights.keeper, bench_weights.rest)

    # Each week has six variables per player, then the hits taken, the free transfers left for
    # next week, and one spare per club for the defence cap. Only "in the squad" and "in the XI"
    # need to be declared whole: given those, the best values of the rest are whole anyway.
    size = len(pool)
    width = 6 * size + 2 + len(teams)
    program = _Program(width * len(views))

    def week_columns(t: int) -> list[np.ndarray]:
        return [t * width + block * size + np.arange(size) for block in range(6)]

    for t, view in enumerate(views):
        squad, xi, captain, first_sub, bought, sold = week_columns(t)
        hits = np.array([t * width + 6 * size])
        carried = hits + 1

        points = discount**t * np.array(
            [points_by_gameweek[view.gameweek].get(p.id, 0.0) for p in pool]
        )
        program.integral[squad] = program.integral[xi] = 1
        program.gain[squad] = points * bench_weight
        program.gain[xi] = points * (1 - bench_weight)
        program.gain[captain] = points
        # The bench is not four equal places: the first substitute comes on in about half of all
        # gameweeks, the reserve keeper almost never. One outfielder is "first on the bench", and
        # the solver promotes its best.
        program.gain[first_sub] = points * (bench_weights.first - bench_weights.rest)
        program.upper[first_sub] = ~keeper
        program.gain[bought] = -TRANSFER_TIEBREAK

        # Squad evolution: you hold a player this week if you held them last week and did not
        # sell, or you bought them. In the first week "last week" is the squad you actually own.
        if t == 0:
            program.add_each([(squad, 1), (bought, -1), (sold, 1)], held, held)
        else:
            last_week = week_columns(t - 1)[0]
            program.add_each([(squad, 1), (last_week, -1), (bought, -1), (sold, 1)], 0, 0)
        program.add_each([(xi, 1), (first_sub, 1), (squad, -1)], -np.inf, 0)
        program.add_each([(captain, 1), (xi, -1)], -np.inf, 0)

        program.add([(squad, 1)], rules.squad_size, rules.squad_size)
        program.add([(xi, 1)], rules.starting_size, rules.starting_size)
        program.add([(captain, 1)], 1, 1)
        program.add([(first_sub, 1)], 0, 1)
        program.add([(squad, price)], 0, funds)
        for rule in rules.positions:
            of_position = element_type == rule.element_type
            program.add([(squad[of_position], 1)], rule.squad_select, rule.squad_select)
            program.add([(xi[of_position], 1)], rule.min_play, rule.max_play)
        for team_id in teams:
            program.add([(squad[team == team_id], 1)], 0, rules.club_limit)
        if defence_club_cap is not None:
            spare = t * width + 6 * size + 2 + np.arange(len(teams))
            _cap_defence_per_club(program, pool, squad, spare, defence_club_cap, current_squad_ids)

        # Free-transfer accounting. You earn one a week and may bank up to the cap; anything
        # beyond what you have banked costs 4 points. Modelling the *banking* is the whole reason
        # a horizon helps: the planner can skip a week to afford two moves the next.
        program.gain[hits] = -transfer_rules.hit_cost_points
        program.upper[hits] = rules.squad_size
        program.upper[carried] = transfer_rules.max_free_transfers
        # `available` is a fixed number in the first week and last week's `carried` after that.
        available = [] if t == 0 else [(carried - width, -1)]
        opening = free_transfers if t == 0 else 0
        if wildcard and t == 0:
            # Unlimited and free: no hit however many moves, and the allowance is frozen — it
            # neither drains nor earns its weekly one, which is the same rule the live
            # free-transfer count is derived under.
            program.upper[hits] = 0
            program.add([(carried, 1)], 0, opening)
        else:
            program.add([(bought, 1), (hits, -1), *available], -np.inf, opening)
            program.add([(carried, 1), (bought, 1), (hits, -1), *available], -np.inf, opening + 1)

    result = program.maximise(timeout_seconds)
    if result.x is None:
        if result.status == _TIMED_OUT:
            raise ValueError(
                f"No plan found within {timeout_seconds:g} seconds. "
                f"Allow longer or plan fewer weeks."
            )
        raise ValueError(
            f"No legal plan exists from the current squad with £{funds / 10:.1f}m of funds. "
            f"Suspect the selling-price or bank arithmetic."
        )

    # Only the first gameweek is executed — the rest of the plan is re-solved next week with
    # better information. That is the point of a rolling horizon. The later weeks are still
    # read back, as the record of why this week's moves were made.
    #
    # Hits are counted here rather than read back: paying for a move this week or for the one it
    # displaces next week costs the same, and the solver may book it in either.
    plan = []
    before = current_squad_ids
    banked = free_transfers
    for t, view in enumerate(views):
        after = {p.id for p, x in zip(pool, result.x[week_columns(t)[0]], strict=True) if x > 0.5}
        moves = len(after - before)
        free_week = wildcard and t == 0
        plan.append(
            PlannedGameweek(
                gameweek=view.gameweek,
                transfers_in=tuple(p for p in pool if p.id in after - before),
                transfers_out=tuple(p for p in pool if p.id in before - after),
                hits=0 if free_week else max(0, moves - banked),
            )
        )
        if not free_week:
            banked = min(max(0, banked - moves) + 1, transfer_rules.max_free_transfers)
        before = after

    now_points = points_by_gameweek[now.gameweek]
    in_squad, in_xi = (result.x[columns] > 0.5 for columns in week_columns(0)[:2])
    chosen = [p for p, picked in zip(pool, in_squad, strict=True) if picked]
    squad_now = arrange_squad(
        chosen,
        {p.id for p, picked in zip(pool, in_xi, strict=True) if picked},
        {p.id: now_points.get(p.id, 0.0) for p in chosen},
    )
    return TransferDecision(
        squad=squad_now,
        transfers_in=plan[0].transfers_in,
        transfers_out=plan[0].transfers_out,
        hits=plan[0].hits,
        bank_tenths=funds - sum(prices[p.id] for p in chosen),
        horizon_value=-float(result.fun),
        plan=tuple(plan),
    )
