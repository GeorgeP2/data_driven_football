"""The planner against every plan there is, on a game small enough to try them all."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from fpl_helpers import make_player
from fpl_optimiser.backtest.planner import TRANSFER_TIEBREAK, plan_transfers
from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.backtest.strength import TeamRatings
from fpl_optimiser.model import BenchWeights
from fpl_optimiser.rules import GameRules, PositionRule, TransferRules

# One keeper and three defenders, two of whom start with the keeper. Ten players to pick from.
TINY = GameRules(
    squad_size=4,
    starting_size=3,
    club_limit=2,
    budget_tenths=1000,
    positions=(
        PositionRule(1, "GKP", squad_select=1, min_play=1, max_play=1),
        PositionRule(2, "DEF", squad_select=3, min_play=2, max_play=2),
    ),
)
TRANSFERS = TransferRules(sell_on_fee=0.5, max_free_transfers=2)
BENCH = BenchWeights(first=0.4, rest=0.1, keeper=0.05)
DISCOUNT = 0.85


def _game(seed: int):
    rng = np.random.default_rng(seed)
    pool = tuple(
        make_player(
            i + 1,
            1 if i < 3 else 2,
            cost_tenths=int(rng.integers(40, 70)),
            team_id=int(rng.integers(1, 5)),
        )
        for i in range(10)
    )
    views = [
        GameweekView(
            gameweek=gw,
            pool=pool,
            lagged={},
            fixtures={p.id: () for p in pool},
            team_ratings=TeamRatings({}, {}, 1.4),
            teams={p.id: p.team_id for p in pool},
        )
        for gw in (1, 2, 3)
    ]
    points = {gw: {p.id: float(rng.uniform(0, 9)) for p in pool} for gw in (1, 2, 3)}
    return pool, views, points


def _week_value(players, points) -> float:
    keeper, *defenders = sorted(players, key=lambda p: (p.element_type, -points[p.id]))
    scores = [points[p.id] for p in defenders]
    starting = [points[keeper.id], *scores[:2]]
    return sum(starting) + max(starting) + BENCH.first * scores[2]


def _best_by_brute_force(pool, views, points, owned, funds, banked, *, wildcard) -> float:
    by_id = {p.id: p for p in pool}
    squads = []
    for ids in product([0, 1], repeat=len(pool)):
        chosen = [p for p, picked in zip(pool, ids, strict=True) if picked]
        if (
            len(chosen) == 4
            and sum(p.element_type == 1 for p in chosen) == 1
            and sum(p.cost_tenths for p in chosen) <= funds
            and all(sum(p.team_id == q.team_id for q in chosen) <= 2 for p in chosen)
        ):
            squads.append(frozenset(p.id for p in chosen))
    # Best total for every (squad held, free transfers left) after each week.
    state = {(frozenset(owned), banked): 0.0}
    for t, view in enumerate(views):
        weight = DISCOUNT**t
        value = {s: weight * _week_value([by_id[i] for i in s], points[t + 1]) for s in squads}
        after: dict = {}
        for (held, free), total in state.items():
            for squad in squads:
                moves = len(squad - held)
                if wildcard and t == 0:
                    hits, left = 0, free
                else:
                    hits, left = max(0, moves - free), min(max(0, free - moves) + 1, 2)
                score = total + value[squad] - 4 * hits - TRANSFER_TIEBREAK * moves
                after[squad, left] = max(after.get((squad, left), -np.inf), score)
        state = after
        assert view.gameweek == t + 1
    return max(state.values())


@pytest.mark.parametrize("wildcard", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_it_finds_the_best_plan_there_is(seed, wildcard):
    pool, views, points = _game(seed)
    # Start from the first four players who make a legal squad.
    keepers, defenders = pool[:3], pool[3:]
    owned = next(
        {k.id, a.id, b.id, c.id}
        for k in keepers
        for i, a in enumerate(defenders)
        for j, b in enumerate(defenders[i + 1 :], i + 1)
        for c in defenders[j + 1 :]
        if all(sum(p.team_id == q.team_id for q in (k, a, b, c)) <= 2 for p in (k, a, b, c))
    )
    costs = {p.id: p.cost_tenths for p in pool if p.id in owned}
    banked = seed % 2 + 1

    decision = plan_transfers(
        views,
        points,
        TINY,
        TRANSFERS,
        current_squad_ids=owned,
        purchase_prices=costs,
        bank_tenths=5,
        free_transfers=banked,
        wildcard=wildcard,
        bench_weights=BENCH,
        discount=DISCOUNT,
    )

    best = _best_by_brute_force(
        pool, views, points, owned, sum(costs.values()) + 5, banked, wildcard=wildcard
    )
    assert decision.horizon_value == pytest.approx(best, abs=0.02)
    assert decision.bank_tenths >= 0


def test_running_out_of_time_says_so():
    _, views, points = _game(0)
    with pytest.raises(ValueError, match="within 0 seconds"):
        plan_transfers(
            views,
            points,
            TINY,
            TRANSFERS,
            current_squad_ids={1, 4, 5, 6},
            purchase_prices=dict.fromkeys((1, 4, 5, 6), 50),
            bank_tenths=100,
            free_transfers=1,
            timeout_seconds=0,
        )
