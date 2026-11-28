"""The gameweek simulation: faithful to the points model on average, and to FPL's rules per draw."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace

import numpy as np
import pytest
from fpl_helpers import lagged, make_player
from fpl_optimiser.backtest.history import Fixture
from fpl_optimiser.backtest.points_model import build_priors, expected_points
from fpl_optimiser.backtest.season import GameweekView
from fpl_optimiser.backtest.strength import TeamRatings
from fpl_optimiser.leagues.sim_backtest import HeadToHead, summarise_head_to_head
from fpl_optimiser.leagues.simulate import (
    MatchScores,
    manager_score,
    player_params,
    pre_deadline_flags,
    rank_distribution,
    simulate_gameweek,
    simulate_player,
)

GW = 9
N = 40_000
GK, DEF, MID, FWD = 1, 2, 3, 4


def _stats(player_id, *, minutes=90, xg=0.0, xa=0.0, bps=0, saves=0, dc=0, matches=8):
    return replace(
        lagged(player_id, minutes=(minutes,) * matches, points=(2,) * matches),
        expected_goals=(xg,) * matches,
        expected_assists=(xa,) * matches,
        bps=(bps,) * matches,
        saves=(saves,) * matches,
        defensive_contribution=(dc,) * matches,
    )


def _view(players, stats, *, ratings=None, injuries=None):
    """Team 1 at home to team 2; every player listed plays in that match."""

    def fixture(team):
        return Fixture(
            opponent_team_id=2 if team == 1 else 1, was_home=team == 1, goals_for=0, goals_against=0
        )

    return GameweekView(
        gameweek=GW,
        pool=tuple(players),
        lagged={s.player_id: s for s in stats},
        fixtures={p.id: (fixture(p.team_id),) for p in players},
        team_ratings=ratings or TeamRatings({1: 1.8, 2: 1.1}, {1: 0.9, 2: 1.6}, 1.4),
        teams={p.id: p.team_id for p in players},
        injury_availability=injuries or {},
    )


def _sim(view, ids, seed=1):
    rng = np.random.default_rng(seed)
    priors = build_priors(view)
    matches = MatchScores(view, N, rng)
    return {i: simulate_player(player_params(view, priors, i), matches, N, rng) for i in ids}


class TestPlayerDraws:
    @pytest.mark.parametrize(
        ("element_type", "kwargs"),
        [
            (GK, {"saves": 3, "bps": 20}),
            (DEF, {"xg": 0.08, "xa": 0.1, "bps": 22, "dc": 9}),
            (MID, {"minutes": 70, "xg": 0.35, "xa": 0.25, "bps": 18, "dc": 6}),
            (FWD, {"minutes": 85, "xg": 0.6, "xa": 0.12, "bps": 25}),
        ],
    )
    def test_the_mean_matches_the_points_model(self, element_type, kwargs) -> None:
        player = make_player(1, element_type)
        view = _view([player], [_stats(1, **kwargs)])
        model = expected_points(player, view, build_priors(view))
        simulated = _sim(view, [1])[1][0].mean()
        # Flooring (saves / 3, conceded / 2) costs a little against the model's continuous terms.
        assert simulated == pytest.approx(model, abs=0.25)

    def test_a_nailed_blank_still_collects_both_appearance_points(self) -> None:
        """Booleans summed in numpy are OR, not +: the 60-minute point once went missing."""
        player = make_player(1, FWD)
        view = _view([player], [_stats(1)], ratings=TeamRatings({1: 1e-9}, {1: 1e-9}, 1.4))
        points, played = _sim(view, [1])[1]
        full = points[played & (points >= 2)]
        assert full.size and (full == 2).all()

    def test_a_player_ruled_out_never_plays(self) -> None:
        player = make_player(1, MID)
        view = _view([player], [_stats(1, xg=0.5)], injuries={1: 0.0})
        points, played = _sim(view, [1])[1]
        assert not played.any() and not points.any()

    def test_teammates_keep_clean_sheets_together(self) -> None:
        defenders = [make_player(1, DEF), make_player(2, DEF)]
        view = _view(defenders, [_stats(1), _stats(2)])
        sims = _sim(view, [1, 2])
        clean = [p >= 6 for p, _ in (sims[1], sims[2])]  # 2 appearance + 4 clean sheet
        assert np.corrcoef(clean[0], clean[1])[0, 1] > 0.6

    def test_opponents_are_negatively_linked(self) -> None:
        striker, keeper = make_player(1, FWD, team_id=1), make_player(2, GK, team_id=2)
        view = _view([striker, keeper], [_stats(1, xg=0.7), _stats(2, saves=3)])
        sims = _sim(view, [1, 2])
        assert np.corrcoef(sims[1][0], sims[2][0])[0, 1] < -0.1


def _pick(element, position, captain=False, vice=False):
    return {
        "element": element,
        "position": position,
        "is_captain": captain,
        "is_vice_captain": vice,
    }


def _squad(chip=None, hit=0):
    """GK 1, DEF 2-6, MID 7-11, FWD 12-14, GK 15. XI 1,2,3,4,7,8,9,10,11,12,13 (3-5-2)."""
    order = [1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 15, 5, 14, 6]
    picks = [_pick(e, i + 1, captain=e == 12, vice=e == 7) for i, e in enumerate(order)]
    return {"picks": picks, "active_chip": chip, "entry_history": {"event_transfers_cost": hit}}


TYPES = {
    1: GK,
    15: GK,
    **dict.fromkeys(range(2, 7), DEF),
    **dict.fromkeys(range(7, 12), MID),
    12: FWD,
    13: FWD,
    14: FWD,
}


def _fixed(points, absent=()):
    """One simulation: each player scores `points[e]` (default 2) unless absent."""
    return {
        e: (
            np.array([0.0 if e in absent else float(points.get(e, 2))]),
            np.array([e not in absent]),
        )
        for e in TYPES
    }


class TestManagerScore:
    def test_the_captain_counts_twice(self) -> None:
        score = manager_score(_squad(), _fixed({12: 10}), TYPES, 1)
        assert score[0] == 10 * 2 + 2 * 10  # captain twice, ten others on 2

    def test_the_vice_takes_the_armband_when_the_captain_does_not_play(self) -> None:
        score = manager_score(_squad(), _fixed({7: 5}, absent={12}), TYPES, 1)
        # 12 out, first bench outfielder (5, DEF) comes in for 2; vice 7 doubled.
        assert score[0] == 5 * 2 + 2 * 9 + 2

    def test_triple_captain_and_hits(self) -> None:
        score = manager_score(_squad(chip="3xc", hit=4), _fixed({12: 10}), TYPES, 1)
        assert score[0] == 10 * 3 + 2 * 10 - 4

    def test_bench_boost_counts_all_fifteen(self) -> None:
        score = manager_score(_squad(chip="bboost"), _fixed({12: 10}), TYPES, 1)
        assert score[0] == 10 * 2 + 2 * 14

    def test_only_the_reserve_keeper_replaces_the_keeper(self) -> None:
        score = manager_score(_squad(), _fixed({15: 7, 5: 3}, absent={1}), TYPES, 1)
        assert score[0] == 7 + 2 * 9 + 2 * 2  # keeper 15 on 7; captain 12 doubled; DEF 5 unused

    def test_an_auto_sub_never_breaks_the_three_defender_floor(self) -> None:
        # XI has exactly three defenders (2, 3, 4). Bench order: 5 (DEF), 14 (FWD), 6 (DEF).
        # With 2 and 3 out, 5 replaces one; 14 cannot replace the other (would leave two
        # defenders), so 6 does.
        sims = _fixed({5: 1, 6: 1, 14: 9}, absent={2, 3})
        score = manager_score(_squad(), sims, TYPES, 1)
        assert score[0] == 2 * 9 + 2 + 1 + 1  # nine starters on 2, captain 12 again, DEFs 5 and 6


class TestGameweekAndStandings:
    def test_owners_of_the_same_squad_get_the_same_draws(self) -> None:
        players = [make_player(e, TYPES[e], team_id=1 if e % 2 else 2) for e in TYPES]
        view = _view(players, [_stats(e, xg=0.2) for e in TYPES])
        scores = simulate_gameweek(view, {10: _squad(), 20: _squad(hit=4)}, n=2_000)
        assert np.array_equal(scores[10] - 4, scores[20])

    def test_rank_probabilities_and_an_uncatchable_leader(self) -> None:
        rng = np.random.default_rng(0)
        scores = rng.normal(50, 12, size=(3, 5_000))
        places = rank_distribution(np.array([500.0, 410.0, 400.0]), scores)
        assert places.sum(axis=1) == pytest.approx(1.0)
        assert places[0, 0] == 1.0
        assert 0.5 < places[1, 1] < 1.0  # 10 clear of third, catchable

    def test_widening_gaps_leaves_means_and_moves_the_odds(self) -> None:
        scores = np.array([[60.0, 40.0], [50.0, 50.0]])  # manager 0 wins one sim, loses one
        totals = np.array([0.0, 5.0])
        assert rank_distribution(totals, scores, widen=1.0)[0, 0] == 0.5
        # Widened, manager 0's 60 beats 55 by more; the 40 vs 55 loss stays a loss.
        assert rank_distribution(totals, scores, widen=2.0)[0, 0] == 0.5
        assert rank_distribution(totals, scores, widen=0.0)[0, 0] == 0.0  # means only: 50 vs 55


class TestPreDeadlineFlags:
    def test_the_latest_snapshot_before_the_deadline_wins(self, tmp_path) -> None:
        def snap(stamp, chance):
            elements = [{"id": 7, "chance_of_playing_next_round": chance, "status": "d"}]
            with gzip.open(tmp_path / f"bootstrap_gw12_2026-27_{stamp}.json.gz", "wt") as fh:
                json.dump({"elements": elements}, fh)

        snap("20261127T100000Z", 25)
        snap("20261127T150000Z", 75)
        snap("20261127T190000Z", 0)  # after the deadline
        payload = {"events": [{"id": 12, "deadline_time": "2026-11-27T18:30:00Z"}]}
        assert pre_deadline_flags(payload, 12, tmp_path) == {7: 0.75}
        assert pre_deadline_flags(payload, 12, tmp_path / "missing") is None


def test_head_to_head_summary_against_a_coin() -> None:
    pairs = [
        HeadToHead(1, 2, p_beat=0.5, gap_mean=0.0, gap_sd=10.0, gap_actual=10.0),
        HeadToHead(1, 3, p_beat=0.5, gap_mean=0.0, gap_sd=10.0, gap_actual=-10.0),
    ]
    s = summarise_head_to_head(pairs)
    assert s["brier"] == s["brier_coin"] == 0.25
    assert s["gap_spread_ratio"] == pytest.approx(1.0)
