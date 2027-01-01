"""The squad and chips the live advisor starts from, as FPL's public endpoints report them."""

from __future__ import annotations

import pytest
from fpl_optimiser import live

BOOTSTRAP = {
    "elements": [{"id": i, "now_cost": 40 + i, "cost_change_start": 0} for i in range(1, 31)]
}


def _picks(ids, bank, chip=None):
    return {
        "active_chip": chip,
        "picks": [{"element": i} for i in ids],
        "entry_history": {"bank": bank},
    }


@pytest.fixture
def serve(monkeypatch):
    """Serve one picks payload per gameweek, for an entry that has made no transfers."""

    def _serve(by_gameweek):
        urls = {
            live.ENTRY_PICKS_URL.format(team_id=1, event=gw): payload
            for gw, payload in by_gameweek.items()
        }
        base = live.ENTRY_HISTORY_URL.format(team_id=1).removesuffix("history/")
        urls[f"{base}history/"] = {"current": [{"event": 1}], "chips": []}
        urls[f"{base}transfers/"] = []
        monkeypatch.setattr(live, "_get", lambda url: urls[url])

    return _serve


def test_squad_is_last_weeks_picks(serve):
    serve({17: _picks(range(1, 16), 21), 18: _picks(range(2, 17), 5)})
    ids, bank, paid = live.fetch_squad(1, 18, BOOTSTRAP)
    assert ids == list(range(2, 17))
    assert bank == 5
    assert paid[2] == 42


def test_free_hit_squad_is_handed_back(serve):
    """Squad, bank and prices must all come from before the free hit, not from the loan."""
    serve({17: _picks(range(1, 16), 21), 18: _picks(range(16, 31), 5, "freehit")})
    ids, bank, paid = live.fetch_squad(1, 18, BOOTSTRAP)
    assert ids == list(range(1, 16))
    assert bank == 21
    assert set(paid) == set(range(1, 16))


def test_wildcard_squad_is_kept(serve):
    serve({17: _picks(range(1, 16), 21), 18: _picks(range(16, 31), 5, "wildcard")})
    ids, bank, _ = live.fetch_squad(1, 18, BOOTSTRAP)
    assert ids == list(range(16, 31))
    assert bank == 5


def test_chips_played_stops_before_the_planned_gameweek(monkeypatch):
    chips = [{"name": "bboost", "event": 16}, {"name": "freehit", "event": 18}]
    monkeypatch.setattr(live, "_get", lambda url: {"chips": chips})
    assert live.chips_played(1, 19) == [("bboost", 16), ("freehit", 18)]
    assert live.chips_played(1, 18) == [("bboost", 16)]
