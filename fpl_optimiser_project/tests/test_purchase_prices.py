"""What the advisor believes you paid for each player, rebuilt from public endpoints.

It used to price every sale at market value, which drops the sell-on fee. That is a few tenths
for one transfer and decisive for a rebuild: at GW18 2026-27 it offered a free hit squad that
was £1.0m over budget.
"""

from __future__ import annotations

from typing import Any

import pytest
from fpl_optimiser import live

BOOTSTRAP = {
    "elements": [
        {"id": 1, "web_name": "Keeper", "now_cost": 62, "cost_change_start": 2},
        {"id": 2, "web_name": "Bought", "now_cost": 58, "cost_change_start": 13},
        {"id": 3, "web_name": "Blank", "now_cost": 45, "cost_change_start": 0},
    ]
}


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    """Serve canned history, transfers and per-player histories by URL."""

    def _serve(
        *,
        started: int = 1,
        transfers: list[dict[str, Any]] | None = None,
        chips: list[dict[str, Any]] | None = None,
        player_history: dict[int, list[dict[str, Any]]] | None = None,
    ) -> None:
        pages: dict[str, Any] = {
            live.ENTRY_HISTORY_URL.format(team_id=7): {
                "current": [{"event": gw} for gw in range(started, 18)],
                "chips": chips or [],
            },
            live.ENTRY_TRANSFERS_URL.format(team_id=7): transfers or [],
        }
        for player_id, rows in (player_history or {}).items():
            pages[live.ELEMENT_SUMMARY_URL.format(id=player_id)] = {"history": rows}
        monkeypatch.setattr(live, "_get", lambda url, *args, **kwargs: pages[url])

    return _serve


def _transfer(event: int, player_in: int, cost: int, time: str) -> dict[str, Any]:
    return {"event": event, "element_in": player_in, "element_in_cost": cost, "time": time}


def test_a_player_held_since_gw1_cost_his_season_start_price(api) -> None:
    api()

    assert live.purchase_prices_for(7, [1], BOOTSTRAP) == {1: 60}


def test_a_player_bought_by_transfer_cost_the_latest_purchase(api) -> None:
    # Bought at 4.8, sold, bought back at 5.1: the fee is charged on the rise since 5.1.
    api(
        transfers=[
            _transfer(4, 2, 48, "2026-09-12T10:00:00Z"),
            _transfer(11, 2, 51, "2026-11-07T10:00:00Z"),
        ]
    )

    assert live.purchase_prices_for(7, [2], BOOTSTRAP) == {2: 51}


def test_transfers_in_a_free_hit_week_are_ignored(api) -> None:
    # The squad reverts after a free hit, so a player it borrowed back keeps his old price.
    api(
        transfers=[
            _transfer(4, 2, 48, "2026-09-12T10:00:00Z"),
            _transfer(18, 2, 58, "2026-12-29T10:00:00Z"),
        ],
        chips=[{"name": "freehit", "event": 18}],
    )

    assert live.purchase_prices_for(7, [2], BOOTSTRAP) == {2: 48}


def test_a_late_entry_reads_the_price_in_its_first_gameweek(api) -> None:
    api(started=5, player_history={1: [{"round": 4, "value": 59}, {"round": 5, "value": 61}]})

    assert live.purchase_prices_for(7, [1], BOOTSTRAP) == {1: 61}


def test_a_late_entry_with_no_price_on_record_falls_back_to_market(api) -> None:
    api(started=5, player_history={3: [{"round": 6, "value": 45}]})

    assert live.purchase_prices_for(7, [3], BOOTSTRAP) == {3: 45}
