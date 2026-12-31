from pathlib import Path

from fpl_optimiser.frontier.build import build_data, build_hist, render, run_date


def _row(pid, name, gw, xp, depth, availability=1.0):
    return {
        "id": pid,
        "name": name,
        "position": "FWD",
        "team": "LEE",
        "gameweek": gw,
        "xp": xp,
        "horizon_depth": depth,
        "availability": availability,
    }


POOL = {
    "season": "2026-27",
    "known_through_gameweek": 2,
    "rows": [
        _row(1, "Owned", 3, 1.0, 0),
        _row(1, "Owned", 4, 1.0, 1),
        _row(2, "Good", 3, 3.0, 0, availability=0.75),
        _row(2, "Good", 4, 3.0, 1, availability=0.75),
        _row(3, "Poor", 3, 1.0, 0),
        _row(3, "Poor", 4, 1.0, 1),
        _row(4, "Planned", 3, 0.5, 0),
        _row(4, "Planned", 4, 0.5, 1),
    ],
}
BOOTSTRAP = {
    "elements": [{"id": i, "now_cost": 50 + i} for i in range(1, 5)],
    "teams": [{"id": 1, "short_name": "LEE"}, {"id": 2, "short_name": "AVL"}],
}
OWNED = {1}
BANK_TENTHS = 33
PLAN = {"weeks": [{"gameweek": 4, "transfers": [{"out": "Owned", "in": "Planned"}]}]}
LIVE = {1: {1: 2, 2: 6}, 2: {1: 5}}
FIXTURES = {3: [{"team_h": 2, "team_a": 1}], 4: []}


def test_build_data_keeps_owned_planned_and_likely_players():
    data = build_data(POOL, BOOTSTRAP, OWNED, BANK_TENTHS, PLAN, LIVE, FIXTURES)
    by_id = {p["id"]: p for p in data["players"]}
    assert sorted(by_id) == [1, 2, 4]  # Poor is under 5 xP, not owned and not planned
    assert data["weeks"] == [3, 4]
    assert data["bank"] == 3.3
    assert by_id[1]["o"] == 1 and by_id[1]["h"] == [2, 5] and by_id[1]["tp"] == 7
    assert by_id[2]["a"] == 0.75 and by_id[2]["c"] == 5.2 and by_id[2]["h"] == [6, 0]
    assert data["fix"]["LEE"] == ["AVL (A)", "no game"]
    assert data["plan"] == [{"gw": 4, "out": "Owned", "in": "Planned"}]


def test_build_hist_uses_each_weeks_own_forecast():
    logs = {2: {"rows": [_row(1, "Owned", 2, 4.0, 0), _row(1, "Owned", 3, 9.0, 1)]}}
    hist = build_hist(logs, LIVE)
    assert hist == {"H": {"2": [[1, 4.0, 5]]}, "N": {"1": ["Owned", 3, "LEE"]}}


def test_render_fills_every_placeholder_and_escapes_script_ends():
    template = (Path(__file__).parents[1] / "src/fpl_optimiser/frontier/template.html").read_text(
        encoding="utf-8"
    )
    data = build_data(POOL, BOOTSTRAP, OWNED, BANK_TENTHS, PLAN, LIVE, FIXTURES)
    data["players"][0]["n"] = "</script>"
    hist = build_hist({2: {"rows": [_row(1, "Owned", 2, 4.0, 0)]}}, LIVE)
    page = render(template, data, hist, POOL, "22 Dec")
    assert "__" not in page.split("<script>")[0]
    for placeholder in ("__DATA__", "__HIST__", "__RUN__", "__WEEKS__", "__KNOWN__"):
        assert placeholder not in page
    assert "<\\/script>" in page
    assert "model forecast for GW3\u20134 \u00b7 run 22 Dec, after GW2" in page


def test_run_date_reads_the_snapshot_stamp():
    assert run_date(Path("bootstrap_gw17_2026-27_20261222T131211Z.json.gz")) == "22 Dec"
