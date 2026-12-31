"""Build the Frontier Diagnostic page from an advisor run logged with --log-forecast.

    PYTHONPATH=src python -m fpl_optimiser.frontier.build --team-id <your-entry-id> --gameweek 17

The page plots price against expected points over the run's horizon, per position, marks the
Pareto frontier, measures the squad against it, and compares past logged forecasts with what
happened. It reads the run's pool log, plan and bootstrap snapshot, and fetches the squad, the
points scored so far and the fixtures from the FPL API. Writes outputs/frontier/index.html.
"""

import argparse
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from fpl_optimiser.live import fetch_squad

HERE = Path(__file__).resolve().parent
API = "https://fantasy.premierleague.com/api/"
FORECAST_LOG_DIR = Path("outputs/forecast_log")
RECORDS_DIR = Path("records")
SNAPSHOT_DIR = Path("outputs/snapshots")
OUT = Path("outputs/frontier/index.html")
HIST_FROM = 10  # first gameweek logged by the current model
# Players forecast less than this over the horizon are left off, unless owned or planned.
MIN_XP = 5.0
POSITIONS = {"GKP": 0, "DEF": 1, "MID": 2, "FWD": 3}


def fetch(path: str) -> Any:
    request = Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise SystemExit(f"No {pattern} in {directory}; run cli_advise with --log-forecast first.")
    return matches[-1]


def build_data(
    pool: dict[str, Any],
    bootstrap: dict[str, Any],
    owned: set[int],
    bank_tenths: int,
    plan: dict[str, Any],
    live: dict[int, dict[int, int]],
    fixtures: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """The page's DATA: horizon forecasts, prices, squad, bank, fixtures and planned moves."""
    weeks = sorted({row["gameweek"] for row in pool["rows"]})
    cost = {p["id"]: p["now_cost"] / 10 for p in bootstrap["elements"]}
    short = {t["id"]: t["short_name"] for t in bootstrap["teams"]}
    xp: dict[int, list[float]] = defaultdict(lambda: [0.0] * len(weeks))
    info = {}
    for row in pool["rows"]:
        xp[row["id"]][weeks.index(row["gameweek"])] = row["xp"]
        if row["horizon_depth"] == 0:
            info[row["id"]] = row
    moves = [
        {"gw": week["gameweek"], "out": t["out"], "in": t["in"]}
        for week in plan["weeks"]
        for t in week["transfers"]
    ]
    planned = {m["in"] for m in moves}
    played = sorted(live)
    players = []
    for pid in sorted(xp):
        row, x = info[pid], xp[pid]
        if sum(x) < MIN_XP and pid not in owned and row["name"] not in planned:
            continue
        player: dict[str, Any] = {
            "id": pid,
            "n": row["name"],
            "p": row["position"],
            "t": row["team"],
            "c": cost[pid],
            "x": [round(v, 2) for v in x],
        }
        if row["availability"] < 1:
            player["a"] = round(row["availability"], 3)
        if pid in owned:
            player["o"] = 1
        history = [live[gw].get(pid, 0) for gw in played]
        player["tp"] = sum(history)
        player["h"] = history
        players.append(player)
    games: dict[str, list[list[str]]] = defaultdict(lambda: [[] for _ in weeks])
    for gw in weeks:
        for f in fixtures.get(gw, []):
            home, away = short[f["team_h"]], short[f["team_a"]]
            games[home][weeks.index(gw)].append(f"{away} (H)")
            games[away][weeks.index(gw)].append(f"{home} (A)")
    fix = {
        team: [", ".join(g) if g else "no game" for g in by_week] for team, by_week in games.items()
    }
    return {
        "weeks": weeks,
        "bank": bank_tenths / 10,
        "players": players,
        "fix": fix,
        "plan": moves,
    }


def build_hist(logs: dict[int, dict[str, Any]], live: dict[int, dict[int, int]]) -> dict[str, Any]:
    """The page's HIST: each logged gameweek's own forecast (depth 0) against the points scored."""
    by_week, names = {}, {}
    for gw, log in sorted(logs.items()):
        rows = []
        for row in log["rows"]:
            if row["gameweek"] != gw or row["horizon_depth"] != 0 or row["id"] not in live[gw]:
                continue
            rows.append([row["id"], round(row["xp"], 2), live[gw][row["id"]]])
            names[str(row["id"])] = [row["name"], POSITIONS[row["position"]], row["team"]]
        by_week[str(gw)] = rows
    return {"H": by_week, "N": names}


def span(weeks: list[int]) -> str:
    if not weeks:
        return "no gameweeks"
    return f"GW{weeks[0]}\u2013{weeks[-1]}" if len(weeks) > 1 else f"GW{weeks[0]}"


def render(
    template: str, data: dict[str, Any], hist: dict[str, Any], pool: dict[str, Any], run: str
) -> str:
    def script_json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    return (
        template.replace("__DATA__", script_json(data))
        .replace("__HIST__", script_json(hist))
        .replace("__SEASON__", pool["season"])
        .replace("__WEEKS__", span(data["weeks"]))
        .replace("__HISTWEEKS__", span([int(gw) for gw in hist["H"]]))
        .replace("__KNOWN__", str(pool["known_through_gameweek"]))
        .replace("__RUN__", run)
    )


def run_date(snapshot: Path) -> str:
    """'22 Dec' from bootstrap_gw17_2026-27_20261222T131211Z.json.gz."""
    stamp = snapshot.name.split("_")[-1].split(".")[0]
    day = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
    return f"{day.day} {day:%b}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--team-id", type=int, required=True, help="Your FPL entry id.")
    parser.add_argument("--gameweek", type=int, required=True, help="The run's first gameweek.")
    parser.add_argument("--forecast-log", type=Path, default=FORECAST_LOG_DIR, metavar="DIR")
    parser.add_argument("--records-dir", type=Path, default=RECORDS_DIR, metavar="DIR")
    parser.add_argument("--snapshot-dir", type=Path, default=SNAPSHOT_DIR, metavar="DIR")
    parser.add_argument(
        "--history-log",
        type=Path,
        default=FORECAST_LOG_DIR,
        metavar="DIR",
        help=f"Where the earlier weeks' pool logs are, GW{HIST_FROM} on (default: %(default)s).",
    )
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    gw = args.gameweek
    pool = json.loads(one(args.forecast_log, f"pool_gw{gw:02d}_*.json").read_text())
    season = pool["season"]
    plan = json.loads(one(args.records_dir, f"plan_gw{gw:02d}_{season}.json").read_text())
    snapshot = one(args.snapshot_dir, f"bootstrap_gw{gw:02d}_{season}_*.json.gz")
    with gzip.open(snapshot) as f:
        bootstrap = json.load(f)
    known = pool["known_through_gameweek"]

    # Not the raw picks: after a free hit those are the one-week loan, not the squad held.
    squad_ids, bank_tenths, _ = fetch_squad(args.team_id, known, bootstrap)
    live = {
        g: {e["id"]: e["stats"]["total_points"] for e in fetch(f"event/{g}/live/")["elements"]}
        for g in range(1, known + 1)
    }
    weeks = sorted({row["gameweek"] for row in pool["rows"]})
    fixtures = {g: fetch(f"fixtures/?event={g}") for g in weeks}
    logs = {}
    for g in range(HIST_FROM, known + 1):
        path = args.history_log / f"pool_gw{g:02d}_{season}.json"
        if path.exists():
            logs[g] = json.loads(path.read_text())
        else:
            print(f"no pool log for GW{g}, left out of the history panel")

    data = build_data(pool, bootstrap, set(squad_ids), bank_tenths, plan, live, fixtures)
    hist = build_hist(logs, live)
    template = (HERE / "template.html").read_text(encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(template, data, hist, pool, run_date(snapshot)), encoding="utf-8")
    owned = sum(1 for p in data["players"] if p.get("o"))
    print(
        f"wrote {args.out}: {len(data['players'])} players ({owned} owned), "
        f"bank £{data['bank']}m, history {span([int(g) for g in hist['H']])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
