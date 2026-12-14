# Stats site

A public site of Premier League stats and forecasts, at https://georgep2.github.io/second-ball/.
GitHub Pages serves it from a separate repo, GeorgeP2/second-ball, which holds only the built HTML.
Like the FPL league pages, it does not link back to this code. Unlike them, it names no private
people, so nothing on it comes from git-ignored files.

Pages:

- `forecast.html`: built by `football_stats.site` from the season simulation.
- `points_lines.html`: built by the same command. The lines come from the 31 finished seasons
  (1995-96 to 2025-26), so they change only once a season. Each team's season so far, the model
  chances and the next fixtures are refreshed every time.
- `index.html`: built by the same command. It lists every page; add one-off pages to `PAGES` in
  `site.py`.
- `man_utd_relegation.html`: a one-off snapshot from 22 November 2026 that exists only in the site
  repo. Its date is on the page and on the index.

The markup and styles are in `src/football_stats/templates/`. `site.py` fills in the `__KEY__`
placeholders.

## Weekly refresh

Run this once the weekend's matches are finished:

```
# from football_stats_project/
PYTHONPATH=src python -m football_stats.simulation --provisional   # outputs/simulation.csv
PYTHONPATH=src python -m football_stats.relegation --provisional   # outputs/table_probabilities.csv
PYTHONPATH=src python -m football_stats.site                       # outputs/site/*.html
```

`site` adds the same provisional results and refuses to build if either table has seen a
different number of matches, so rerun both after any match finishes. A match in play counts as
an upcoming fixture, so build after the last whistle.

`site` dates the pages from `simulation.csv`'s modification time. Pass `--date YYYY-MM-DD` to
override it. The "how early can you trust it" section reads `outputs/backtest_by_gameweek.csv`
(`simulation --backtest`). The rule-of-thumb grid reads `outputs/relegation_model.json`
(`football_stats.relegation`). Both change only when the models do.

Then publish. With the site repo cloned next to this one:

```
cp outputs/site/*.html ../../second-ball/
cd ../../second-ball && git add -A && git commit -m "Forecast for DD Month" && git push
```
