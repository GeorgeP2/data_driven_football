# Stats site

A public site of Premier League stats and forecasts, at https://georgep2.github.io/second-ball/.
GitHub Pages serves it from a separate repo, GeorgeP2/second-ball, which holds only the built HTML.
Like the FPL league pages, it does not link back to this code. Unlike them, it names no private
people, so nothing on it comes from git-ignored files.

Pages:

- `forecast.html`: built by `football_stats.site` from the season simulation. Refresh it each week.
- `index.html`: built by the same command. It lists every page; add one-off pages to `PAGES` in
  `site.py`.
- `points_lines.html`, `man_utd_relegation.html`: one-off snapshots that exist only in the site
  repo. Each has its date on the page and on the index.

The markup and styles are in `src/football_stats/templates/`. `site.py` fills in the `__KEY__`
placeholders.

## Weekly refresh

Run this once the weekend's matches are finished:

```
# from football_stats_project/
PYTHONPATH=src python -m football_stats.simulation --provisional   # outputs/simulation.csv
PYTHONPATH=src python -m football_stats.site                       # outputs/site/*.html
```

`site` dates the forecast from `simulation.csv`'s modification time. Pass `--date YYYY-MM-DD` to
override it. The "how early can you trust it" section reads `outputs/backtest_by_gameweek.csv`
(`simulation --backtest`). The rule-of-thumb grid reads `outputs/relegation_model.json`
(`football_stats.relegation`). Both change only when the models do.

Then publish. With the site repo cloned next to this one:

```
cp outputs/site/*.html ../../second-ball/
cd ../../second-ball && git add -A && git commit -m "Forecast for DD Month" && git push
```
