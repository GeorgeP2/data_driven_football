# Forecast log

> **31 December 2026.** Season totals quoted below for the five-week planner were measured while the
> backtest could see the weeks it was planning over (`project-notes.md`, "The two leaks"). The live
> readings are unaffected.

Weekly record of what the live advisor predicted, so the forecast can be calibrated across the
season instead of judged on whether a captain hauled.

## Each week, before the deadline

```
PYTHONPATH=src python -m fpl_optimiser.cli_advise --team-id <id> --log-forecast outputs/forecast_log
```

Writes `pool_gw<NN>_<season>.json` — expected points for **every player** at **every horizon
depth**, ~3,300 predictions per run. Logging the whole pool rather than the chosen XI is the
point: 11 rows a week would take most of a season to say anything, and the XI is a biased
sample (it is exactly the players the model rates highest).

It also writes `records/plan_gw<NN>_<season>.json` — the planned transfers for every week of
the horizon. Only the first week is executed, but a move made as the first step of a chain
(selling cheap now to fund a bigger buy later) needs the rest of the plan to explain it. The
same file records the advice for the deadline (captain, vice, XI, bench and chip), so the
armband call can be checked after the deadline instead of rebuilt from the pool log. And it
saves the `bootstrap-static` the run saw to `outputs/snapshots/`, because FPL overwrites injury
flags in place and this is the only way a history of them comes to exist.

Optionally also hand-write `records/gw<NN>_<season>.json` — the *decision* record (XI, captain,
transfers, counterfactuals). That scores the advice, not the forecast, and is the file
`score.py` reads.

Then, from the repo root, `make sync` to archive the pool log and snapshot to S3, and commit
`records/`. Pool logs and snapshots cannot be regenerated once the deadline passes.

## Any time after a gameweek finishes

```
PYTHONPATH=src python -m fpl_optimiser.forecast.calibrate   # the forecast, all weeks pooled
PYTHONPATH=src python -m fpl_optimiser.forecast.score 5     # one week's decision vs actuals
PYTHONPATH=src python -m fpl_optimiser.forecast.split --team-id <id>   # error, decisions or luck
```

Each weekly reading includes the split, which divides the points into four parts:

- **forecast** — what the model expected of the team the advisor picked, after hits.
- **repeating error** — what the model's misses in earlier weeks said to add. This is the part
  that can be fixed. It is measured on every player forecast 2+ points, not on the team: at about
  12 points of luck a week, one team's scores would need some 280 gameweeks to confirm a 2-point
  error. Only the share the evidence supports is counted, so it is used before it is proven.
- **decisions** — the fielded team's points less the advisor's. Zero when the advice was followed.
- **luck** — the rest, meaning "not predictable by us yet". It includes high-scoring weeks and
  points from auto-subs, which the forecast leaves out.

The split only reports the repeating error; it does not change the advisor's forecasts. A week
without a saved `plan_gw<NN>` is marked, and its transfers are taken as advised. Plans do not
record chips, so chips are always taken as advised.

## The full range for each player

`python -m fpl_optimiser.forecast.ranges --team-id <id>` gives the chance of every score, built
from the same minutes, rates and team ratings as the forecast (`backtest/points_range.py`). It does
not change the advice.

Its constants come from 2023-24 and 2024-25. Checked on seasons it had not seen, for players
forecast 2+ points:

| | 2025-26 said | happened | 2026-27 GW8-17 said | happened |
|---|---|---|---|---|
| 3+ points | 39% | 41% | 40% | 44% |
| 5+ | 25% | 25% | 25% | 26% |
| 10+ | 5.3% | 5.6% | 5.2% | 5.6% |
| 13+ | 2.1% | 2.1% | 2.0% | 1.8% |

The fifth of players it rated likeliest to reach 10 were given 12% and 11%; 11% and 12% did. It
beats giving every player with the same average the same range by 1-3% on Brier score, so most of
what decides a haul is still chance. As a forecast of the average it is no better than the points
model, which is why the advisor still uses that.

## What the numbers mean

- **actual/xP** — 1.00 is unbiased. Above 1 the model under-forecasts.
- **rank correlation** — does it order players correctly. This is what the transfer planner
  actually consumes; calibration barely matters to it, ordering is everything.
- **head-to-head vs `ep_next`** — FPL's own forecast, free, and the bar to clear. Restricted to
  horizon depth 0 because FPL only publishes a next-gameweek number.
- **by horizon depth** — the planner trusts the week+4 forecast as much as week+0. Whether that
  is earned is a question nothing else in the project measures.

## Two traps in reading this

1. **`actual/xP` is confounded by how high-scoring the week was.** GW4 averaged 69 against a
   season running average around 63, so some of its 1.22 is a good week, not a biased model.
   Only the trend across many weeks separates the two.
2. **A week is ~650 *correlated* predictions, not 650 independent ones** — one wet Saturday
   moves every row. `project-notes.md` puts the season noise band at ±30 points; treat a single
   week's ratio as one observation.

## First reading (GW4 2026-27, out-of-sample, known through GW3)

| | |
|---|---|
| overall actual/xP | 1.22 |
| rank correlation | 0.7610 |
| vs FPL `ep_next` | 0.8386 — **ep_next ahead** |
| DEF / GKP / FWD / MID actual/xP | 1.38 / 1.46 / 1.25 / 1.07 |

`ep_next` out-ranking the model at GW4 is consistent with what `live.py:278` already says (the
gap closes but does not necessarily invert by GW2), but it is the first time it has been
measured on the live path rather than the backtest. If it holds over several weeks it is an
argument for raising `--model-from`, not a bug. One week is not several weeks.

## Second reading (GW5 2026-27, out-of-sample, known through GW4)

Scored 2026-09-21 by hand from `event/5/live/` while FPL still had the week flagged
`finished: false` (all ten fixtures played, bonus provisional). `calibrate.py` will pick GW5 up
on its own once the flag flips; the numbers below may move by a bonus point or two.

| | GW4 | GW5 |
|---|---|---|
| overall actual/xP | 1.22 | 1.26 |
| rank correlation | 0.7610 | 0.7556 |
| vs FPL `ep_next` | 0.8386 — ep_next ahead | 0.7466 — **model ahead** |
| DEF / GKP / FWD / MID actual/xP | 1.38 / 1.46 / 1.25 / 1.07 | 1.43 / 1.43 / 1.08 / 1.17 |

Two weeks running at 1.22–1.26 with DEF and GKP near 1.4 both times, and GW5 was a *low*-scoring
week (average 44 against 50/81/51/69 before it), so the good-week confounder from trap 1 does
not explain it. Still two observations. The head-to-head flipped: one week each.

Restricted to players who got minutes (n=301) the rank correlation collapses to 0.37 for the
model and 0.38 for `ep_next` — the whole-pool number is mostly who-plays, as `project-notes.md`
warns. The decision record for the week is in `gw05_2026-27.json`; `score.py 5` reproduces the
real 27 exactly.

## Third reading (GW8 + GW9 2026-27, scored 2026-11-03)

Scored with `calibrate.py` from the committed `pool_gw08` and `pool_gw09` logs; both weeks were
`finished` and `data_checked`. The GW6 and GW7 logs are in S3, not on this machine, so they are
not in the pooled numbers.

| | GW4 | GW5 | GW8+GW9 |
|---|---|---|---|
| overall actual/xP | 1.22 | 1.26 | 1.19 (GW8 1.24, GW9 1.17) |
| rank correlation, all depths | 0.7610 | 0.7556 | 0.7366 |
| vs FPL `ep_next` (depth 0) | 0.8386 — ep_next ahead | 0.7466 — model ahead | 0.7500 vs 0.7247 — **model ahead, both weeks** |
| DEF / GKP / FWD / MID actual/xP | 1.38 / 1.46 / 1.25 / 1.07 | 1.43 / 1.43 / 1.08 / 1.17 | 1.41 / 1.33 / 1.07 / 1.07 |
| depth +1 (forecast a week early) | | | actual/xP 1.18, rank correlation 0.7116 |

Four readings, and DEF has sat at 1.4 in all four, across high-scoring weeks (GW4) and low
(GW5, GW8, GW9). Trap 1 no longer explains it. The head-to-head is now 3-1 to the model, and
the week-early forecast loses only 0.04 of rank correlation, so the planner's trust in depth +1
is roughly earned (depths +2 to +4 are still unscored).

Restricted to players who got minutes (n=613) the whole-pool correlation again collapses, to
0.32 for the model and 0.26 for `ep_next` — same shape as GW5.

### Where the defender points go missing

The GW9 forecast was rebuilt from the saved snapshot and the cached element summaries (it
reproduces the logged pool to four decimal places) and split into its scoring components, for
every defender who played 60+ minutes (n=80):

| component | model | actual | gap |
|---|---|---|---|
| appearance | 1.45 | 2.00 | +0.55 |
| clean sheet | 0.63 | 1.35 | +0.72 |
| defensive contribution | 0.13 | 0.60 | +0.47 |
| goals conceded | −0.49 | −0.34 | +0.15 |
| bonus | 0.20 | 0.25 | +0.05 |
| goals + assists | 0.36 | 0.22 | −0.14 |
| cards (not modelled) | 0.00 | −0.29 | −0.29 |
| **total** | **2.29** | **3.80** | **+1.51** |

The appearance gap is conditioning, not bias: the table only contains players who did play,
and the minutes model gave them 0.69 for the 60-minute point. Midfielders show the same +0.57.
What is defender-specific is the next two rows.

- **Defensive contribution is the clear one.** The per-90 rate is shrunk toward the positional
  mean (7.8), multiplied by the expected-minutes share (~0.75), then put through Poisson
  P(≥10). A mean of ~5.9 gives 8%; 30% of these defenders actually cleared the bar. Two things
  compound: the threshold is convex, so the minutes discount hits it twice (once on the share,
  again through the tail), and shrinking toward one DEF mean erases the centre-back /
  full-back split, which is most of the signal. Worth ~0.5 xP per starting defender per week.
- **Clean sheets are short but not yet separable from the week.** The model implied 0.22 per
  match (exp(−1.51) on the fixture ratings) against 0.34 realised; GW8 and GW9 averaged 45 and
  47, so some of that is two quiet weekends. Needs more weeks.
- **Yellow cards are not modelled** and cost defenders 0.29 and midfielders 0.19 per
  player-week. Small, steady, and in the other direction: it offsets, it does not explain.

What this means for the planner: the ordering *within* defenders is fine (rank correlation is
what it consumes), but a transfer compares a defender against a midfielder, and defenders are
systematically ~0.4 xP a week cheap in that comparison.

### The decisions

**GW9.** Virgil → Konsa (2.78 → 3.69 xP): 1 point against 10. Captain Haaland, 7.22 xP and
top of the pool on both the model and `ep_next`: 2 points. The fielded XI was exactly the
model's best XI from the 15 (3-5-2), so the score is like-for-like: forecast 54.9, actual 45
against a 47 average. Guéhi was fielded on 0.92 availability and did not play (dropped after
45 minutes the week before; the minutes model cannot see that), the auto-sub brought in Ajayi
for 2 with De Cuyper's 9 last on the bench. Best XI from the 15 in hindsight: 62.

**GW8.** The plan's three transfers were made as written (Saka → Tavernier, B.Fernandes →
Rudoni, Walle Egeli → Haaland, −8): the three players sold scored 0 between them, the three
bought 20, so the hit returned +12 net. Fielded XI 58 gross against a 53.4 forecast.

**Plan churn.** Of the four forward moves in `plan_gw08` (GW9–12), none survived the GW9
re-plan intact: the GW9 move became Virgil → Konsa (Evanilson, the planned buy, scored 9; Konsa
10), and the later weeks were all re-written. Vuskovic appears in both plans but for a
different player out. One data point, but it is the first measure of how much the far end of
the horizon is worth.

### Follow-up: the defensive-contribution term

Checked on the full 2025-26 archive (the one complete season with the rule) rather than on
two live weeks. Scored as "did this player clear the bar this match", the old term predicted
4.6% of defender-matches against 14.6% realised, and 2.0% of midfielder-matches against 8.2%
— a factor of three, all season, not a quiet-weekend artefact. The cause was the minutes
discount applied twice: once by scaling the Poisson mean by expected minutes, again through
the convex tail. Applying it once, as the chance of playing an hour, gives 13.2% and 7.4%,
with the best Brier score and rank correlation of the forms tried (a shrunk per-match hit
rate was no better, so the simpler change stayed).

Rebuilding the GW9 forecast with the new term moves the whole-pool actual/xP from 1.37 to
1.24 for DEF, 1.05 to 0.99 for MID and 1.17 to 1.10 overall. The remaining defender gap is
the clean-sheet term, still open. On the 2025-26 evaluation the whole-model rank correlation
is unchanged (0.740 to 0.739): the term is small per player and moves the same players, so
this is a calibration fix for the planner's defender-versus-midfielder comparison, not a
ranking improvement.

The season backtest cannot see it either way. One-shot 2025-26 runs (one-week transfers, as
`cli_backtest` runs them) gave 2149 before and 2087 after; with the five-week planner and
the ±1% jitter from `project-notes.md`, three seeds each gave 2157 / 2222 / 2155 before
(mean 2178) and 2139 / 2142 / 2159 after (mean 2147). A 31-point gap on means whose own
noise is ±30 is not a result, and the one 2222 is the kind of draw the jitter exists to
expose. The change stands on the component calibration, which is measured on ~12,000
player-matches rather than one season total.
### Follow-up: the bonus term, per position

The GW9 component split had forwards who played 60+ minutes short 0.78 bonus a week, on
eighteen rows. Checked on the 2025-26 archive it is real but not what it looked like. Scored
as `P(60) * curve(rate)` against bonus actually awarded, the single curve ran

| | GKP | DEF | MID | FWD |
|---|---|---|---|---|
| actual/forecast, 2025-26 | 0.69 | 0.72 | 0.84 | 1.45 |
| actual/forecast, 2024-25 | 0.67 | 0.67 | 0.64 | 1.41 |

Same split both seasons: the curve over-paid everyone except forwards. The reason is in what
bonus is — a rank within the match — so the *spread* of a player's BPS matters as much as its
mean, and a forward's is spikier. Fitting one curve per position on 2025-26 and checking on
2024-25 untouched gives 1.01 / 0.99 / 0.92 / 1.32. Forwards are still short on the held-out
season (their bonus runs higher some years), but the gap halved and nothing else moved.

The surprise is the top end. At a 50-BPS rate — Haaland — the old curve paid 2.7 bonus a match;
the measured rows scored about 1. So the fix *lowers* Haaland (7.22 → 6.23 xP in the rebuilt
GW9) while lifting mid-priced forwards, and the whole-pool GW9 ratios barely move. The bonus
term was not where the premium-forward gap lives; if it is anywhere it is in the goals term.
Whole-model rank correlation is unchanged on both seasons; Pearson and MAE improve by a hair.
### Follow-up: the minutes model

Three things measured on 2025-26 and checked on 2024-25, all on players with a single fixture.

1. **Minutes given a start.** The constant 82 missed by 9.9 minutes a start; the player's own
   recent mean minutes-when-starting missed by 7.9. Players averaging 86+ when they start
   actually play 86.5; those under 70 play 74.
2. **The hour.** `P(60)` was taken as `P(start)`. Among starters, reaching 60 runs from 84%
   (recent average under 70 minutes) to 96% (86+). A player hooked on the hour every week was
   being paid the second appearance point and the clean sheet as if he finished.
3. **The ceiling.** 0.88 was measured over everyone the raw model called certain, and it lumps
   the rotated with the nailed. At the ceiling, by how many of the last six were full 90s:

   | full 90s in last six | 0 | 1-4 | 5 | 6 |
   |---|---|---|---|---|
   | started, 2025-26 | 0.64 | 0.82-0.88 | 0.88 | **0.93** |
   | started, 2024-25 | 0.75 | 0.83-0.86 | 0.89 | **0.93** |

   Six out of six is a different bet and gets 0.93; anything less keeps 0.88.

Each start's minutes and hour rate are now the player's own, shrunk toward 82 and 0.92 with a
two-start prior. This is the first of the week's changes to move the whole-model evaluation:
rank correlation 0.740 → 0.742 (2025-26) and 0.720 → 0.722 (2024-25), every position up, MAE
down, and the gap to FPL's `ep_next` narrowed by 0.003 on both. Among midfielders and forwards
who actually played, rank correlation is up in all four season-stage windows (+0.004 to
+0.011), and the model's top-15 by forecast scores more in all four. The ceiling step on its
own adds nothing to those numbers — it is kept on the component evidence above.

The season backtest agrees, for once. Five-week planner, ±1% jitter, three seeds on 2025-26:
2235 / 2250 / 2231 (mean 2239) against 2157 / 2222 / 2155 (mean 2178) on main. +61 on the
mean, every seed above every baseline seed, same transfer and hit counts. That is the first
change this season to clear the 60-point line in the right direction — and it is the minutes
model, which is where the README said the points were.

Rebuilt GW9: Cherki (35 minutes, flagged) 4.48 → 3.60; Guéhi (dropped) 3.43 → 3.13; the
full-90 Arsenal defenders up 0.3-0.4. Haaland 7.22 → 7.36 only — one sub-88-minute match in his
last six keeps him on the ordinary ceiling, which is the rule working as measured.

## Fourth reading (GW10 2026-27, scored 2026-11-09)

GW10 is the first week forecast by the model *after* the three fixes above (defensive
contribution, per-position bonus, minutes). The GW8 and GW9 logs were made before them, so the
pooled and by-depth numbers below mix two models. `calibrate.py` reads only
`outputs/forecast_log/`; the pooled run copied the committed `records/pool_gw0{8,9}` logs in
next to the GW10 one.

| | GW8+GW9 | GW10 (new model) | GW8–10 pooled |
|---|---|---|---|
| overall actual/xP | 1.19 | 1.18 | 1.20 |
| rank correlation, depth 0 | 0.7500 | **0.7797** | 0.7599 |
| vs FPL `ep_next` (depth 0) | model ahead both weeks | 0.7797 vs 0.7510 — **model ahead** | 0.7599 vs 0.7328 |
| DEF / GKP / FWD / MID actual/xP | 1.41 / 1.33 / 1.07 / 1.07 | **1.18** / 1.14 / 1.27 / 1.17 | 1.31 / 1.24 / 1.15 / 1.13 |

- **DEF dropped from 1.4 to 1.18** in its first week under the new defensive-contribution term,
  close to the 1.24 the rebuilt GW9 forecast predicted. It no longer stands out from MID. One
  week, but it is the change the fix said would happen. The clean-sheet term is still open.
- **Every position is still above 1.** GW10 averaged 55, an ordinary week, so trap 1 does not
  explain it. The model under-forecasts across the board
  by about a fifth. That does not hurt the planner, which ranks players and does not need
  calibrated totals.
- **Rank correlation 0.78 is the best week yet**, and the head-to-head is now 4-1 to the model.
- **Depth +2 is scored for the first time** (GW10 from `pool_gw08`): rank correlation 0.656,
  against 0.717 at +1 and 0.760 at +0. The fall gets steeper with depth. Both deeper numbers come
  from the old model, so this is not yet a clean measure of how far ahead the planner can see.

### The decisions

**GW10.** Calvert-Lewin → Evanilson, free transfer: 2 points against 9 (Evanilson 84 minutes,
a goal and 3 bonus). This move had been in the plan for three weeks running: `plan_gw08` had it
for GW9, `plan_gw09` for GW10. Captain Gabriel, top of the pool at 5.35 xP (Haaland 5.14,
Tavernier 5.18): 8 points, so 16. `ep_next` would have captained Evanilson (8.5) for 18. The
fielded XI was exactly the model's best XI from the 15, so the score compares like with like:
forecast 54.1, actual 65 against a 55 average.

The misses were in attack. Haaland (5.14 xP) scored 2 for the second week running. Tavernier
(5.18) and Mbeumo (5.12) scored 3 and 2. Emersonn (3.31) scored 1 in 53 minutes. On the bench,
Cherki (2.06 xP on 0.44 availability) played 90 minutes and scored 9, and Ajayi scored 6, so 15
points were left on the bench. Best XI from the 15 in hindsight: 79. Guéhi played 45 minutes,
same as the week before GW9. The plan sells him in GW12.

**Plan churn.** Calvert-Lewin → Evanilson is the first forward move to survive a re-plan, from
GW9 in `plan_gw08` through to GW10. The other moves did not survive. `plan_gw08`'s
Cherki → Ødegaard for GW10 became Cherki → Rogers for GW11. Both earlier plans had a goalkeeper
move for GW11 (Trafford, then Kinsky), and the GW10 plan drops it. Vuskovic is gone from the
plan altogether.

## Fifth reading (GW11 2026-27, scored 2026-11-24)

GW11 is the second week forecast by the new model, and the first where a deeper forecast
(`pool_gw10`, depth +1) also comes from it. The pooled run again copied the committed
`records/pool_gw0{8,9}` logs in next to the GW10 and GW11 ones.

| | GW10 | GW11 | GW8–11 pooled |
|---|---|---|---|
| overall actual/xP (depth 0) | 1.18 | 1.21 | 1.20 |
| rank correlation, depth 0 | 0.7797 | 0.7499 | 0.7574 |
| vs FPL `ep_next` (depth 0) | 0.7797 vs 0.7510 | 0.7499 vs 0.7152 — **model ahead** | 0.7574 vs 0.7283 |
| DEF / GKP / FWD / MID actual/xP | 1.18 / 1.14 / 1.27 / 1.17 | 1.13 / 1.26 / 1.30 / 1.24 | 1.25 / 1.26 / 1.18 / 1.19 |

The pooled position ratios are over all depths; the single-week ones are depth 0.

- **The head-to-head is now 5-1 to the model.**
- **DEF held at 1.13**, a second week level with or below the other positions. The
  defensive-contribution fix is doing what it said. The pooled DEF figure is still 1.25 because
  it carries the old model's GW8 and GW9 logs.
- **Every position is still above 1**, and GW11 averaged 35, a low week, so trap 1 cannot be the
  reason. The across-the-board under-forecast of about a fifth is now four weeks old.
- **Depth, GW11 only:** 0.750 at +0, 0.690 at +1, 0.657 at +2, 0.615 at +3. The +1 figure is
  the first deeper reading from the new model. It is no better than the old model's 0.717 at +1
  for GW10, though the two are different weeks. Depth +3 is scored for the first time, from the
  old model.

### The decisions

**GW11.** Guéhi → Silva, free transfer: 8 points against 2. `plan_gw10` had this move for GW12
and Cherki → Rogers for GW11; the re-plan brought the Silva move forward and dropped Rogers.
Rogers scored 5, but Cherki was on the bench either way, and Guéhi's replacement was in the XI.
Captain Haaland, top of the pool at 5.88 xP: 2 points on 1.03 xG, so 4. It is his third week
running on 2. `ep_next` would have captained Konsa (10.7) for 2. The fielded XI was the model's
best XI from the 15: forecast 55.6, actual 45 against a 35 average.

The miss was the Arsenal triple. Raya, Gabriel and Konsa returned 3 points from 13.7 xP in a 2-2
at Newcastle, and Raya came off at 69 minutes with a shoulder injury. Mbeumo (4.02 xP) was taken
off at 21 minutes after Manchester United went down to ten men, which is not a forecasting miss.
On the bench, Ajayi scored 6; 8 points were left there. Best XI from the 15 in hindsight, with
Rudoni as captain: 58. Calvert-Lewin, sold in GW10, scored 9 to Evanilson's 6; over the two weeks
since the move it is Evanilson 15, Calvert-Lewin 11.

The bench keeper was the exposed slot: Dubravka has zero availability, so Raya's injury leaves no
playing keeper. `plan_gw08`, `plan_gw09` and the 9 November `plan_gw11` all had a Dubravka sale
that kept being pushed back.

**Plan churn.** Guéhi → Silva survived from `plan_gw10`, a week early. Emersonn → Barry also
survived, moved from GW14 to GW13. Cherki → Rogers became Cherki → Doku for GW14, Ajayi → Murillo
was dropped, and the keeper move returned as Dubravka → Trafford for GW12.

### Chip deadline bug

Found while reading the GW12 advice: the live advisor counted chip deadlines against the
gameweeks `load_live_history` had built, which stop at the planning horizon. More than five weeks
before an expiry every threshold was 20% too low. Fixed in `1736bd2`. It had not yet changed any
advice.

## Sixth reading (GW12 2026-27, scored 2026-11-30)

Scored while FPL still had GW12 flagged `finished: false`. All ten fixtures were played and the
bonus was in, so the live points were final. `calibrate.py` skips unfinished weeks, so the
numbers come from a scratch script that calls its own `_actuals`, `_ratio` and `_spearman`
functions. That script reproduces the GW10 and GW11 figures above exactly. As before, the pooled
run includes the committed `records/pool_gw0{8,9}` logs.

| | GW10 | GW11 | GW12 | GW8–12 pooled |
|---|---|---|---|---|
| overall actual/xP (depth 0) | 1.18 | 1.21 | **1.14** | 1.19 |
| rank correlation, depth 0 | 0.7797 | 0.7499 | 0.7793 | 0.7617 |
| vs FPL `ep_next` (depth 0) | 0.7797 vs 0.7510 | 0.7499 vs 0.7152 | 0.7793 vs 0.7580 — **model ahead** | 0.7617 vs 0.7341 |
| DEF / GKP / FWD / MID actual/xP | 1.18 / 1.14 / 1.27 / 1.17 | 1.13 / 1.26 / 1.30 / 1.24 | **0.98 / 0.96** / 1.46 / 1.21 | 1.17 / 1.16 / 1.26 / 1.20 |

The pooled position ratios are over all depths; the single-week ones are depth 0.

- **The model now leads `ep_next` 6-1.**
- **DEF and GKP fell below 1 for the first time.** It is one week, and a week in which
  defences conceded (Gabriel and Konsa scored 1 each in the XI). The pooled DEF figure is now
  1.17, level with the other positions.
- **FWD at 1.46 is the highest single-week ratio of any position so far.** The note under the
  bonus follow-up said any premium-forward gap would sit in the goals term. GW12 does not
  separate goals from bonus, so this is a pointer, not a finding.
- **The overall ratio of 1.14 is the lowest yet.** GW12 averaged 46, an ordinary week. The
  across-the-board under-forecast has narrowed but not closed.
- **Depth, GW12 only:** 0.779 at +0, 0.726 at +1, 0.685 at +2, 0.653 at +3, 0.601 at +4. Depth
  +4 (`pool_gw08`) is scored for the first time. +1 and +2 now come from the new model and lose
  about 0.05 per week. +3 and +4 are from the old model.

### The decisions

**GW12.** Dubravka → Kinsky, free transfer: 6 points against 0 (Dubravka had zero
availability). `plan_gw11` had Dubravka → Trafford for this week. The re-plan kept the sale but
changed the buy. Captain Groß, top of the pool at 4.92 xP, scored 2, so 4. Among the 15,
`ep_next` would have captained Evanilson (8.0) for 14. Haaland (4.07 xP, `ep_next` 2.0) scored 9,
his first return after three weeks on 2. The fielded XI was the model's best XI from the 15:
forecast 50.8, actual 47 against a 46 average.

The misses were again at the back. Gabriel and Konsa returned 2 points from 7.7 xP, and
De Cuyper 2 from 4.60. Mbeumo (0.78 availability) went off at half time and scored 1. Tavernier
(10), Haaland (9) and Kinsky (6) carried the week. On the bench, Emersonn scored 5 and Ajayi 3,
so 10 points were left there, counting Raya's 2. Best XI from the 15 in hindsight, with
Tavernier as captain: 61.

**Plan churn.** Cherki → Doku has now survived three plans: GW14 in `plan_gw11`, GW13 in
`plan_gw12`, and it is the GW13 advice. Emersonn's sale has also survived, but the buy changed
from Barry to Calvert-Lewin and the move went from GW13 to GW14, where `plan_gw13` keeps it. The
defender upgrade went from Silva → Vuskovic to Ajayi → Vuskovic, and is now Ajayi → Muharemović
for GW16. Raya → Trafford is dropped. Two moves are new in `plan_gw13`: Mbeumo → Gomez (GW15) and
Evanilson → Isak (GW17).

## Seventh reading (GW13 2026-27, scored 2026-12-04)

GW13 was a midweek round and FPL has it marked finished. The figures come from the same scratch
script as the sixth reading, so GW13 is broken out the same way, and the pooled run again
includes the committed `records/pool_gw0{8,9}` logs. The script reproduces the GW10–12 figures
above.

| | GW11 | GW12 | GW13 | GW8–13 pooled |
|---|---|---|---|---|
| overall actual/xP (depth 0) | 1.21 | 1.14 | **1.17** | 1.18 |
| rank correlation, depth 0 | 0.7499 | 0.7793 | **0.7884** | 0.7662 |
| vs FPL `ep_next` (depth 0) | 0.7499 vs 0.7152 | 0.7793 vs 0.7580 | 0.7884 vs 0.7497 — **model ahead** | 0.7662 vs 0.7373 |
| DEF / GKP / FWD / MID actual/xP | 1.13 / 1.26 / 1.30 / 1.24 | 0.98 / 0.96 / 1.46 / 1.21 | **1.38** / 1.03 / 1.10 / 1.07 | 1.21 / 1.13 / 1.23 / 1.17 |

The pooled position ratios are over all depths; the single-week ones are depth 0.

- **The model now leads `ep_next` 7-1**, and 0.7884 is its best single-week rank correlation.
- **DEF went back up to 1.38**, its highest single week since the defensive-contribution fix.
  GW12's 0.98 looks like one week of goals conceded, not a correction. This is the position to
  watch: the bullets have now said "DEF is fixed" and "DEF is not fixed" on alternate weeks.
- **FWD fell from 1.46 to 1.10**, so GW12 was not the start of a premium-forward gap.
- **The overall ratio of 1.17, in a 43-average week**, makes six weeks between 1.14 and 1.21.
  The earlier readings called this an across-the-board under-forecast. It is not one: see the
  follow-up below.
- **Depth, GW13 only:** 0.788 at +0, 0.739 at +1, 0.709 at +2, 0.665 at +3, 0.652 at +4. Depths
  +0 to +3 now all come from the new model. Each is a little higher than for GW12, and the loss is
  still about 0.04–0.05 per week ahead.

### The decisions

**GW13.** Cherki → Doku, free transfer: 6 points against 0 (Cherki did not play). The move had
survived three plans before it was made. The fielded XI was the model's best XI from the 15,
forecast 52.3 with Haaland as captain. Konsa (3.78 xP, no flag) did not play, and Mbeumo came
on automatically and scored 4.

The captain was Groß (4.03 xP), not the model's choice: he was left over from GW12 because the
captain was not changed. He scored 3, so 6. Haaland was top of
the pool at 5.81 xP and scored 8, so following the model would have scored 61, not 56. Among the
15, `ep_next` would have captained Evanilson (7.8) for 4. Actual 56 against a 43 average.

Rudoni (10), Silva (9), Haaland (8) and Doku (6) carried the week. The misses were Tavernier
(5.12 xP, 1 point in 28 minutes), Evanilson (4.87, 2) and Gabriel (4.16, 2). On the bench,
Ajayi scored 4, Raya 2 and Emersonn 2, so 8 points were left there. Best XI from the 15 in
hindsight, with Rudoni as captain: 66.

The pool log scored here was written on 30 November. A second run on the morning of the
deadline wrote `plan_gw13` and a pool log to `outputs/forecasts/` instead of `outputs/forecast_log/`.
That log differs from the scored one on three players (Le Fée, Mazraoui and Alderete), none of
them in the squad.

### Follow-up: where the under-forecast sits

Every position was above 1 from GW8 to GW11, which the fourth to sixth readings took to mean the
whole forecast runs about a fifth low. Split by the forecast itself, it does not. Depth 0, GW10–13
(the new model only), 2,691 rows:

| xP band | rows | actual/xP | `ep_next` actual/ep | played | played 60+ |
|---|---|---|---|---|---|
| < 0.5 | 1,380 | 3.49 | 3.67 | 8% | 2% |
| 0.5–1.5 | 362 | **1.52** | 1.50 | 67% | 25% |
| 1.5–2.5 | 351 | **1.23** | 1.15 | 89% | 56% |
| 2.5–3.5 | 412 | 1.00 | 0.90 | 96% | 82% |
| 3.5–4.5 | 165 | 1.07 | 0.89 | 98% | 87% |
| ≥ 4.5 | 21 | 1.01 | 0.81 | 100% | 95% |

- **Players the model expects to start are calibrated.** Above 2.5 xP the ratio is 1.00–1.07.
  These are the players the planner buys, fields and captains.
- **The gap is in rotation and fringe players.** The 0.5–2.5 bands carry it. `ep_next` shows the
  same pattern, so this is a hard group to forecast, not just a quirk of this model.
- **At the top `ep_next` over-forecasts and the model does not.** Its ratio falls to 0.81 above
  4.5 xP; the model's stays at 1.01.

The backtest seasons show the same shape, and points per minute is not the cause: in every band,
xP per expected minute matches points per actual minute. The gap is in the minutes.
`_calibrate` maps the decayed start rate linearly onto 0–0.88. That is right at both ends and
5–12 points low in between, on both 2025-26 and 2024-25: a raw rate of 0.05 starts 17%, not 5%,
and 0.45 starts 49%, not 39%. Appearances are short by the same amount, including at the top
(91% against 0.88).

**Tried and not kept:** a separate line for any player with a raw rate above zero (0.12 + 0.76 ×
raw for starts, 0.15 + 0.76 × raw for appearances, fitted on 2025-26, zero still mapped to
zero). It fixed the probabilities: Brier 0.0928 → 0.0913 (2025-26) and 0.0995 → 0.0979 (2024-25,
held out). It made the points forecast slightly worse: rank correlation 0.742 → 0.740 and 0.723
→ 0.720, MAE up 0.03 at every position. The season backtest (five-week planner, ±1% jitter, three
seeds, 2025-26) scored 2284 / 2222 / 2268 (mean 2258) against 2242 / 2283 / 2257 (mean 2261).
This is the `FLOOR_START_PROBABILITY` lesson again: better-calibrated minutes, no better
decisions. The fringe under-forecast stays as a known, harmless bias.

## Eighth reading (GW14–16 2026-27, scored 2026-12-22)

GW14 and GW15 were not scored when they finished, so this reading covers all three weeks. FPL
has GW16 marked finished and checked. The figures come from the same scratch script as the
seventh reading, again including the committed `records/pool_gw0{8,9}` logs. It reproduces the
GW11–13 and GW8–13 pooled figures above; the only change is GW13 at +4, now 0.651, not 0.652.

| | GW14 | GW15 | GW16 | GW8–16 pooled |
|---|---|---|---|---|
| overall actual/xP (depth 0) | 1.16 | 1.20 | **1.19** | 1.18 |
| rank correlation, depth 0 | 0.7772 | 0.7418 | **0.7929** | 0.7678 |
| vs FPL `ep_next` (depth 0) | 0.7772 vs 0.7758 | 0.7418 vs 0.7193 | 0.7929 vs 0.7772 — **model ahead** | 0.7678 vs 0.7437 |
| DEF / GKP / FWD / MID actual/xP | 1.27 / 1.26 / 1.16 / 1.07 | 1.11 / 1.09 / 1.33 / 1.24 | **1.21** / **0.84** / 1.09 / 1.25 | 1.21 / 1.10 / 1.21 / 1.17 |

The pooled position ratios are over all depths; the single-week ones are depth 0.

- **The model now leads `ep_next` 10-1.** GW14 was the closest week yet, by 0.0014. GW16's
  0.7929 is the best single week so far, passing GW13's 0.7884.
- **The overall ratio stayed between 1.16 and 1.20**, so that is nine weeks between 1.14 and
  1.21. It held in weeks averaging 48, 55 and 68.
- **Players expected to start are still calibrated.** Split by xP as in the follow-up above,
  depth 0 over GW14–16: 1.05 at 2.5–3.5 xP and 0.96 at 3.5–4.5, against 0.94 and 0.83 for
  `ep_next`. The 0.5–1.5 and 1.5–2.5 bands are 1.58 and 1.25, much as before. Above 4.5 xP the
  ratio is 1.28, but that is 23 rows. The fringe under-forecast is unchanged.
- **DEF has been above 1.1 four weeks running** (1.38, 1.27, 1.11, 1.21). Pooled it is 1.21,
  level with FWD and close to the overall 1.18, so it is no longer the outlier it was in September.
- **GKP fell to 0.84 in GW16.** With only 20 starting goalkeepers a week this is the noisiest
  position; GW12 was 0.96 and GW14 1.26.
- **Depth, GW16 only:** 0.793 at +0, 0.730 at +1, 0.693 at +2, 0.658 at +3, 0.656 at +4. The
  first week ahead costs 0.06 (GW13: 0.05), the next two about 0.035 each, and +4 is no worse than +3.

### The decisions

**GW14.** Mbeumo → Gibbs-White, free transfer: 3 points against 2. The fielded XI was the model's
best XI from the 15, forecast 53.9 with Haaland as captain. He was top of the pool at 5.93 xP
and scored 6, so 12. Among the 15, `ep_next` would have captained Gibbs-White (7.0) for 3.
Actual 51 against a 48 average. Gabriel (10), Rudoni (8) and De Cuyper (6) carried the week. The
misses were Silva (4.83 xP, 1), Evanilson (4.95, 2) and Doku (4.13, 1 in 24 minutes). On the
bench, Ajayi scored 8, Kinsky 3, Konsa 3 and Emersonn 2, so 16 points were left there. Best XI
from the 15 in hindsight, with Gabriel as captain: 64.

**GW15.** Doku → Gomez, free transfer: 11 points against 5, the best move of the three weeks.
The fielded XI was the model's best XI, forecast 52.9 with Haaland as captain (top of the pool at
6.39 xP), who scored 6, so 12. `ep_next` would have captained Rudoni (7.5) for 2. Actual 54
against a 55 average. Gomez (11), Groß (10) and Ajayi (9) carried the week. The misses were
Kinsky (3.53 xP, 0 in 90 minutes), De Cuyper (4.46, 2), Gibbs-White (4.46, 2) and Gabriel
(4.19, 2). 5 points were left on the bench. Best XI from the 15 in hindsight, with Gomez as
captain: 61. `records/gw15` names the captain but does not mark him in its XI, so `score.py`
scores the recommendation at 48, not the 54 it actually scored.

**GW16.** Konsa → Muharemović, free transfer: 6 points against 1. `plan_gw15` had the buy for
GW16 with Ajayi as the sale; the re-plan kept the buy and changed the sale. The bench boost was
played. The fielded XI was the model's best XI, forecast 60.7 with Haaland as captain (top of
the pool at 6.64 xP), who scored 13, so 26; all 15 were forecast at 71.7. `ep_next` would have
captained Rudoni (6.4) for 2. Actual 97 against a 68 average. Gomez (16), De Cuyper (14), Haaland
(13), Silva (10) and Groß (8) carried the week. The misses were Evanilson (5.09 xP, 2), Tavernier
(4.84, 3), Gibbs-White (4.74, 2) and Gabriel (4.62, 3). The bench boost added 5 against 11.0
forecast: Kinsky 2, Rudoni 2, Ajayi 1 and Emersonn 0 (did not play). All 15 in hindsight, with
Gomez as captain: 100.

No `records/gw16` was written: the advisor run on 18 December saved `plan_gw16` and the pool log
only, so the GW16 chip advice is not on file. The bench boost was the advisor's call (confirmed after
the week), so GW16 followed the advice in full. `records/gw15` expected one chip a
week from GW16 through GW19, once chip urgency dropped to zero. On the numbers the call was right
before the deadline: 11.0 xP from the bench against 6.6 extra from tripling Haaland. In hindsight
the triple captain would have scored 105, 8 more.

**Plan churn.** From `plan_gw15` to `plan_gw16`: the GW16 sale changed from Ajayi to Konsa, which
also drops GW18's Konsa → Murillo. Emersonn → Barry moved from GW17 to GW18. Rudoni → Madueke in
GW19 became Rudoni → Ødegaard in GW17. Two moves are new: Tavernier → Wirtz (GW19) and
Muharemović → Jacquet (GW20).

## Ninth reading (GW17 2026-27, scored 2026-12-28)

FPL has GW17 marked finished and checked. The figures come from a scratch script built like the
earlier ones, again including the committed `records/pool_gw0{8,9}` logs. It reproduces the
GW11–16 figures above, including the GW16 depth line.

| | GW15 | GW16 | GW17 | GW8–17 pooled |
|---|---|---|---|---|
| overall actual/xP (depth 0) | 1.20 | 1.19 | **1.20** | 1.19 |
| rank correlation, depth 0 | 0.7418 | 0.7929 | **0.7985** | 0.7709 |
| vs FPL `ep_next` (depth 0) | 0.7418 vs 0.7193 | 0.7929 vs 0.7772 | 0.7985 vs 0.7728 — **model ahead** | 0.7709 vs 0.7466 |
| DEF / GKP / FWD / MID actual/xP | 1.11 / 1.09 / 1.33 / 1.24 | 1.21 / 0.84 / 1.09 / 1.25 | **1.35** / **1.40** / 1.19 / 1.09 | 1.22 / 1.13 / 1.19 / 1.16 |

The pooled position ratios are over all depths; the single-week ones are depth 0.

- **The model now leads `ep_next` 11-1.** GW17's 0.7985 is the best single week so far, passing
  GW16's 0.7929.
- **The overall ratio was 1.20**, so that is ten weeks between 1.14 and 1.21. GW17 averaged 60.
- **Players expected to start are still calibrated.** Depth 0, GW14–17: 1.08 at 2.5–3.5 xP and
  0.94 at 3.5–4.5, against 0.96 and 0.83 for `ep_next`. GW17 alone was 1.16 and 0.88. The
  0.5–1.5 and 1.5–2.5 bands are 1.55 and 1.28 over GW14–17, so the fringe under-forecast is
  unchanged.
- **DEF has been above 1.1 five weeks running** (1.38, 1.27, 1.11, 1.21, 1.35). Pooled it is
  1.22, against 1.19 overall.
- **GKP went from 0.84 to 1.40**, which fits the eighth reading's view that it is the noisiest
  position. Kinsky's 10 from the bench was part of it.
- **Depth, GW17 only:** 0.799 at +0, 0.741 at +1, 0.700 at +2, 0.673 at +3, 0.630 at +4. The
  first week ahead costs 0.06 again. +4 fell 0.04 below +3; in GW16 the two were level.

### The decisions

**GW17.** Emersonn → Calvert-Lewin, free transfer: 2 points against 0. Emersonn was at 58%
availability and did not play. `plan_gw16` had Rudoni → Ødegaard for GW17. The re-plan sold
Emersonn instead, and Rudoni's sale moved to GW18. Ødegaard scored 6, and Rudoni did not play.

The triple captain held back in GW16 was played on Haaland, top of the pool at 6.22 xP. He scored
12, so 36, and the chip added 12 against 6.2 forecast. `ep_next` would also have captained him
(8.4). The fielded XI was the model's best XI from the 15, forecast 54.5 with Haaland as a normal
captain, or 60.7 tripled. Actual 63 against a 60 average.

Haaland (36) and De Cuyper (10) carried the week. The other nine starters scored 17 between them.
The misses were Groß (4.88 xP, 3), Gibbs-White (4.60, 2), Calvert-Lewin (4.45, 2), Gabriel
(4.42, 2), Silva (4.29, 2) and Gomez (4.23, 2). On the bench, Kinsky scored 10, Ajayi 4 and
Tavernier 2. Rudoni did not play. That left 16 points on the bench. Best XI from the 15 in
hindsight, with Kinsky, Ajayi and Tavernier in and Haaland tripled: 75.

No `records/gw17` was written: the advisor run on 26 December saved `plan_gw17` and the pool log
only, so the GW17 chip advice is not on file. The triple captain was the advisor's call
(confirmed after the week), so GW17 followed the advice in full.

**Plan churn.** From `plan_gw16` to `plan_gw17`: the GW17 move changed from Rudoni → Ødegaard to
Emersonn → Calvert-Lewin. That drops GW18's Emersonn → Barry. Rudoni is now sold in GW18, for
Szoboszlai, not Ødegaard. Szoboszlai scored 10 in GW17. Tavernier → Wirtz (GW19) became
Gibbs-White → Wirtz (GW21). Muharemović → Jacquet (GW20) became Ajayi → Jacquet. One move is
new: Raya → Trafford (GW19).

## Files

| File | What it is |
|---|---|
| `outputs/forecast_log/pool_gw<NN>_<season>.json` | Forecast for every player, every horizon week. Generated; archived to S3. |
| `outputs/snapshots/bootstrap_gw<NN>_<season>_<utc>.json.gz` | The API payload the run planned from. Generated; archived to S3. |
| `records/gw<NN>_<season>.json` | The decision: XI, captain, transfers, counterfactuals. Hand-written; committed. |
| `records/plan_gw<NN>_<season>.json` | The planned transfers for every week of the horizon (only week one is executed; the rest record why), and from GW14 the `advice` for the deadline: captain, vice, XI, bench and chip, with xP. Generated; committed. |
| `calibrate.py` | Scores every pool log against actuals. |
| `score.py` | Scores one week's decision, and flags if the fielded XI differed. |

`pool_gw04_2026-27.json` was generated retrospectively on 2026-09-18 with `--gameweek 4
--horizon 1` to prove the pipeline before GW5 was played. It is a legitimate out-of-sample
forecast — `known_through_gameweek` is 3 — not a fit to a known result.
