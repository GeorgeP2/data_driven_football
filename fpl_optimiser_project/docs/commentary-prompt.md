# League commentary prompt

Write the gameweek commentary for each mini-league page, one file per league:
`commentary/<league>/gwNN.md`. The pages are banter between friends, so a neutral recap is wrong.

## Before writing

- Check that FPL shows the gameweek as `finished` and `data_checked`. Anything written earlier is a
  provisional draft: say so, then re-export and recheck every number once the week is final.
- Take the numbers from `outputs/league_pages/<league>.json` → `data.gameweeks`, `data.managers`,
  `data.season_transfers` and `data.insights`.
- Read the last two or three write-ups, for the voice and for jokes worth calling back to.

## What goes in

- **Lowest score of the week:** a proper roasting.
- **Top score of the week:** mild praise, unless it's the repo owner.
- **Bottom of the league:** a roast.
- **Win chance:** praise anyone up by more than 10 percentage points and roast anyone down by more
  than 10. Use points, not relative change: 20% to 31% counts, 20% to 22% doesn't.
- **Everyone:** score, captain, chip, transfers net, hits, bench, position, gap to the leader and win
  chance, where they say something.

## Drama

In a week with big moves:

- Open with a short paragraph on the biggest ones: records, position changes, collapses, gaps closing.
- Tell the week as a story, in order of what mattered most, and pair managers whose weeks contrast.
- Keep all the roasts, praise and facts above.

In a quiet week, skip the opening and go in the usual order: lowest score, top score, everyone else,
bottom of the league last. Don't force drama that the numbers don't show.

## Rules

- Rest every joke on a real number. Check every comparison ("the most", "first time since", "more than
  the others combined") against the data.
- The transfers net covers all 15 players, so don't call it beating their own squad. Say whether a
  figure is before or after hits.
- Describe what happened. No advice, forecast points, or what anyone needs to catch up.
- Plain paragraphs, with `**bold**` for managers' names and no other markup.
- Real names belong only in `commentary/`, which is git-ignored. Keep them out of this file.
