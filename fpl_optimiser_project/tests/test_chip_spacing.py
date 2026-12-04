"""Chips in a half with no doubles or blanks: spaced out, and none left to expire.

One chip can be played a week. Counting only the calendar, every threshold fell to zero in GW19
and one chip was played while the rest expired. And the free hit was only ever played into a
blank, so in a half without one it was never played at all.
"""

from __future__ import annotations

from fpl_optimiser.backtest.chips import FREE_HIT_THRESHOLD, Chip, ChipState, choose_chip

SEASON = list(range(1, 39))

# What GW13-19 of 2026-27 offered: flat, nothing like a double gameweek.
FLAT = {
    "bench_expected_points": 10.0,
    "captain_expected_points": 6.0,
    "squad_with_fixtures": 15,
    "wildcard_gain": 3.5,
    "free_hit_gain": 4.0,
}


def _play_half(first: int, last: int, state: ChipState, **week) -> dict[int, Chip]:
    played = {}
    for gameweek in range(first, last + 1):
        chip = choose_chip(gameweek, SEASON, state, **week).chip
        if chip is not None:
            state.play(chip, gameweek)
            played[gameweek] = chip
    return played


def test_a_flat_half_plays_every_chip_that_can_be_forced_one_week_apart() -> None:
    played = _play_half(13, 19, ChipState(), **FLAT)
    assert played == {
        16: Chip.BENCH_BOOST,
        17: Chip.TRIPLE_CAPTAIN,
        18: Chip.FREE_HIT,
        19: Chip.WILDCARD,
    }


def test_the_wildcard_keeps_its_floor_until_the_last_chance() -> None:
    state = ChipState()
    _play_half(13, 18, state, **FLAT)
    assert state.available(Chip.WILDCARD, 19)


def test_one_chip_in_hand_still_waits_for_the_calendar() -> None:
    state = ChipState()
    for chip in (Chip.WILDCARD, Chip.FREE_HIT, Chip.TRIPLE_CAPTAIN):
        state.play(chip, 5)
    # Three weeks from expiry, with nothing else to fit in: hold out for a better bench.
    assert choose_chip(16, SEASON, state, **FLAT).chip is None
    assert choose_chip(19, SEASON, state, **FLAT).chip is Chip.BENCH_BOOST


def test_a_free_hit_without_a_blank_needs_a_big_gain_early() -> None:
    state = ChipState()
    quiet = {**FLAT, "bench_expected_points": 0.0, "captain_expected_points": 0.0}
    assert choose_chip(6, SEASON, state, **quiet).chip is None
    big = {**quiet, "free_hit_gain": FREE_HIT_THRESHOLD + 1}
    assert choose_chip(6, SEASON, state, **big).chip is Chip.FREE_HIT


def test_the_free_hit_still_rescues_a_blank_without_a_gain_figure() -> None:
    decision = choose_chip(
        29,
        SEASON,
        ChipState(),
        bench_expected_points=2.0,
        captain_expected_points=2.0,
        squad_with_fixtures=6,
        wildcard_gain=0.0,
    )
    assert decision.chip is Chip.FREE_HIT
