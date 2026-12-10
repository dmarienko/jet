"""
Risk blocks on the engine: the per-symbol checks of Exit and TimeExit that the tactics call.

Each check says what a block does on one symbol at one decision. The tactic then closes the position with its own
orders. The blocks are read from arrays a tactic's rules hold:

  1. Exit blocks: `exit_when` (blocks, bars, symbols), true where the condition holds, already read only at each block's
     `every`. `exit_block` (ns) is the time new positions of the block's sides stay blocked after its condition held,
     the decision where it held included (-1: not blocked at all).
     `exit_side` (blocks, 2) is 1 where the block applies to longs and to shorts.
  2. TimeExit blocks: `time_after` (ns) is the position age at which each acts, the blocks closing part listed first.
     `time_part` is the fraction of the position each closes, 1.0 for all of it. `time_side` is as `exit_side`.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def exit_hit(exit_when, exit_block, exit_side, blocked_until, k, c, t, side):
    """
    Applies the Exit blocks whose condition holds on symbol c at bar k, at decision time t.

      1. New positions of each such block's sides are blocked until t plus its block time, or later if already so.
      2. Returns True when one of them applies to `side`, the side of the position held (0 long, 1 short, -1 none).

    `blocked_until` (symbols, 2) is the tactic's: the time until which new positions of each side are blocked.
    """
    hit = False
    for e in range(exit_when.shape[0]):
        if exit_when[e, k, c]:
            for x in range(2):
                if exit_side[e, x] == 1:
                    blocked_until[c, x] = max(blocked_until[c, x], t + exit_block[e])
            if side >= 0 and exit_side[e, side] == 1:
                hit = True
    return hit


@njit(cache=True)
def time_exit(time_after, time_part, time_side, time_done, c, age, side):
    """
    Fraction of symbol c's position a TimeExit closes now, the position held on `side` for `age` ns. 0.0 for none.

      1. The first block closing part of the position, not acted yet, whose age is reached. It is marked as acted in
         `time_done` (symbols, blocks), which the tactic clears when a new position starts.
      2. Else 1.0, when a block closing all of the position has its age reached.

    A tactic calls it again after closing part, until it gives 0.0 or 1.0.
    """
    for j in range(len(time_after)):
        if time_part[j] < 1.0 and time_done[c, j] == 0 and time_side[j, side] == 1 and age >= time_after[j]:
            time_done[c, j] = 1
            return time_part[j]
    for j in range(len(time_after)):
        if time_part[j] >= 1.0 and time_side[j, side] == 1 and age >= time_after[j]:
            return 1.0
    return 0.0


@njit(cache=True)
def time_due(time_after, time_part, time_done, c, started):
    """
    Time (ns) when the next TimeExit block acts on symbol c, whose position started at `started`.

    Blocks closing part of the position act once, so those already acted are left out. int64's largest for none.
    """
    due = np.iinfo(np.int64).max
    for j in range(len(time_after)):
        if time_part[j] >= 1.0 or time_done[c, j] == 0:
            due = min(due, started + time_after[j])
    return due
