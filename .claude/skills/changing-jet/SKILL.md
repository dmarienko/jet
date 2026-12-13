---
name: changing-jet
description: Use when changing the jet library's own code (src/jet/...): adding a method, field, step, tactic or argument, fixing an engine or evaluation bug, speeding it up, or when its owner asks for a new feature or spelling.
---

# Changing jet

## Overview

jet must give the fills of the Qubx runs it reproduces. A change is done when the parity check passes, the spelling is
one its owner agreed, and the docs say what was built. Logic is never changed to bring numbers closer to a
reference without a Qubx check behind it.

## Before writing code

1. **Look for an existing way.** `README.md` ("Built so far") and `docs/chain.md`. Example: pandas' `pct_change` is
   already `x.ret(length)` (docs/chain.md) - adding the name is a question, not a task.
2. **Agree the spelling.** A name the owner wrote in the request is agreed. Any other new or renamed public
   name, argument or data type: show him the variants with their tradeoffs and wait; do not implement a guess and ask
   afterwards. In a request with both kinds, build the agreed part and ask about the rest. Behaviour beyond the name
   (NaN, zeros, what a value means as a signal) follows the library the method mirrors; say it in the message.
   Record what was built in `docs/chain.md` as a design point: a section named by what it builds (no names or dates
   in the heading); proposals go under "Chosen, not yet agreed".
3. **Public entry points** are a class's staticmethod exported in `src/jet/__init__.py` (`load = Loader.load`,
   `logo = Banner.show`), not module-level functions.

## While changing

- Check the behaviour against what it follows (pandas, numpy, or a Qubx simulation of the same strategy), not against
  itself; a test must fail without the change.
- A new value method also has to work over run values (`jet.runvalues`, the numba code it generates for
  `portfolio.*` / `position.*`), or raise there naming what is not built.
- Nothing in jet names private projects: the private-names check of the parity script finds nothing.
- Style: `dict` / `list` / `X | None` annotations (no `typing` except `Any`), comments start with `# - `, docstring
  quotes on their own lines. `uv run ruff check <changed files>` (the demo notebook has an old error); do not
  reformat lines you did not change (tests align comments by hand).

## Done means

```bash
uv run pytest -q                                      # - while working, from the repo root
bash ~/projects/jet-cases/scripts/parity.sh <label>   # - after each change; runs on ~/devs/jet: bring a worktree's change there first
```

parity.sh must show: all tests pass, every private strategy comparison with 0 differences and its expected fills,
case 1's expected trades, private names "none". Then:

- `docs/chain.md`: what was built, the agreement, and the test that checks it.
- `README.md` "Built so far": the spelling in its table or list.
- Commit and push only when the owner says so; no attribution lines in the message.

## Common mistakes

| Mistake | Instead |
|---|---|
| Implementing a requested name that duplicates an existing one | Point to the existing spelling and ask |
| Asking about the spelling after building it | Ask first; build after the answer |
| Only `pytest` | `parity.sh`: the private strategy comparisons are where a jet change shows |
| A test comparing the new code with a copy of itself | Compare with pandas / numpy / Qubx |
| Committing because the work is finished | Wait for "commit" |
