# Changelog

## Checkpoint 4

- Before/after clauses are now used to choose the moment. They were dropped before.
- Verification stops early when the decision is certain, and OWLv2 is loaded only when needed. `--full-check` turns this off.
- `--details` also reports whether a confidence is exact or a bound.
- Added `scripts/benchmark.py`, `scripts/evaluate_order.py`, 32 labelled order questions and `REPORT.md`.
- The index format is unchanged. Checkpoint 3 indexes still work.

## Checkpoint 3

- Search answers `NOT_FOUND` when the best frame does not hold up. OWLv2 and BLIP check the winning frame.
- The index now stores the sampled frames. Checkpoint 2 indexes must be rebuilt.
- New search options: `--no-reject`, `--min-confidence` and `--details`.
- Labels are split into calibration, test and official queries. Added `scripts/evaluate_rejection.py`.

## Checkpoint 2

- Added close-up crops of moving things, with extra crops where people stand close together.
- Image encoder now runs in float32 by default. The int8 version from Checkpoint 1 changed vectors depending on the batch. A more accurate mixed mode is available with `--precision mixed`.
- New index format. Checkpoint 1 indexes must be rebuilt.
- `--tile-weight` is now `--crop-weight`; `--int8` is now `--precision`.
- Added held-out queries, a before/after ranking comparison and tests for the Q11 failure.

## Checkpoint 1

- Semantic search baseline: SigLIP B/16, 1 fps, whole frame plus 12 tiles.
- Unchanged tiles are skipped and the image encoder runs in int8 on CPU.
- Command words and before/after clauses are removed from queries.
- Contact sheet, labelled evaluation set and unit tests.
