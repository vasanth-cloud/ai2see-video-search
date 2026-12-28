# Changelog

## Checkpoint 1

- Semantic search baseline: SigLIP B/16, 1 fps, whole frame plus 12 tiles.
- Unchanged tiles are skipped and the image encoder runs in int8 on CPU.
- Command words and before/after clauses are removed from queries.
- Contact sheet, labelled evaluation set and unit tests.
