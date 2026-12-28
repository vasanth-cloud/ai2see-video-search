# Agent log

Coding agent: Claude Code.

**Instruction:** build the Checkpoint 1 retrieval baseline and push it to GitHub.

**Check:** ran the indexer with the original float model and with an int8 version, then scored both on the same 16 labelled queries. The int8 embeddings had drifted (cosine as low as 0.89), so speed alone was not enough to accept them.

**Decision:** use int8. Hit@1 stayed at 15/16, mean AP went from 0.891 to 0.880, and indexing fell from 153 s to 66 s (part of that from using more threads).

## Mistakes in the agent's work that checks caught

- Query cleaning mishandled "After X, find Y" and cut "standing before a door". Now unit tested.
- `requirements.txt` was missing `protobuf`. Found by running in a clean virtual environment.
- With mixed video shapes, blank padding tiles could outscore real ones. Found by indexing odd-sized clips; now unit tested.

The query labels were written by the agent from viewing the footage, before any model was run.
