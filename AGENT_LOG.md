# Agent log

Coding agent: Claude Code.

## Checkpoint 1

**Instruction:** build the Checkpoint 1 retrieval baseline and push it to GitHub.

**Check:** ran the indexer with the original float model and with an int8 version, then scored both on the same 16 labelled queries. The int8 embeddings had drifted (cosine as low as 0.89), so speed alone was not enough to accept them.

**Decision:** use int8. Hit@1 stayed at 15/16, mean AP went from 0.891 to 0.880, and indexing fell from 153 s to 66 s (part of that from using more threads).

### Mistakes in the agent's work that checks caught

- Query cleaning mishandled "After X, find Y" and cut "standing before a door". Now unit tested.
- `requirements.txt` was missing `protobuf`. Found by running in a clean virtual environment.
- With mixed video shapes, blank padding tiles could outscore real ones. Found by indexing odd-sized clips; now unit tested.

The query labels were written by the agent from viewing the footage, before any model was run.

## Checkpoint 2

**Instruction:** run the frozen baseline first, explain one miss, predict the effect of one change, then build and test it.

**Check:** after adding close-ups, Q11 was still wrong. Tiles that had not changed gave different answers from Checkpoint 1, so the same crop was encoded in different batches. In int8 its vector changed (cosine about 0.97); in float32 it did not.

**Decision:** reverse the Checkpoint 1 choice and use float32. With close-ups, correct official answers went from 9 to 12, and indexing time from 254 s to 801 s.

**Also checked:** the new regression test was run with the fix removed, and it failed as it should.

## Checkpoint 3

**Instruction:** add a NOT_FOUND answer, choose the rule on calibration queries only, and evaluate it separately.

**Check:** the first rule was run on the official queries. It lost 4 correct answers to reject 2 absent requests. BLIP scored an empty gym floor 0.97 for "a cyclist riding across the wooden floor of the gym".

**Decision:** do not ship it. Check the subject and each named object separately, write 28 more calibration queries, commit the new rule, and only then open the test half. The final rule was not changed after that, although Q07 suggested an improvement.
