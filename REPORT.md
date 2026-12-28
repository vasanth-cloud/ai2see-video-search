# Checkpoint 4 report: repeated search and event order

## Prediction, written before the code was changed

The frozen Checkpoint 3 code (tag `checkpoint-3`) answers 14 of the 24 public queries correctly. All four new ones fail: Q21 and Q22 return a wrong moment, Q23 and Q24 are rejected. A warm query takes 5.2 s (median), nearly all of it in the two checking models.

**Bottleneck chosen:** verification in repeated search. **Change:** run BLIP first and skip OWLv2 when no possible detector score could change the decision.

1. Decisions stay identical, because a skipped check could not have changed them.
2. Queries where OWLv2 is skipped take about 2 s. How many those are is unknown; my guess is half.
3. Queries that need both models stay at about 5 s, so p95 hardly moves.

**Event order:** score both events in the question and compare them along each video's timeline.

4. Q22 (bus in front of the lift) and Q23 (upright again) move to the right moment. Q21 stays wrong: it depends on "left of", not on order.
