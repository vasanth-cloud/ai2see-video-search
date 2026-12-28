# Checkpoint 4 report: repeated search and event order

**In short:** before/after questions now use evidence from the whole video. Searches skip the slowest check when it cannot change the answer, which cuts the average query by 18% and never changed a decision. The median query is no faster. Public answers stay at 14 of 24 correct.

## Measurements

Same laptop CPU (4 cores, 8 threads), index, 24 queries and image sizes for both. Baseline: tag `checkpoint-3`.

| | Baseline | Final |
|---|---|---|
| Warm query, median | 5,156 ms | 5,110 ms |
| Warm query, p95 | 5,526 ms | 5,439 ms |
| Warm query, mean over the 24 queries | 4,921 ms | **4,050 ms** |
| Queries that run the slowest model | 22 of 24 | 16 of 24 |
| Cold start, Q01 (3 runs) | 19.1 to 20.7 s | **12.1 to 13.9 s** |
| Cold start, Q11, which needs every model | not timed | 15.7 to 16.0 s |

| Index | |
|---|---|
| Frames indexed | 240 (4 minutes at 1 fps), 3,299 encoded crops |
| Build time | 773 s, plus 4 s to load the model |
| Size on disk | 92 MB: 87 MB of frames, 5 MB of vectors |

- **Warm:** one unmeasured pass, then three passes of all 24 queries, each timed alone (72 timings). Text encoding, ranking, reading the frame and verification are included.
- **Cold:** a new process from launch to exit. The operating system may still hold model files in memory, so a first run after a reboot is slower.
- **Caching:** models and vectors stay in memory. No query, answer or image feature is cached, so repeated queries do the full work.
- Raw data: `results/cp4_baseline_bench.json`, `results/cp4_final_bench.json`. Script: `scripts/benchmark.py`.

## The speed change

**Bottleneck:** verification takes about 5 of the 5.2 seconds: BLIP about 1 s for each of two views, OWLv2 about 3 s. Before, both always ran, except that OWLv2 is skipped when a question names no object.

**Change:** the decision is a weighted sum of model outputs that lie between 0 and 1. After each BLIP view, the lowest and highest possible totals are computed. If both fall on the same side of the cut-off, checking stops. OWLv2 is loaded only when first needed.

**Effect on answers:** none. The early and full checks gave the same decision on all 145 labelled queries, and a unit test covers 3,000 random cases. **The cost is weaker evidence:** a query that stops early reports a bound ("at least 0.62") and no object scores. `--full-check` restores them.

**Why the median did not move:** two thirds of the queries are close calls that still need every model. Those take as long as before.

## Event order

A question is split into the wanted event and the event it is ordered by. Both are scored on every frame. The second event is placed at its best moment in each video, and frames on the correct side of it are preferred. The result is the time of the wanted event.

| Right moment, ranking only | Order ignored | Order used |
|---|---|---|
| Tuning questions | 6 of 9 | 7 of 9 |
| First sealed set | 0 of 8 | 5 of 8 |
| **Second sealed set** | 5 of 10 | **9 of 10** |

The first rule scored 4 of 8 on the first sealed set. It was replaced after those results were seen, so only the second set, written before the new rule was run on it, is a fair test. With verification it gets 9 of 11 right, including one order that never happened.

## Two failures

**Q21, V2 at 40.0 s:** "a pedestrian wearing dark clothes, visible to the **left** of the red SUV". The answer shows the right pedestrian and car, but the pedestrian is on the right. They are on the left from 46.3 s. The model scores left and right almost the same, and BLIP was certain (1.00) because it is only asked about the pedestrian. *Next step:* compare the positions of the two detected objects.

**Q24, V3 at 52.0 s:** "the dark-clothed person walking left across the open gym floor". The second is right, but the answer is `NOT_FOUND`. The best crop shows the person in light blue at the drinks table, not the dark-clothed one in the middle of the floor, so the check rejects it. The right time was partly luck. Q23 fails the same way. *Next step:* check several crops of the frame, not only the best one.

Also wrong: Q22 returns 17.0 s, about 0.7 s before the bus reaches the lift. Q07, Q11 and Q17 are real matches that are rejected, Q18 is a false match, and Q12 and Q19 return the wrong moment.

## A suggestion that was rejected

The agent proposed int8 versions of both checking models to speed up every query. On 8 queries this saved about a quarter of the time, but the evidence moved: one detector score fell from 0.43 to 0.27, and with full int8 another rose from 0.16 to 0.48. The skip rule saves less but changes no decision, so it was kept instead.

## Predictions, committed before the change (`449b758`)

| Prediction | Outcome |
|---|---|
| Decisions stay identical | Correct, 145 of 145 |
| About half the queries skip OWLv2 | Too high: 8 of 24, of which 2 already did |
| p95 hardly moves | Correct, and neither does the median |
| Q22 and Q23 move to the right moment, Q21 stays wrong | Q22 no; Q23 yes, but it is then rejected; Q21 correct |

## Limits

- Labels were written by the agent from viewing the footage. The order questions come from the same four videos.
- Each event is placed at one moment per video. If it happens several times, only the clearest one counts.
- The clause itself is not verified: "after an elephant leaves" is not rejected for the missing elephant.
