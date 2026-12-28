# Checkpoint 1 notes

## Measurements

| | |
|---|---|
| Model | `google/siglip-base-patch16-224`, revision `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed` |
| Precision | Image encoder int8 (dynamic quantization), text encoder float32 |
| Device | Laptop CPU, 4 cores / 8 threads |
| Frames processed | 120 (60 per video) |
| Crops encoded | 1,088 of 1,560; the rest were unchanged |
| Index size | 2.4 MB |
| Indexing time | 121 s for 2 minutes of video, plus 6 s to load the model |
| Warm query latency | 91 ms and 121 ms median in two runs, 126 ms worst (5 queries each, text encoding included) |

Timings come from single runs on a laptop with other programs open.

## Sampling

One frame per second. The shortest official event, the bus crossing, lasts about 9 s, so it gets about 9 chances to be seen. Cost grows in line with the sampling rate. The risk is an event shorter than a second; `--fps` raises the rate. Timestamps come from the container rather than frame number / fps, and a unit test checks them against pixel content.

## Experiments

16 queries (5 official, 11 added), labelled by viewing the footage before any model was run. Average precision (AP) is over all frames. Five of the 16 are true for all or nearly all of one video, so hit@1 is lenient.

Model choice, at 0.5 fps with cleaned text and tile weight 0.75:

| Model | Hit@1 | Mean AP | Indexing |
|---|---|---|---|
| CLIP ViT-B/32 (LAION) | 15/16 | 0.852 | 45 s |
| CLIP ViT-B/16 (OpenAI) | 14/16 | 0.822 | 162 s |
| **SigLIP B/16** | 15/16 | **0.891** | 153 s |
| SigLIP 2 B/16 | 14/16 | 0.870 | 152 s |
| **SigLIP B/16, int8** | 15/16 | 0.880 | **66 s** |

The int8 run also used 8 threads instead of 4, so its speed-up is not from int8 alone. In a separate 4-thread benchmark int8 took 110 ms per crop against 262 ms.

Parts of the final system, at 1 fps:

| Variant | Hit@1 | Mean AP |
|---|---|---|
| Whole frame only, raw text | 12/16 | 0.750 |
| Whole frame only, cleaned text | 14/16 | 0.796 |
| Tiles, raw text | 15/16 | 0.825 |
| **Tiles, cleaned text (final)** | 15/16 | **0.872** |

Skipping unchanged tiles saved 26% of the crops at 0.5 fps. With CLIP B/32 the final setting scored 0.852 with it and 0.848 without.

**Caution:** the model, tile weight and precision were all chosen on these 16 queries from two videos. Differences of 0.01 to 0.02 AP are not meaningful, and results on new footage may be lower.

## A surprising result: Q05

"Show a pedestrian walking left across the foreground after the bus and bicycle are gone."

With the raw text and whole frames only, the top result was the **cyclist** at 34 s.

**Explanation:** the model responds to objects that are named and ignores that they should be gone. **Test:** change only the text and compare the two frames under the final scoring.

| Text | Cyclist, 34 s | Pedestrian, 58 s |
|---|---|---|
| Full question | 0.1278 | 0.1272 |
| "a pedestrian walking left across the foreground" | 0.0865 | **0.1226** |
| "the bus and bicycle are gone" | **0.1112** | 0.0832 |
| "a pedestrian walking **right** across the foreground" | 0.0875 | 0.1222 |

Rows 2 and 3 support the explanation, which is why the clause is removed. Row 4 shows a second problem: left and right score almost the same, so a single frame does not capture direction. The Q05 answer is right, but the system did not check either direction or order.

## Known limitations

- **Order is ignored.** Before/after clauses are dropped, not enforced.
- **Direction is ignored**, as shown above.
- **No "not found" answer.** Every query returns its best frame.
- **Partly hidden objects.** The one miss, "a person walking behind a red SUV", returns 40.0 s, when the person is beside the SUV; the label starts at 40.5 s.
- **Tile edges can cut objects.** In Q04 the best tile cuts the seated person in half; the answer is still correct.

# Checkpoint 2 notes

## Prediction, written before the pipeline was changed

The frozen Checkpoint 1 code (tag `checkpoint-1`) was run on all four videos first. It answers 9 of the 13 official queries correctly and misses Q10 to Q13. Results: `results/cp1_baseline.json` and `results/cp1_baseline.jpg`.

**The miss examined: Q11**, "a person in a black jacket, green shoes and a high bun bending over a bag on the floor". The baseline returns V1 at 59 s, a woman in a black jacket walking. The right moment is V4, about 26 to 35.5 s.

**Why:** the bending person is small inside a 540 px tile, which is then shrunk to 224 px. Similarity to the question for crops of different sizes, centred by hand:

| Crop | 540 px | 360 px |
|---|---|---|
| Correct moment, V4 at 30 s | 0.096 | **0.108** |
| Baseline's choice, V1 at 59 s | **0.123** | 0.080 |

**The change:** add closer crops, centred on whatever moves, plus fine tiles of the still background.

**Predictions:**

1. Q11 moves to the correct moment.
2. Q13 may be fixed, but the margin is thin (0.130 against 0.123 for sitting).
3. Q10 and Q12 stay wrong. They depend on "left of" and "reaching"; the wrong moment still scores higher at 360 px.
4. Q08's best crop moves from the chairs onto the dispensers.
5. Indexing takes 1.5 to 2 times as long.

Everything above this line was committed before the change (commit `fa5f412`).

## Result

| | Before | After |
|---|---|---|
| Official queries correct (13) | 9 | **12** |
| Official mean AP | 0.70 | **0.84** |
| Extra queries correct (11) | 9 | 10 |
| Held-out queries correct (8) | 4 | 4 |
| Held-out mean AP | 0.48 | 0.54 |
| Indexing, 4 minutes of video | 254 s | 801 s |
| Crops encoded | 2,035 | 3,299 |
| Index size | 4.8 MB | 5.2 MB |
| Median warm query | 135 ms | 147 ms |

Q10, Q11 and Q13 are fixed. Q12 is still wrong. The same frames, with their ranks before and after, are in `results/cp2_ranked_frames.jpg` and `.md`.

Q13 is a close call: at the returned 9.0 s the person is only starting to rise. The label starts at 8.9 s, and the movement is unmistakable by 9.65 s.

**The held-out queries show no gain in correct answers.** They were written before any Checkpoint 2 result and settings were not chosen on them, although their scores were visible during the comparisons. Settings were chosen on the official queries, so 12/13 is probably optimistic for new footage.

## What caused the improvement

The first version of the change did **not** fix Q11. The clue was that identical crops gave different answers in two int8 runs. Dynamic int8 sets its scale from the whole batch, so a crop's vector depended on what it was encoded with:

- the same crop in different batches: cosine about 0.97 (float32: 1.00)
- int8 against float32: cosine about 0.91

Correct and wrong answers often differ by about 0.01, so this was enough to reorder them. Separating the two causes:

| | Tiles only | Tiles and moving close-ups |
|---|---|---|
| int8 | 9/13, AP 0.71 | 9/13, AP 0.73 |
| float32 | 10/13, AP 0.77 | **12/13, AP 0.84** |

The full gain needs both changes. Accepting int8 in Checkpoint 1 on the strength of 16 easier queries was a mistake.

## Predictions checked

1. **Q11 fixed:** yes, but only after int8 was also replaced. Close-ups alone failed.
2. **Q13 might be fixed:** yes, narrowly.
3. **Q10 and Q12 stay wrong:** half right. Q10 was fixed, because a close-up shows the person beside the chairs, not behind them. Q12 still fails.
4. **Q08's crop moves to the dispensers:** yes.
5. **1.5 to 2 times the indexing time:** wrong, it is 3.2 times. The close-ups cost about what was expected; float32 was not part of the plan.

## Earlier queries

Q01 to Q05 are all still correct. AP fell for Q02 (1.00 to 0.94) and Q03 (0.93 to 0.84) and rose for Q05 (0.59 to 0.91). For Q02 and Q03, extra crops give other frames more chances to score well.

## Tried and rejected

| Idea | Result |
|---|---|
| Fine tiles of the still background | Official queries dropped from 12 to 11 correct |
| Partly int8 encoder (`--precision mixed`) | 509 s, but 11/13. Kept as an option |
| Rechecking the top 10 with BLIP image-text matching | Tested on Q10, Q11, Q12 and H04: broke Q10 and Q11, fixed neither other query, about 1 s per image |

float32 is the default because it is more accurate on the official queries and gives the same vector for a crop whatever else is in the batch.

## Still wrong

- **Q12** returns 53 s, when the person stands at the table just before reaching. The correct 43 s frame is now ranked 2nd, up from 36th. A single frame of "standing by" and "reaching" look very alike to this model.
- **Q07** returns a correct frame, but its best crop shows the cars, not the hydrant.
- **Moving cameras** are not handled: close-ups assume a fixed camera.

# Checkpoint 3 notes: returning NOT_FOUND

## Result

| | Checkpoint 2 | Checkpoint 3 |
|---|---|---|
| **Official queries (16 present, 4 absent)** | | |
| Right moment returned | 14 of 16 | 11 of 16 |
| Absent requests rejected | 0 of 4 | 3 of 4 |
| Correct overall | 14 of 20 | 14 of 20 |
| **Test half (15 present, 15 absent)** | | |
| Right moment returned | 12 of 15 | 10 of 15 |
| Absent requests rejected | 0 of 15 | 7 of 15 |
| Correct overall | 12 of 30 | **17 of 30** |
| **Median warm query** | 0.13 s | 5.2 s |

- **False matches rejected:** Q14, Q16, Q20. **Still accepted:** Q18.
- **Genuine matches lost:** Q07, Q11, Q17.
- **Wrong moment before and after:** Q12, Q19.

Rejection pays off when many requests have no answer. When most do, as in the official 20, it breaks even. `--min-confidence` moves the balance and `--no-reject` turns it off. Every query is listed in `results/cp3_comparison.md`; full evidence is in `results/cp3_evaluation.txt` and `results/cp3_details.json`.

## The rule

Search works as before. Two slower models then check only the winning frame, and three signals are combined:

| Signal | Question it answers |
|---|---|
| Weakest object score (OWLv2 detector) | Is every named object there? |
| Subject match (BLIP) | Does "a person riding a bicycle" describe this picture? |
| Stand-out (SigLIP) | Is this match far above the archive's average for this question? |

`x = 3.72 x weakest object + 0.63 x subject logit + 1.24 x stand-out - 2.42`, and the answer is NOT_FOUND when x is below 0 (confidence below 0.5). Confidence is a score, not a calibrated probability.

## How it was chosen

A cut-off on the search score cannot work: the non-existent gym cyclist (Q14) scores 0.118 and the real backpack (Q06) scores 0.073.

Labels are in `dev/labels.json`:

- **calibration**, 59 queries: used to fit the weights and the cut-off.
- **test**, 30 queries: opened once, after the rule was committed (`2c5acf5`).
- **official**, 20 queries: never used for fitting. They were seen once earlier, when a first version was tried, so they are not a blind test. 28 of the calibration queries were written after that.

The goal was set before choosing: **keep at least 90% of genuine matches, then reject as many absent requests as possible.** Leave-one-out results on calibration:

| Signals | AUC | Absent rejected (of 29) while keeping at least 27 of 30 |
|---|---|---|
| Stand-out only | 0.62 | 5 |
| Object + BLIP whole question | 0.75 | 15 |
| Subject + stand-out | 0.78 | 12 |
| Object + subject | 0.77 | 16 |
| **Object + subject + stand-out** | 0.78 | **18** |

The table was read at fixed cut-off steps of 0.3. The gaps between the best rows are only a few queries, so another rule could do equally well on new data. On the test half the rule kept 13 of 15 genuine matches (87%), close to the goal, but rejected only 47% of absent requests against 62% in calibration.

## A first version that made things worse

The first rule used BLIP on the whole question plus the stand-out score. On the official queries it rejected 2 of 4 absent requests but lost 4 correct answers: 12 of 20, down from 14. BLIP was won over by the setting. "A cyclist riding across the wooden floor of the gym" scored 0.97 on a frame of empty gym floor. Asking about the subject alone gives 0.005.

## Tried and rejected

| Idea | Why |
|---|---|
| Swapping the colour in the question and comparing scores | Did not improve on the simpler rule in leave-one-out tests |
| Removing one detail and comparing scores | Worse than guessing (AUC 0.41) |
| Checking two frames instead of one | No better, twice the time |
| Detector at 960 px | About 10 s per query against 3 s at 640 px |

## Still wrong

- **Only the best crop and its surroundings are checked.** For Q07 the frame is right, but the best crop shows cars, so the detector never sees the hydrant. Checking the whole frame for small objects is the next thing to try. It was not added after seeing this result, because that would be tuning on the official queries.
- **Near-matches with one wrong detail** are the hardest: a red bus (the bus is white), a yellow hydrant and a green jacket were all accepted in the test half.
- **Actions** are barely checked. The objects can be right while the action is not.
- **Speed.** Each query takes about 5 s on a laptop CPU, almost all of it in the two checking models.

## Cost

Sampled frames are now stored in the index, so a match can be checked without the videos. That adds 87 MB for 4 minutes of video, and saving the frames takes about 3 s. The Checkpoint 2 vectors were reused, so the full index was not rebuilt; the complete index command was run on two short clips. The two checking models add about 1.5 GB of downloads.
