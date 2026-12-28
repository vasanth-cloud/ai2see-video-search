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
