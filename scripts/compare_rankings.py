"""Show how the same frames ranked before and after a change.

    python scripts/compare_rankings.py --before index_cp1 --after index --videos videos \
        --queries Q10 Q11 Q12 Q13 --out results/ranked_frames

For each query: the top 4 frames of each version, with the rank both versions gave them.
Green = inside a labelled span. Also writes a Markdown table. Reads Checkpoint 1 indexes too.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsearch.encoder import Encoder
from vsearch.index import Index
from vsearch.search import clean, frame_scores
from vsearch.video import crop_boxes


def load(folder):
    """Return (ids, video, times, score function giving scores and best box per frame)."""
    folder = Path(folder)
    if (folder / "crops.npy").exists():
        ix = Index(folder)

        def score(q):
            s, best = frame_scores(ix, q)
            return s, ix.crops[best, 3:]
        return ix.ids, ix.video, ix.times, score
    # Checkpoint 1 layout: [frames, whole frame + tiles, dim]
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    emb, times, video = (np.load(folder / f"{n}.npy") for n in ("embeddings", "times", "video"))
    boxes = [crop_boxes(v["width"], v["height"], meta["tile_rows"]) for v in meta["videos"]]

    def score(q):
        sims = np.where(emb.any(-1), emb.astype(np.float32) @ q, -np.inf)
        best = sims[:, 1:].argmax(1) + 1
        return 0.25 * sims[:, 0] + 0.75 * sims[np.arange(len(sims)), best], np.array(
            [boxes[v][b] for v, b in zip(video, best)])
    return [v["id"] for v in meta["videos"]], video, times, score


p = argparse.ArgumentParser()
for name in ("before", "after", "videos", "out"):
    p.add_argument("--" + name, required=True)
p.add_argument("--queries", nargs="+", required=True)
p.add_argument("--labels", default="dev/labels.json")
a = p.parse_args()
labels = {l["id"]: l for l in json.loads(Path(a.labels).read_text(encoding="utf-8"))}
(ids, video, times, before), (ids2, video2, times2, after) = load(a.before), load(a.after)
if ids != ids2 or not np.array_equal(video, video2) or not np.allclose(times, times2):
    raise SystemExit("The two indexes do not contain the same frames")
enc = Encoder("siglip-b16", "text")
SIZE, FONT, TOP = 250, cv2.FONT_HERSHEY_SIMPLEX, 4
rows, md = [], ["| Query | Frame | Correct | Rank before | Rank after |", "|---|---|---|---|---|"]

for qid in a.queries:
    lab, q = labels[qid], enc.texts([clean(labels[qid]["text"])])[0]
    (s1, b1), (s2, b2) = before(q), after(q)
    o1, o2 = np.argsort(-s1, kind="stable"), np.argsort(-s2, kind="stable")
    r1, r2 = np.argsort(o1) + 1, np.argsort(o2) + 1
    cells = []
    for i, box in [(i, b1[i]) for i in o1[:TOP]] + [(i, b2[i]) for i in o2[:TOP]]:
        good = ids[video[i]] == lab["video_id"] and any(s <= times[i] <= e for s, e in lab["spans"])
        cap = cv2.VideoCapture(str(next(Path(a.videos).glob(ids[video[i]] + ".*"))))
        cap.set(cv2.CAP_PROP_POS_MSEC, times[i] * 1000)
        frame = cap.read()[1]
        x0, y0, x1, y1 = (int(v) for v in box)
        pic = cv2.resize(frame[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        colour = (60, 170, 60) if good else (60, 60, 200)
        cv2.rectangle(pic, (0, 0), (SIZE - 1, SIZE - 1), colour, 6)
        bar = np.full((44, SIZE, 3), 32, np.uint8)
        cv2.putText(bar, f"{ids[video[i]]} @ {times[i]:.0f}s", (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"rank {r1[i]} -> {r2[i]}", (6, 37), FONT, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(np.pad(np.vstack([bar, pic]), ((0, 0), (0, 6), (0, 0))))
    for i in dict.fromkeys([*o1[:TOP], *o2[:TOP]]):
        good = ids[video[i]] == lab["video_id"] and any(s <= times[i] <= e for s, e in lab["spans"])
        md.append(f"| {qid} | {ids[video[i]]} at {times[i]:.0f} s | {'yes' if good else 'no'} | {r1[i]} | {r2[i]} |")
    gap = np.full((SIZE + 44, 20, 3), 255, np.uint8)
    row = np.hstack(cells[:TOP] + [gap] + cells[TOP:])
    head = np.full((56, row.shape[1], 3), 255, np.uint8)
    cv2.putText(head, f"{qid}  {lab['text']}", (6, 20), FONT, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(head, "Top 4 before", (6, 46), FONT, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(head, "Top 4 after", (TOP * (SIZE + 6) + 26, 46), FONT, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    rows += [head, row]
cv2.imwrite(a.out + ".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
Path(a.out + ".md").write_text("# Ranks of the same frames before and after\n\n" + "\n".join(md) + "\n", encoding="utf-8")
print("wrote", a.out + ".jpg and .md")
