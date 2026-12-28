"""Turn a question into text for the encoder, score every frame, pick the best one."""
import numpy as np

from .index import MOVING, TILE, WHOLE
from .order import order_bonus, split_order
from .verify import named_objects, standout, subject


def clean(text):
    """The part of the question that describes the wanted frame."""
    return split_order(text)[0]


def frame_scores(index, q, crop_weight=0.75, kinds=(TILE, MOVING)):
    """Score every frame against one question vector.

    Returns (score per frame, row in index.crops of the best crop per frame).
    """
    frame, vector, kind = index.crops[:, 0], index.crops[:, 1], index.crops[:, 2]
    sims = (index.emb @ q)[vector]
    whole_rows = np.flatnonzero(kind == WHOLE)  # exactly one per frame, in frame order
    whole = sims[whole_rows]
    rows = np.flatnonzero(np.isin(kind, kinds))
    if len(rows) == 0 or crop_weight == 0:
        return whole, whole_rows
    rows = rows[np.lexsort((sims[rows], frame[rows]))]  # by frame, best crop last
    last = np.flatnonzero(np.diff(frame[rows], append=-1))
    best = whole_rows.copy()
    best[frame[rows[last]]] = rows[last]
    return (1 - crop_weight) * whole + crop_weight * sims[best], best


def answer(index, encoder, verifier, text, crop_weight=0.75, min_confidence=0.5, full_check=False):
    """Best frame for a question, and how likely it is to be a real match.

    Returns a dict. `confidence` is None when no verifier is given. `score` is always the
    similarity of the wanted event alone; event order only affects which frame is chosen.
    """
    text, events = split_order(text)
    q, *others = encoder.texts([text] + [event for _, event in events])
    scores, best = frame_scores(index, q, crop_weight)
    rank = scores
    if events:
        rank = (scores - scores.mean()) / (scores.std() + 1e-6)
        for (side, event), e in zip(events, others):
            rank = rank + order_bonus(side, event, frame_scores(index, e, crop_weight)[0], index.video)
    i = int(rank.argmax())
    result = {"video_id": index.ids[index.video[i]], "time_s": round(float(index.times[i]), 3),
              "score": round(float(scores[i]), 4), "confidence": None}
    if events:
        result["order"] = [list(e) for e in events]
    if verifier:
        # With event order the chosen frame may not hold the archive's best crop, so its own is judged.
        z = standout(index, q, index.crops[best[i], 1] if events else None)
        box = tuple(int(v) for v in index.crops[best[i], 3:])
        result.update(verifier.check(index.frame(i), box, subject(text), named_objects(text), z,
                                     min_confidence, full_check))
    return result
