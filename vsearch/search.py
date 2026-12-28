"""Turn a question into text for the encoder, score every frame, pick the best one."""
import re

import numpy as np

from .index import MOVING, TILE, WHOLE
from .verify import confidence, named_objects, standout, subject

_COMMAND = re.compile(r"^\s*(please\s+)?(find|show|locate|return|get|identify|give)\b(\s+me)?(\s+(a|the)\s+(moment|frame|time|point)\s+(when|where|of|with))?\s*", re.I)
_WHEN = r"(?:(?:right|just|immediately|shortly|soon) )?(?:after|before|once|until)"
_TRAILING = re.compile(rf"[,\s]+{_WHEN}\b.*$", re.I)
_LEADING = re.compile(rf"^\s*{_WHEN}\b[^,]*,\s*", re.I)
# "standing before a door" is a place, not a time
_SPATIAL = re.compile(r"\b(?:stand|sit|seat|kneel|park|stop|wait)\w*\s+before\s+(?:a|an|the)\s+\w+$", re.I)


def clean(text, drop_clause=True):
    """'Show a dog running after the car has left.' -> 'a dog running'

    The command verb carries no visual content. A trailing before/after clause names things
    that should NOT be in the frame, but an image-text model rewards any object it reads.
    """
    out = text.strip().rstrip(" .?!")
    if drop_clause:
        out = _LEADING.sub("", out)
    out = _COMMAND.sub("", out)
    if drop_clause and not _SPATIAL.search(out):
        shorter = _TRAILING.sub("", out)
        if len(shorter.split()) >= 2:
            out = shorter
    return out or text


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


def answer(index, encoder, verifier, text, crop_weight=0.75):
    """Best frame for a question, and how likely it is to be a real match.

    Returns a dict. `confidence` is None when no verifier is given.
    """
    text = clean(text)
    q = encoder.texts([text])[0]
    scores, best = frame_scores(index, q, crop_weight)
    i = int(scores.argmax())
    result = {"video_id": index.ids[index.video[i]], "time_s": round(float(index.times[i]), 3),
              "score": round(float(scores[i]), 4), "confidence": None}
    if verifier:
        box = tuple(int(v) for v in index.crops[best[i], 3:])
        frame, z = index.frame(i), standout(index, q)
        objects = verifier.object_scores(frame, box, named_objects(text))
        match = [round(float(p), 3) for p in verifier.subject_match(frame, box, subject(text))]
        result.update(confidence=round(confidence(objects.values(), match, z), 3), objects=objects,
                      subject=match, standout=round(z, 2))
    return result
