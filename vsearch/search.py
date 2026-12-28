"""Turn a question into text for the encoder, score every frame, pick the best one."""
import re

import numpy as np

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


def frame_scores(emb, q, tile_weight=0.75):
    """emb [frames, crops, dim], q [dim] -> (score per frame, best tile per frame)."""
    sims = emb @ q
    whole = sims[:, 0]
    if sims.shape[1] == 1 or tile_weight == 0:
        return whole, np.zeros(len(whole), int)
    # Videos with fewer tiles are padded with zero vectors, whose similarity of 0 would beat
    # real tiles that score below zero.
    sims = np.where(emb.any(-1), sims, -np.inf)
    best = sims[:, 1:].argmax(1) + 1
    return (1 - tile_weight) * whole + tile_weight * sims[np.arange(len(sims)), best], best
