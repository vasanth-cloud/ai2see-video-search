"""Event order: 'show X after Y' is answered with the time of X, using the frames where Y shows.

A single frame cannot show order. So the question is split into the wanted event and the
event it is ordered by, both are scored on every frame, and the two score curves are compared
along each video's timeline.
"""
import re

import numpy as np

_COMMAND = re.compile(r"^\s*(please\s+)?(find|show|locate|return|get|identify|give)\b(\s+me)?(\s+(a|the)\s+(moment|frame|time|point)\s+(when|where|of|with))?\s*", re.I)
_SOON = r"(?:(?:right|just|immediately|shortly|soon|but|and|only)\s+)*"
_LINK = re.compile(rf"[,\s]+{_SOON}\b(after|before|once|until)\s+", re.I)
_LEADING = re.compile(rf"^\s*{_SOON}\b(after|before|once|until)\s+", re.I)
# "standing before a door" is a place, not a time
_PLACE = re.compile(r"\b(?:stand|sit|seat|kneel|park|stop|wait)\w*$", re.I)
_PLACE_NOUN = re.compile(r"^(?:a|an|the)\s+\w+$", re.I)
_BREAK = re.compile(r",\s*|\s+(?=(?:find|show|locate|identify)\b)", re.I)
# Y can still be in view afterwards: "after someone has arrived at the table"
_STAYS = re.compile(r"\b(?:arriv|reach|enter|appear|join|sat|sit|come|came|stop|park)", re.I)


def split_order(text):
    """'Show a dog running after the car has left.' -> ('a dog running', [('after', 'the car has left')])

    The command verb carries no visual content, so it is dropped.
    """
    rest = text.strip().rstrip(" .?!")
    events = []
    m = _LEADING.match(rest)
    if m:
        parts = _BREAK.split(rest[m.end():], maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            events.append((_side(m[1]), parts[0].strip()))
            rest = parts[1]
    rest = _COMMAND.sub("", rest)
    links = [m for m in _LINK.finditer(rest)
             if not (_PLACE.search(rest[:m.start()]) and _PLACE_NOUN.match(rest[m.end():]))]
    if links and len(rest[:links[0].start()].split()) >= 2:
        ends = [m.start() for m in links[1:]] + [len(rest)]
        events += [(_side(m[1]), rest[m.end():end].strip(" ,")) for m, end in zip(links, ends)]
        rest = rest[:links[0].start()]
    return rest.strip(" ,") or text, [(side, e) for side, e in events if len(e.split()) >= 2]


def _side(word):
    return "before" if word.lower() in ("before", "until") else "after"


def stays(event):
    """True if the event leaves something in view, so seeing it at the answer is no contradiction."""
    return bool(_STAYS.search(event))


def order_bonus(side, event, event_scores, video, seen=0.5, now=0.5):
    """How well each frame fits 'after/before the event'. In standard deviations of the event's score.

    The event is placed at its best moment in each video. Frames on the required side of that moment
    get  seen x (how clearly the event shows there); the others count as if it was never seen.
    now x (sign of the event in the frame itself) is subtracted, unless it may still be visible.

    A first version accepted any earlier or later frame that vaguely resembled the event. On a fixed
    camera most frames do, so the order hardly counted (NOTES.md, Checkpoint 4).
    """
    z = (event_scores - event_scores.mean()) / (event_scores.std() + 1e-6)
    best = np.full(len(z), z.min())
    for v in np.unique(video):
        f = np.flatnonzero(video == v)  # frames are stored in time order
        smooth = np.convolve(np.pad(z[f], 1, "edge"), (0.25, 0.5, 0.25), "valid")  # favours events over blips
        peak = int(smooth.argmax())
        best[f[peak + 1:] if side == "after" else f[:peak]] = smooth[peak]
    return seen * best - (0 if side == "after" and stays(event) else now * z)
