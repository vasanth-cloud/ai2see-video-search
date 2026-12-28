"""Decide whether the best frame really shows what was asked, or nothing does.

SigLIP compares one vector per image with one per question. That is fast enough to rank every
frame, but absent things can score as high as present ones. Two slower models therefore check
the winning frame only:

  OWLv2  is each named object actually there?   ("a red umbrella", "a bicycle")
  BLIP   does the subject match this picture?   ("a person riding a bicycle")

BLIP is asked about the subject alone because, given the whole question, it can be won over by
the setting: "a skateboarder in the gym" scored 0.97 on an empty gym floor.

The checks run cheapest first and stop as soon as no result of the remaining ones could change
the decision. Many questions therefore never need OWLv2, the slowest part of a search.
"""
import re

import cv2
import numpy as np
import torch

BLIP = ("Salesforce/blip-itm-base-coco", "bed8ad38cb2d04a5a4bdf2d071b3c3c0a4aa724c", 384)
OWL = ("google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d", 640)
_MEAN = np.array((0.48145466, 0.4578275, 0.40821073), np.float32)
_STD = np.array((0.26862954, 0.26130258, 0.27577711), np.float32)

# Logistic regression on the 59 "calibration" queries in dev/labels.json. The bias includes the
# cut-off chosen to keep 90% of real matches. See NOTES.md.
OBJECT_WEIGHT, SUBJECT_WEIGHT, STANDOUT_WEIGHT, BIAS = 3.72, 0.63, 1.24, -2.42
NO_OBJECT_NAMED = 0.27  # neutral value: the median object score on the first calibration set

_PLACE = "in|on|at|near|beside|behind|between|across|through|past|next to|under|over|from|toward|towards|by|along|inside|against|around"
_LINK = _PLACE + "|of|and|after|before|as"
_VERB = ("wearing|with|holding|carrying|riding|driving|pushing|towing|playing|putting|mopping|climbing|sitting|standing|"
         "walking|resting|parked|seated|getting up|reaching|bending|lying|passing|running|set up|landing")
# People and places are nearly always present, and "row" or "corner" is not an object.
_NOT_OBJECTS = set("""person people someone somebody man woman men women child boy girl adult pedestrian customer
seller cyclist driver rider room hallway corridor floor road street lot gym wall area building ground grass scene
foreground background row rows corner stack block edge side rear front back top end left right middle hands hand it
the a alone asleep entire away""".split())


def named_objects(text):
    """'a person in a red hat sitting on a bench' -> ['red hat', 'bench']"""
    parts = re.split(rf"(?:^|\s)(?:{_LINK}|{_VERB})(?=\s|$)|,", text)
    parts = [re.sub(r"^(?:the|a|an)\s+", "", p.strip(" ,")) for p in parts]
    return [p for p in parts if p and p.split()[-1].lower() not in _NOT_OBJECTS]


def subject(text):
    """'a cat sleeping on a sofa' -> 'a cat sleeping'"""
    return re.split(rf"\s(?:{_PLACE})\s", text, maxsplit=1)[0] or text


def confidence(objects, subject_probs, standout):
    """Score from 0 to 1 that the match is real. Below 0.5 the answer is NOT_FOUND.

    objects:       OWLv2 score of each named object. The weakest one counts.
    subject_probs: BLIP's match probability for the close-up and for the wider view.
    standout:      see `standout`.
    """
    p = np.asarray(subject_probs, float)
    logit = np.log((p + 0.01) / (1.01 - p)).mean()  # +0.01 stops one extreme value deciding alone
    weakest = min(objects, default=NO_OBJECT_NAMED)
    x = OBJECT_WEIGHT * weakest + SUBJECT_WEIGHT * logit + STANDOUT_WEIGHT * standout + BIAS
    return float(1 / (1 + np.exp(-x)))


def standout(index, q, vector=None):
    """How far the best crop (or the given one) is above the archive's average for this question,
    in standard deviations. Questions differ in how high they score in general; this cancels that out."""
    sims = index.emb @ q
    top = sims[index.close_vectors].max() if vector is None else sims[vector]
    return float((top - sims.mean()) / (sims.std() + 1e-6))


def confidence_range(names, subject_probs, standout):
    """Lowest and highest confidence still possible before OWLv2 has run, and before BLIP has seen
    the wider view if only one probability is given. Every model output lies between 0 and 1."""
    seen = list(subject_probs)
    unseen = 2 - len(seen)
    # Rounded like the reported confidence, so both ways of checking compare the same numbers.
    return tuple(round(confidence([v] if names else [], seen + [v] * unseen, standout), 3) for v in (0.0, 1.0))


def wider(box, width, height, factor=1.6):
    """The same place with more surroundings, for questions such as 'beside the table'."""
    side = min(int(max(box[2] - box[0], box[3] - box[1]) * factor), width, height)
    x0 = min(max((box[0] + box[2] - side) // 2, 0), width - side)
    y0 = min(max((box[1] + box[3] - side) // 2, 0), height - side)
    return x0, y0, x0 + side, y0 + side


def _pixels(frame, box, size, interpolation):
    x0, y0, x1, y1 = box
    img = cv2.cvtColor(cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=interpolation), cv2.COLOR_BGR2RGB)
    return ((img.astype(np.float32) / 255.0 - _MEAN) / _STD).transpose(2, 0, 1)


class Verifier:
    def __init__(self, device="cpu"):
        import transformers as tf

        self.device = device
        self.blip = tf.BlipForImageTextRetrieval.from_pretrained(BLIP[0], revision=BLIP[1]).eval().to(device)
        self.blip_tok = tf.AutoTokenizer.from_pretrained(BLIP[0], revision=BLIP[1])
        self.owl = None  # loaded by the first question that needs it

    def _load_owl(self):
        import transformers as tf

        self.owl = tf.Owlv2ForObjectDetection.from_pretrained(OWL[0], revision=OWL[1]).eval().to(self.device)
        self.owl_tok = tf.AutoTokenizer.from_pretrained(OWL[0], revision=OWL[1])

    def check(self, frame, box, subject, names, standout, min_confidence=0.5, full=False):
        """Decide whether the crop is a real match. Returns the evidence as a dict.

        `full` runs every check. Otherwise checking stops once the decision is certain, and
        `confidence` is the bound that settled it: "at least" for a match, "at most" for a rejection.
        """
        h, w = frame.shape[:2]
        probs, objects, bound = [], {}, None
        for view in (box, wider(box, w, h)):
            probs.append(self.subject_match(frame, view, subject))
            low, high = confidence_range(names, probs, standout)
            if not full and (low >= min_confidence or high < min_confidence):
                bound = ("at least", low) if low >= min_confidence else ("at most", high)
                break
        if bound is None:
            objects = self.object_scores(frame, box, names)
            bound = ("exact", confidence(objects.values(), probs, standout))
        return {"confidence": round(bound[1], 3), "confidence_is": bound[0], "objects": objects,
                "subject": [round(p, 3) for p in probs], "standout": round(standout, 2)}

    @torch.inference_mode()
    def subject_match(self, frame, view, text):
        """BLIP's probability that the text matches this part of the frame."""
        x = _pixels(frame, view, BLIP[2], cv2.INTER_AREA)[None]
        tok = self.blip_tok([text], return_tensors="pt", truncation=True, return_token_type_ids=False).to(self.device)
        out = self.blip(pixel_values=torch.from_numpy(x).to(self.device), **tok)
        return float(out.itm_score.softmax(-1)[0, 1])

    @torch.inference_mode()
    def object_scores(self, frame, box, names):
        """Highest OWLv2 detection score for each name in the wider view."""
        if not names:
            return {}
        if self.owl is None:
            self._load_owl()
        h, w = frame.shape[:2]
        x = _pixels(frame, wider(box, w, h), OWL[2], cv2.INTER_LINEAR)[None]
        tok = self.owl_tok([f"a photo of a {n}" for n in names], return_tensors="pt", padding="max_length",
                           max_length=16, truncation=True).to(self.device)
        out = self.owl(pixel_values=torch.from_numpy(x).to(self.device), interpolate_pos_encoding=True, **tok)
        return {n: round(float(s), 3) for n, s in zip(names, out.logits[0].sigmoid().amax(0))}
