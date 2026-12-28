"""Search a video archive with natural language.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_MODEL = "siglip-b16"


def cmd_index(a):
    from vsearch.index import build

    print(json.dumps(build(a.videos, a.out, a.model, a.fps, a.tile_rows, a.closeups, a.gate, a.device, a.precision), indent=2))


def cmd_search(a):
    from vsearch.encoder import Encoder
    from vsearch.index import Index
    from vsearch.search import answer
    from vsearch.verify import Verifier

    with open(a.queries, encoding="utf-8-sig") as f:
        queries = json.load(f)
    index = Index(a.index)
    t0 = time.perf_counter()
    enc = Encoder(index.meta["model"], "text", a.device)
    verifier = Verifier(enc.device) if a.reject else None
    answer(index, enc, verifier, "warm up")
    load_s = time.perf_counter() - t0

    answers, details, ms = [], [], []
    for q in queries:
        t0 = time.perf_counter()
        r = answer(index, enc, verifier, q["text"], a.crop_weight, a.min_confidence, a.full_check)
        ms.append((time.perf_counter() - t0) * 1000)
        found = r["confidence"] is None or r["confidence"] >= a.min_confidence
        answers.append({"id": q["id"], "status": "FOUND", **{k: r[k] for k in ("video_id", "time_s", "score")}}
                       if found else {"id": q["id"], "status": "NOT_FOUND"})
        details.append({"id": q["id"], "status": answers[-1]["status"], "text": q["text"], **r})
    for path, data in ((a.out, answers), (a.details, details)):
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
    if ms:
        print(f"{len(ms)} queries, {sum(x['status'] == 'FOUND' for x in answers)} found | model load {load_s:.1f} s"
              f" | warm latency median {sorted(ms)[len(ms) // 2]:.0f} ms, max {max(ms):.0f} ms | wrote {a.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)

    i = sub.add_parser("index", help="embed every video once and save the index")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--model", default=DEFAULT_MODEL)
    i.add_argument("--fps", type=float, default=1.0, help="frames sampled per second")
    i.add_argument("--tile-rows", type=int, default=3, help="rows of zoomed-in tiles; 0 = whole frame only")
    i.add_argument("--closeups", action=argparse.BooleanOptionalAction, default=True,
                   help="add close-ups of moving things")
    i.add_argument("--gate", type=int, default=12,
                   help="re-encode a tile only if some area changed by more than this many grey levels; 0 = always")
    i.add_argument("--precision", choices=("float32", "mixed"), default="float32",
                   help="mixed = partly int8 on CPU: about 1.5x faster, slightly less accurate")
    i.add_argument("--device", default="auto")
    i.set_defaults(run=cmd_index)

    s = sub.add_parser("search", help="answer queries from a saved index")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--crop-weight", type=float, default=0.75, help="0 = whole frame only, 1 = best crop only")
    s.add_argument("--reject", action=argparse.BooleanOptionalAction, default=True,
                   help="answer NOT_FOUND when the best frame does not hold up")
    s.add_argument("--min-confidence", type=float, default=0.5, help="higher rejects more")
    s.add_argument("--full-check", action="store_true",
                   help="run both checking models on every query, even when the decision is already certain")
    s.add_argument("--details", help="also write confidence and evidence for every query to this file")
    s.add_argument("--device", default="auto")
    s.set_defaults(run=cmd_search)

    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
