"""Pre-fill hit labels on the training matches with the code's own hits.

For each match: redo the dots with the shuttle picker from the saved candidate spots
(train/outputs/<match>/frames.json), run the shot finder, and keep the hits that fall inside a
labelled rally, after its serve (the serve and rally end are already labelled). They are written
as draft hits to train/labels/wip/hits/<match>.json, which shuttle_label.py --hits opens.

    uv run --project pipeline --extra cuda python bench/hit_prefill.py            # BR01-08
    uv run --project pipeline --extra cuda python bench/hit_prefill.py BR03 BR04

A match whose hits file already exists is skipped, so your work is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
sys.path.insert(0, str(BENCH))

from shuttle_pick import MATCHES  # noqa: E402


PICKED = TRAIN / "outputs" / "picker_dots"  # saved picker dots per match (git-ignored)
PICKED_MODEL = "TrackNetV3 (stock) + shuttle picker + InpaintNet + shuttle_clean"


def picker_doc(match: str) -> dict:
    """train/outputs/<match>/frames.json with its dots redone by the shuttle picker from the
    saved candidate spots. The new dots are saved to PICKED/<match>.json and reused; delete
    that file after retraining the picker."""
    doc = json.loads((TRAIN / "outputs" / match / "frames.json").read_text())
    saved = PICKED / f"{match}.json"
    if saved.exists():
        doc.update(json.loads(saved.read_text()))
        doc["models"]["shuttle"] = PICKED_MODEL
        return doc
    from clearshot.phase0.shuttle import ShuttleTracker
    from clearshot.phase0.shuttle_clean import clean, to_block
    from clearshot.phase0.shuttle_pick import Scene, load_picker, pick_track

    net = load_picker()
    if net is None:
        raise SystemExit("no picker weights: run bench/shuttle_pick.py first")
    v = doc["video"]
    raw = pick_track(doc["shuttle_candidates"], Scene.from_doc(doc), net)
    inp = ShuttleTracker().inpaint(raw, v["width"], v["height"])
    track, _ = clean(inp, v["width"], v["fps"])
    f0 = v.get("start_frame", 0)
    new = {"shuttle_raw": to_block(inp, f0), "shuttle": to_block(track, f0)}
    PICKED.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(new, separators=(",", ":")))
    doc.update(new)
    doc["models"]["shuttle"] = PICKED_MODEL
    return doc


def code_hits(match: str) -> list[list]:
    """[frame, player_id] of every shot the code finds, picker dots, current shot finder."""
    from clearshot.court import CourtPlane
    from clearshot.match_build import build_match

    src, out = TRAIN / "outputs" / match, TRAIN / "outputs" / "hit_prefill" / match
    doc = picker_doc(match)
    match_doc = build_match(doc, CourtPlane.load(src / "court.json"), match_id=match)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "court.json", out / "court.json")
    (out / "match.json").write_text(json.dumps(match_doc, separators=(",", ":")))
    return [[s["hit_frame"], s["hitter_id"]] for r in match_doc["rallies"] for s in r["shots"]]


def prefill(match: str) -> str:
    path = TRAIN / "labels" / "wip" / "hits" / f"{match}.json"
    if path.exists():
        return f"{match}: {path} exists, skipped"
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    rallies = [(r["hits"][0]["frame"], r["end_frame"]) for r in labels["rallies"]]
    found = code_hits(match)
    drafts = sorted(
        [f, p] for f, p in found if any(serve < f <= end for serve, end in rallies)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "kind": "clearshot.train.hits_wip",
        "version": 1,
        "clip": match,
        "draft": drafts,  # the code's hits, not yet checked
        "hits": [],  # [frame, player_id] you have confirmed or added
        "checked_rallies": [],  # serve frames of rallies you have finished
    }
    path.write_text(json.dumps(doc, separators=(",", ":")))
    n = len(rallies)
    return f"{match}: {len(drafts)} draft hits in {n} rallies ({len(found)} found in all)"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("matches", nargs="*", default=MATCHES)
    ap.add_argument("--jobs", type=int, default=2, help="matches at once (each needs ~3 GB)")
    args = ap.parse_args()
    with Pool(args.jobs) as pool:
        for line in pool.imap_unordered(prefill, args.matches):
            print(line, flush=True)


if __name__ == "__main__":
    main()
