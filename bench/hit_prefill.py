"""Pre-fill hit labels on the training matches with the code's own hits.

For each match: redo the dots with the shuttle picker from the saved candidate spots
(train/outputs/<match>/frames.json), run the shot finder, and keep the hits that fall inside a
labelled rally, after its serve (the serve and rally end are already labelled). They are written
as draft hits to train/labels/wip/hits/<match>.json, which shuttle_label.py --hits opens.

    uv run --project pipeline --extra cuda python bench/hit_prefill.py            # BR01-08
    uv run --project pipeline --extra cuda python bench/hit_prefill.py BR03 BR04

A match whose hits file already exists is skipped, so your work is never overwritten.

--detect W1 W2 ...: draft from the hit detector instead of the shot finder (the scores of the
given weights averaged, cutoff 0.4, hits in dead time dropped), for matches labelled after it
was trained (BR09-13). Inside a hard moment you already labelled (train/labels/moments/), your
hits replace the detector's. The detector and the moments give only the side of the net; the
draft player is the server's team on the side it served from, the other team on the other side,
and within a team the server or, for the receiving team, its first player: check the player.

    uv run --project pipeline --extra cuda python bench/hit_prefill.py BR09 BR10 BR11 BR12 BR13 \
        --detect weights/hit_detect_nomoments_s{0,1,2,3,4}.pt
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
    match_doc = build_match(
        doc, CourtPlane.load(src / "court.json"), match_id=match, finder="shot_finder"
    )
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "court.json", out / "court.json")
    (out / "match.json").write_text(json.dumps(match_doc, separators=(",", ":")))
    return [[s["hit_frame"], s["hitter_id"]] for r in match_doc["rallies"] for s in r["shots"]]


DETECT_CUTOFF = 0.4  # bench: missed 17, fake 28 with 5 averaged weights


def detector_hits(match: str, weights: list[str]) -> list[tuple[int, bool]]:
    """(frame, near side) of every hit the averaged hit detectors find in live time."""
    import numpy as np
    import torch

    from clearshot.hit_detect.features import STEP_HZ, features, peaks
    from clearshot.hit_detect.model import HitNet
    from clearshot.live_dead.run import live_per_frame
    from clearshot.shot_finder import LIVE_AFTER_S, LIVE_BEFORE_S, LIVE_CUTOFF

    device = "cuda" if torch.cuda.is_available() else "cpu"
    doc = picker_doc(match)
    x, frames = features(doc)
    outs = [HitNet.load(Path(w), device).predict(x, device) for w in weights]
    p_hit = np.mean([o[0] for o in outs], 0)
    p_near = np.mean([o[1] for o in outs], 0)
    live, fps = live_per_frame(doc), doc["video"]["fps"]
    a, b = round(LIVE_BEFORE_S * fps), round(LIVE_AFTER_S * fps)
    out = []
    for f in peaks(p_hit, frames, DETECT_CUTOFF, max(1, round(0.25 * STEP_HZ))):
        if live[max(0, f - a) : f + b + 1].max(initial=0.0) < LIVE_CUTOFF:
            continue
        k = int(np.argmin(np.abs(frames - f)))
        out.append((int(f), bool(p_near[k] >= 0.5)))
    return sorted(out)


def moment_hits(match: str, hits: list[tuple[int, bool]]) -> list[tuple[int, bool]]:
    """hits with those inside your finished hard moments replaced by your hits there."""
    path = TRAIN / "labels" / "moments" / f"{match}.json"
    if not path.exists():
        return hits
    done = [m for m in json.loads(path.read_text())["moments"] if m["status"] == "done"]
    keep = [h for h in hits if not any(m["start"] <= h[0] <= m["end"] for m in done)]
    mine = [(int(f), side == "near") for m in done for f, side in m["hits"]]
    return sorted(keep + mine)


def named(hits, rallies: list[tuple[int, str, int]], fps: float) -> list[list]:
    """[frame, draft player] for each hit inside a rally after its serve (see --detect)."""
    team = {"p1": ("p1", "p2"), "p2": ("p1", "p2"), "p3": ("p3", "p4"), "p4": ("p3", "p4")}
    out = []
    for serve, server, end in rallies:
        inside = [h for h in hits if serve < h[0] <= end]
        near_at_serve = [n for f, n in hits if abs(f - serve) <= round(0.25 * fps)]
        serve_near = near_at_serve[0] if near_at_serve else True
        mine = team[server]
        other = ("p3", "p4") if mine[0] == "p1" else ("p1", "p2")
        for f, near in inside:
            out.append([f, server if near == serve_near else other[0]])
    return sorted(out)


def prefill(match: str, weights: list[str] | None = None) -> str:
    path = TRAIN / "labels" / "wip" / "hits" / f"{match}.json"
    if path.exists():
        return f"{match}: {path} exists, skipped"
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    rallies = [(r["hits"][0]["frame"], r["end_frame"]) for r in labels["rallies"]]
    if weights:
        found = moment_hits(match, detector_hits(match, weights))
        served = [(r["hits"][0]["frame"], r["hits"][0]["player_id"], r["end_frame"])
                  for r in labels["rallies"]]  # fmt: skip
        fps = json.loads((TRAIN / "outputs" / match / "frames.json").read_text())["video"]["fps"]
        drafts = named(found, served, fps)
    else:
        found = code_hits(match)
        drafts = sorted([f, p] for f, p in found if any(serve < f <= end for serve, end in rallies))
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
    ap.add_argument("--detect", nargs="+", help="hit detector weights: draft from them instead")
    args = ap.parse_args()
    with Pool(args.jobs) as pool:
        for line in pool.starmap(prefill, [(m, args.detect) for m in args.matches]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
