"""Train the shuttle picker on the training matches; optionally redo bench outputs with it.

    # train on the labelled shuttle stretches of BR01-08, save weights/shuttle_pick.pt
    uv run --project pipeline --extra cuda python bench/shuttle_pick.py
    # also redo the dots, cleaning and match.json of existing bench outputs with the picker,
    # without rerunning TrackNet or pose (uses each clip's saved candidate spots)
    uv run --project pipeline --extra cuda python bench/shuttle_pick.py \
        --replay bench/outputs/3e7925f --out bench/outputs/experiments/picker_replay

Training frames: every reviewed frame in train/labels/shuttle_stretches.json. The right
answer is the spot within 1% of the image width of the click, or "no shuttle" when the
shuttle is not visible; frames where no spot is that close are skipped. The bench clips are
never trained on. Weights never go in git.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from clearshot.phase0.shuttle_pick import (
    MODEL_INFO,
    K,
    Scene,
    features,
    model_path,
    pick_track,
    train,
)

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "train"
MATCHES = [f"BR0{i}" for i in range(1, 9)]
CLIPS = "001 002 003 004 006 007 008 009".split()
TOL_FRAC = 0.01  # of image width: how close a spot must be to the click to count as it


def examples(matches: list[str]):
    rows = json.loads((TRAIN / "labels" / "shuttle_stretches.json").read_text())
    xs, ms, ys = [], [], []
    for m in matches:
        doc = json.loads((TRAIN / "outputs" / m / "frames.json").read_text())
        lab = json.loads((TRAIN / "labels" / "wip" / "shuttle" / f"{m}.json").read_text())
        cands, scene = doc["shuttle_candidates"], Scene.from_doc(doc)
        tol = TOL_FRAC * doc["video"]["width"]
        for r in rows:
            if r["match"] != m:
                continue
            for f in range(r["start"], r["end"] + 1):
                if not lab["reviewed"][f]:
                    continue
                truth, spots = lab["shuttle"][f], cands[f][:K]
                if truth is None:
                    t = K
                else:
                    d = [np.hypot(x - truth[0], y - truth[1]) for x, y, _ in spots]
                    t = int(np.argmin(d)) if d and min(d) <= tol else -1
                if t < 0:
                    continue
                x, mask = features(cands, f, scene)
                xs.append(x)
                ms.append(mask)
                ys.append(t)
    return np.array(xs), np.array(ms), np.array(ys)


def replay(net, src: Path, out: Path) -> None:
    """Redo each clip's dots from its saved candidate spots, then inpaint, clean and
    build_match exactly as phase0/run.py does."""
    from clearshot.court import CourtPlane
    from clearshot.match_build import build_match
    from clearshot.phase0.shuttle import ShuttleTracker
    from clearshot.phase0.shuttle_clean import clean, to_block

    tracker = ShuttleTracker()
    for c in CLIPS:
        doc = json.loads((src / c / "frames.json").read_text())
        v = doc["video"]
        raw = pick_track(doc["shuttle_candidates"], Scene.from_doc(doc), net)
        inp = tracker.inpaint(raw, v["width"], v["height"])
        track, _ = clean(inp, v["width"], v["fps"])
        f0 = v.get("start_frame", 0)
        doc["shuttle_raw"], doc["shuttle"] = to_block(inp, f0), to_block(track, f0)
        doc["models"]["shuttle"] = (
            "TrackNetV3 (stock) + shuttle picker + InpaintNet + shuttle_clean"
        )
        od = out / c
        od.mkdir(parents=True, exist_ok=True)
        (od / "frames.json").write_text(json.dumps(doc, separators=(",", ":")))
        shutil.copy(src / c / "court.json", od / "court.json")
        match = build_match(
            doc, CourtPlane.load(od / "court.json"), match_id=c, finder="shot_finder"
        )
        (od / "match.json").write_text(json.dumps(match, separators=(",", ":")))
        print(c, "done", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--replay", type=Path, help="bench outputs to redo with the picker")
    ap.add_argument("--out", type=Path, help="where the redone outputs go (with --replay)")
    args = ap.parse_args()
    if args.replay and not args.out:
        ap.error("--replay needs --out")

    x, mask, y = examples(MATCHES)
    net = train(x, mask, y)
    print(f"picker trained on {len(y)} frames from {', '.join(MATCHES)}", flush=True)
    path = model_path()
    net.save(path, matches=MATCHES, frames=len(y), **MODEL_INFO)
    print(f"saved {path}")
    if args.replay:
        replay(net, args.replay, args.out)


if __name__ == "__main__":
    main()
