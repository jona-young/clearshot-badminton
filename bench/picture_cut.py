"""Cut the pictures the picture model learns from (CPU only, no training here).

    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_cut.py            # all
    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_cut.py BR13 001   # some

The hit detector sees only numbers (dots + body points). The picture model will look at the
video itself around each moment the detector flags, to say whether a racket touched the
shuttle and in which frame. This script cuts its inputs.

Moments, per match (training matches BR01-13 and the bench clips):
  - every high of the hit detector's score at or above 0.15 (panel of 5 detectors, averaged),
    inside a labelled rally (0.5 s before the serve to 0.5 s after the rally end), on the side
    of the net the detector names;
  - every labelled hit with no such moment on its side within 0.3 s (so hits the detector
    misses are in too), on its labelled side.
Per moment: the frames from 0.3 s before to 0.3 s after, about 30 per second (19 frames).
Per frame: one square cut-out around each of the 2 players on that side of the net (placed
from the body points at the moment's middle frame, the same square for all 19 frames, so
movement shows), 1.6 body heights wide, resized to 224 x 224, stored as JPEG.
What it should say: the labelled hit frames on that side inside the window (a hit by either
of the 2 players counts; no need to know which one).

Note: the detector panel was trained on BR01-08, so on those matches it flags fewer wrong
moments than on BR09-13 and the bench clips.

Also extra "no hit" moments for training: the other side of the net at each labelled hit, and
the hitter's side 0.45 s before and after it.

Writes train/outputs/pictures/<match>.pkl (moments) + <match>.bin (the JPEGs).
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from clearshot.hit_detect.features import STEP_HZ, peaks
from clearshot.hit_detect.model import HitNet
from hit_detect import MIN_GAP_S, load_match
from hit_prefill import picker_doc
from labels import Part, load

PANEL = [ROOT / f"weights/hit_detect_nomoments_s{i}.pt" for i in range(5)]
FLAG_CUT = 0.15  # detector score at or above this = a moment to look at
HALF_S = 0.3  # window: this long before and after the moment
SAMPLE_HZ = 30.0  # frames per second kept inside the window
SIZE = 224  # cut-out side in pixels after resizing (160 left the shuttle ~2 px)
WIDTH_BODY = 1.6  # cut-out side in body heights (racket reach above the head)
LEAD_S = 0.5  # rally window: before the serve, after the rally end
SHIFT_S = 0.45  # extra no-hit windows: this far before and after each labelled hit
OUT = ROOT / "train" / "outputs" / "pictures"
BENCH_RUN = BENCH / "outputs" / "f2575d7"  # bench clips' body points + dots


def matches() -> list[tuple[str, Path, str]]:
    out = []
    for lab in sorted((ROOT / "train" / "labels").glob("BR*.json")):
        if Part.hits in load(lab).parts:
            out.append((lab.stem, lab, "train"))
    for lab in sorted((BENCH / "labels").glob("[0-9]*.json")):
        if (BENCH_RUN / lab.stem / "frames.json").exists():
            out.append((lab.stem, lab, "bench"))
    return out


def squares(doc: dict, frame: int, near: bool) -> list[tuple[int, int, int] | None]:
    """The (x0, y0, side) cut-out around each of the 2 players on that side, at the body-point
    frame nearest `frame`; None for a place with nobody in it."""
    from clearshot.hit_detect.features import _slot_people

    poses = doc["poses"]
    p = min(poses, key=lambda p: abs(p["frame"] - frame))
    people = _slot_people(p["people"])
    out = []
    for q in people[:2] if near else people[2:]:
        if q is None:
            out.append(None)
            continue
        x0, y0, x1, y1 = q["box"]
        h = y1 - y0
        s = int(np.clip(WIDTH_BODY * h, 96, 900))
        cx, cy = (x0 + x1) / 2, y0 + 0.35 * h  # a bit above the middle: racket goes up
        out.append((int(cx - s / 2), int(cy - s / 2), s))
    return out


def cut(img: np.ndarray, sq) -> bytes:
    if sq is None:
        return b""
    x0, y0, s = sq
    H, W = img.shape[:2]
    pad = np.zeros((s, s, 3), np.uint8)
    a, b = max(0, x0), max(0, y0)
    c, d = min(W, x0 + s), min(H, y0 + s)
    if c > a and d > b:
        pad[b - y0 : d - y0, a - x0 : c - x0] = img[b:d, a:c]
    small = cv2.resize(pad, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def moments_of(name: str, lab: Path, kind: str, nets) -> tuple[dict, list[dict]]:
    doc = picker_doc(name) if kind == "train" else json.loads((BENCH_RUN / name / "frames.json").read_text())
    labels = load(lab)
    c = load_match(doc, labels, name)
    outs = [n.predict(c["x"], "cpu") for n in nets]
    p_hit = np.mean([o[0] for o in outs], 0)
    p_near = np.mean([o[1] for o in outs], 0)
    fps, frames = c["fps"], c["frames"]
    half = round(HALF_S * fps)
    lead = round(LEAD_S * fps)
    windows = [(r.hits[0].frame - lead, r.end_frame + lead) for r in labels.rallies if r.hits]
    sides = [(f, near) for f, near in c["sides"]]  # labelled hits, near side True/False/None

    found = []
    for f in peaks(p_hit, frames, FLAG_CUT, max(1, round(MIN_GAP_S * STEP_HZ))):
        if not any(a <= f <= b for a, b in windows):
            continue
        k = int(np.argmin(np.abs(frames - f)))
        found.append(dict(frame=f, near=bool(p_near[k] >= 0.5), score=float(p_hit[k]), source="flag"))
    for f, near in sides:
        if near is None:
            continue
        if any(m["near"] == near and abs(m["frame"] - f) <= half for m in found):
            continue
        k = int(np.argmin(np.abs(frames - f)))
        found.append(dict(frame=f, near=bool(near), score=float(p_hit[k]), source="label"))
    # Extra "no hit" examples from the labels we have (training only, not real flagged moments):
    # the other side of the net at each labelled hit, and the hitter's side 0.45 s before and
    # after the hit (outside the +-0.3 s window, so that hit is not in it).
    shift = round(SHIFT_S * fps)
    for f, near in sides:
        if near is None:
            continue
        k = int(np.argmin(np.abs(frames - f)))
        found.append(dict(frame=f, near=not near, score=float(p_hit[k]), source="other_side"))
        for g in (f - shift, f + shift):
            k = int(np.argmin(np.abs(frames - g)))
            found.append(dict(frame=g, near=bool(near), score=float(p_hit[k]), source="shifted"))
    found.sort(key=lambda m: m["frame"])

    step = fps / SAMPLE_HZ
    n_side = round(HALF_S * SAMPLE_HZ)
    for m in found:
        f = m["frame"]
        m["frames"] = [int(round(f + i * step)) for i in range(-n_side, n_side + 1)]
        lo, hi = f - half, f + half
        m["hits"] = [h for h, nr in sides if lo <= h <= hi and nr == m["near"]]
        m["other_side_hits"] = [h for h, nr in sides if lo <= h <= hi and nr is not None and nr != m["near"]]
        m["unsure_hits"] = [h for h, nr in sides if lo <= h <= hi and nr is None]
        m["squares"] = squares(doc, f, m["near"])
    info = dict(match=name, kind=kind, fps=fps, video=doc["video"]["path"], flag_cut=FLAG_CUT,
                half_s=HALF_S, sample_hz=SAMPLE_HZ, size=SIZE, panel=[p.name for p in PANEL],
                n_labelled=len(sides))  # fmt: skip
    return info, found


def read_cuts(video: str, found: list[dict]) -> None:
    """Read the video once, front to back, cutting each moment's squares from its frames."""
    want: dict[int, list[tuple[int, int]]] = {}
    for i, m in enumerate(found):
        m["jpgs"] = [[b""] * len(m["frames"]) for _ in m["squares"]]
        for t, fr in enumerate(m["frames"]):
            want.setdefault(fr, []).append((i, t))
    path = video if Path(video).is_absolute() else str(ROOT / video)
    cap = cv2.VideoCapture(path)
    last = max(want)
    fr = 0
    while fr <= last:
        if fr in want:
            ok, img = cap.read()
            if not ok:
                break
            for i, t in want[fr]:
                m = found[i]
                for s, sq in enumerate(m["squares"]):
                    m["jpgs"][s][t] = cut(img, sq)
        elif not cap.grab():
            break
        fr += 1
    cap.release()


def main() -> None:
    only = set(sys.argv[1:])
    nets = [HitNet.load(p, "cpu") for p in PANEL]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lab, kind in matches():
        if only and name not in only:
            continue
        t0 = time.time()
        info, found = moments_of(name, lab, kind, nets)
        read_cuts(info["video"], found)
        # The JPEGs go into one file (<match>.bin) read on demand, so training needn't hold
        # them all in memory; each moment keeps (offset, length) per player per frame.
        with open(OUT / f"{name}.bin", "wb") as fh:
            pos = 0
            for m in found:
                m["jpg_at"] = []
                for pl in m.pop("jpgs"):
                    at = []
                    for j in pl:
                        at.append((pos, len(j)))
                        fh.write(j)
                        pos += len(j)
                    m["jpg_at"].append(at)
        with open(OUT / f"{name}.pkl", "wb") as fh:
            pickle.dump(dict(info=info, moments=found), fh)
        count = {s: sum(m["source"] == s for m in found) for s in ("flag", "label", "other_side", "shifted")}
        n_pos = sum(bool(m["hits"]) for m in found if m["source"] in ("flag", "label"))
        n_dirty = sum(bool(m["hits"]) for m in found if m["source"] in ("other_side", "shifted"))
        print(f"{name}: {count}, flagged/label moments with a hit {n_pos}, extra moments that hold a hit "
              f"anyway {n_dirty}, {info['n_labelled']} labelled hits, {time.time() - t0:.0f} s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
