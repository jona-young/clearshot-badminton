"""Cut racket-arm close-ups for the picture model, v3 (CPU only, no training here).

    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_cut3.py            # all
    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_cut3.py BR13 001   # some

v2 (picture_cut.py) cut each whole player, 1.6 body heights wide, into 224 px: the shuttle came
out 1-2 px and the model couldn't see contact. Here each cut-out follows one player's racket
arm: centred, frame by frame, on that player's wrist nearest the shuttle dot,
0.7 body heights wide, into 160 px (a far player's arm ~1.2x zoomed; the shuttle ~4-8 px). Moments are the same as
v2 (picture_cut.moments_of): detector highs >= 0.15 inside rallies, labelled hits it misses,
plus extra no-hit moments for training.

Per moment and per player (the 2 on that side of the net, followed by box overlap from the
moment's middle across the body-point frames), per frame (19, 30 a second, -0.3..+0.3 s):
  - where to centre: the wrist (of the 2) nearest the dot on body-point frames (halfway to the
    dot when the dot is within NEAR_DOT body heights), moved in a straight line between them;
    the box's upper middle when no wrist is seen. Only people on court are followed.
  - the cut-out around it, JPEG
And per labelled hit in the window: which of the 2 players hit (from the hitter clicks,
train/labels/hitters/, by box overlap), or None.

Writes train/outputs/pictures3/<match>.pkl + .bin.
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
import picture_cut as pc
from clearshot.hit_detect.features import _slot_people
from clearshot.hit_detect.model import HitNet
from clearshot.phase0.pose import iou_matrix
from hit_prefill import picker_doc

SIZE = 160  # cut-out side in pixels after resizing
WIDTH_BODY = 0.7  # cut-out side in body heights (racket ~0.4 body heights from the wrist)
NEAR_DOT = 0.6  # dot this close to the wrist (body heights): centre halfway between them
MIN_CONF = 0.3
OUT = ROOT / "train" / "outputs" / "pictures3"
HITTERS = ROOT / "train" / "labels" / "hitters"


def _dot(doc: dict, f: int):
    sh = doc["shuttle"]
    i = f - doc["video"]["start_frame"]
    for d in (0, -1, 1, -2, 2, -3, 3):
        j = i + d
        if 0 <= j < len(sh["frame"]) and sh["x_px"][j] is not None:
            return np.array([sh["x_px"][j], sh["y_px"][j]])
    return None


def arm_tracks(doc: dict, pf: np.ndarray, m: dict):
    """Per player (2 places on the moment's side): {pose index: (wrist xy or None, box)},
    followed from the moment's middle by box overlap; and the side length of the cut-out."""
    poses = doc["poses"]
    f, frames = m["frame"], m["frames"]
    i0 = int(np.argmin(np.abs(pf - f)))
    slots = _slot_people(poses[i0]["people"])
    slots = slots[:2] if m["near"] else slots[2:]
    lo, hi = frames[0] - 6, frames[-1] + 6
    out, sides = [], []
    for q in slots:
        if q is None:
            out.append(None)
            sides.append(None)
            continue
        h = q["box"][3] - q["box"][1]
        sides.append(int(np.clip(WIDTH_BODY * h, 48, 700)))
        tr = {i0: q}
        for step in (-1, 1):
            i, box = i0, q["box"]
            while 0 <= i + step < len(poses) and lo <= pf[i + step] <= hi:
                i += step
                people = [p for p in poses[i]["people"] if p.get("on_court")]
                if not people:
                    continue
                ov = iou_matrix(np.array([box], float), np.array([p["box"] for p in people], float))[0]
                if ov.max() < 0.3:
                    break
                box = people[int(ov.argmax())]["box"]
                tr[i] = people[int(ov.argmax())]
        pts = {}
        last = None
        for i in sorted(tr, key=lambda i: abs(i - i0)):
            p = tr[i]
            kp = p.get("kpts")
            ws = [np.array(kp[w][:2]) for w in (9, 10) if kp and kp[w][2] >= MIN_CONF]
            dot = _dot(doc, int(pf[i]))
            ref = dot if dot is not None else last
            w = None
            if ws:
                w = min(ws, key=lambda w: 0 if ref is None else np.hypot(*(w - ref)))
                last = w
            x1, y1, x2, y2 = p["box"]
            c = w if w is not None else np.array([(x1 + x2) / 2, y1 + 0.3 * (y2 - y1)])
            if dot is not None and np.hypot(*(c - dot)) <= NEAR_DOT * (y2 - y1):
                c = (c + dot) / 2  # keep both the racket and the shuttle in view
            pts[i] = (c, p["box"])
        out.append(pts)
    return out, sides


def centre_at(pts: dict, pf: np.ndarray, g: int) -> np.ndarray:
    ks = sorted(pts)
    fs = pf[ks]
    if g <= fs[0]:
        return pts[ks[0]][0]
    if g >= fs[-1]:
        return pts[ks[-1]][0]
    j = int(np.searchsorted(fs, g))
    a, b = ks[j - 1], ks[j]
    t = (g - pf[a]) / max(pf[b] - pf[a], 1)
    return (1 - t) * pts[a][0] + t * pts[b][0]


def hitter_of(m: dict, tracks, pf: np.ndarray, clicks: dict) -> list:
    out = []
    for h in m["hits"]:
        ck = clicks.get(str(h))
        who = None
        if ck:
            i = int(np.argmin(np.abs(pf - ck["frame"])))
            best = 0.3
            for s, pts in enumerate(tracks):
                if pts and i in pts:
                    ov = iou_matrix(np.array([ck["box"]], float), np.array([pts[i][1]], float))[0, 0]
                    if ov > best:
                        best, who = ov, s
        out.append(who)
    return out


def cut(img: np.ndarray, c: np.ndarray, s: int) -> bytes:
    x0, y0 = int(c[0] - s / 2), int(c[1] - s / 2)
    H, W = img.shape[:2]
    pad = np.zeros((s, s, 3), np.uint8)
    a, b = max(0, x0), max(0, y0)
    cc, d = min(W, x0 + s), min(H, y0 + s)
    if cc > a and d > b:
        pad[b - y0 : d - y0, a - x0 : cc - x0] = img[b:d, a:cc]
    small = cv2.resize(pad, (SIZE, SIZE), interpolation=cv2.INTER_AREA if s > SIZE else cv2.INTER_CUBIC)
    _, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return buf.tobytes()


def main() -> None:
    only = set(sys.argv[1:])
    nets = [HitNet.load(p, "cpu") for p in pc.PANEL]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, lab, kind in pc.matches():
        if only and name not in only:
            continue
        if (OUT / f"{name}.pkl").exists() and not only:
            print(f"{name}: exists, skipped", flush=True)
            continue
        t0 = time.time()
        info, found = pc.moments_of(name, lab, kind, nets)
        doc = picker_doc(name) if kind == "train" else json.loads((pc.BENCH_RUN / name / "frames.json").read_text())
        pf = np.array([p["frame"] for p in doc["poses"]])
        clicks = json.loads((HITTERS / f"{name}.json").read_text())["hitters"] if (HITTERS / f"{name}.json").exists() else {}
        want: dict[int, list[tuple[int, int, int]]] = {}
        for i, m in enumerate(found):
            tracks, sides = arm_tracks(doc, pf, m)
            m["hitter"] = hitter_of(m, tracks, pf, clicks)
            m["centres"] = [None if t is None else [centre_at(t, pf, g).tolist() for g in m["frames"]] for t in tracks]
            m["sides"] = sides
            m["jpgs"] = [[b""] * len(m["frames"]) for _ in tracks]
            del m["squares"]
            for s, t in enumerate(tracks):
                if t is None:
                    continue
                for k, g in enumerate(m["frames"]):
                    want.setdefault(g, []).append((i, s, k))
        path = info["video"] if Path(info["video"]).is_absolute() else str(ROOT / info["video"])
        cap = cv2.VideoCapture(path)
        fr, last = 0, max(want)
        while fr <= last:
            if fr in want:
                ok, img = cap.read()
                if not ok:
                    break
                for i, s, k in want[fr]:
                    m = found[i]
                    m["jpgs"][s][k] = cut(img, np.array(m["centres"][s][k]), m["sides"][s])
            elif not cap.grab():
                break
            fr += 1
        cap.release()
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
        info.update(size=SIZE, width_body=WIDTH_BODY, version=3)
        with open(OUT / f"{name}.pkl", "wb") as fh:
            pickle.dump({"info": info, "moments": found}, fh)
        hs = [w for m in found if m["source"] in ("flag", "label") for w in m["hitter"]]
        print(f"{name}: {len(found)} moments, hits in flagged/label moments {len(hs)}, hitter known "
              f"{sum(w is not None for w in hs)}, {time.time() - t0:.0f} s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
