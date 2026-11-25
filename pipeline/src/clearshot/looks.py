"""What a player looks like: colours of head, shirt, shorts, lower legs and feet.

Each body part is a patch of the picture placed by the body points (e.g. the shirt is the
area between the shoulders and the hips). Its colours go into 16 bins: 12 for colour
(red, orange, yellow ...) for pixels that have clear colour, and 4 for pixels that don't
(black, dark grey, light grey, white). So "black shirt, white shorts, yellow socks" becomes
5 small lists of numbers, one per part. Two people look alike when their lists for the same
part are alike. A part whose body points weren't seen is left empty (nan).
"""

from __future__ import annotations

import cv2
import numpy as np

PARTS = ["head", "shirt", "shorts", "legs", "feet"]
N_BINS = 16
_MIN_CONF = 0.3
_MIN_PIXELS = 20
# COCO-17 body points
_NOSE, _EARS, _SHOULDERS, _HIPS, _KNEES, _ANKLES = 0, (3, 4), (5, 6), (11, 12), (13, 14), (15, 16)


def _bins(patch_bgr: np.ndarray) -> np.ndarray | None:
    px = patch_bgr.reshape(-1, 3)
    if len(px) < _MIN_PIXELS:
        return None
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    h, s, v = hsv[:, 0] / 180.0, hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    coloured = (s > 0.25) & (v > 0.2)
    out = np.zeros(N_BINS)
    np.add.at(out, np.minimum((h[coloured] * 12).astype(int), 11), 1.0)
    np.add.at(out, 12 + np.minimum((v[~coloured] * 4).astype(int), 3), 1.0)
    return out / out.sum()


def _rect(img, x0, y0, x1, y1) -> np.ndarray:
    H, W = img.shape[:2]
    x0, x1 = sorted((int(round(x0)), int(round(x1))))
    y0, y1 = sorted((int(round(y0)), int(round(y1))))
    return img[max(y0, 0) : min(y1, H), max(x0, 0) : min(x1, W)]


def person_look(img: np.ndarray, kpts, box) -> np.ndarray:
    """len(PARTS) x N_BINS colour bins for one person; a row is nan if that part wasn't seen."""
    kp = np.asarray(kpts, float)
    ok = kp[:, 2] >= _MIN_CONF
    x1, y1, x2, y2 = box
    out = np.full((len(PARTS), N_BINS), np.nan)

    def mid(ids):
        ids = [i for i in ids if ok[i]]
        return kp[ids, :2].mean(0) if ids else None

    sh, hp, kn, an = mid(_SHOULDERS), mid(_HIPS), mid(_KNEES), mid(_ANKLES)
    width = abs(kp[_SHOULDERS[0], 0] - kp[_SHOULDERS[1], 0]) if ok[list(_SHOULDERS)].all() else None
    w = max(width or (x2 - x1) * 0.3, 4.0)
    patches = {}
    if sh is not None:  # head: from the top of the box to the shoulders, around the head
        cx = mid([_NOSE, *_EARS])
        cx = cx[0] if cx is not None else sh[0]
        patches["head"] = _rect(img, cx - 0.35 * w, y1, cx + 0.35 * w, sh[1] - 0.1 * (sh[1] - y1))
    if sh is not None and hp is not None:  # shirt: the middle of the trunk
        d = hp[1] - sh[1]
        cx = (sh[0] + hp[0]) / 2
        patches["shirt"] = _rect(
            img, cx - 0.35 * w, sh[1] + 0.15 * d, cx + 0.35 * w, hp[1] - 0.1 * d
        )
    if hp is not None and kn is not None:  # shorts: hips to halfway down the thighs
        d = kn[1] - hp[1]
        patches["shorts"] = _rect(img, hp[0] - 0.4 * w, hp[1], hp[0] + 0.4 * w, hp[1] + 0.5 * d)
    if ok[list(_KNEES)].any() and ok[list(_ANKLES)].any():  # lower legs, each leg on its own
        strips = []
        for k, a in zip(_KNEES, _ANKLES, strict=True):
            if ok[k] and ok[a]:
                (kx, ky), (ax, ay) = kp[k, :2], kp[a, :2]
                hw = 0.12 * w
                strips.append(_rect(img, min(kx, ax) - hw, ky, max(kx, ax) + hw, ay).reshape(-1, 3))
        if strips:
            patches["legs"] = np.concatenate(strips)
    if an is not None:  # feet: from the ankles to the bottom of the box
        patches["feet"] = _rect(img, an[0] - 0.4 * w, an[1] - 0.05 * (y2 - y1), an[0] + 0.4 * w, y2)
    for i, name in enumerate(PARTS):
        if name in patches:
            b = _bins(patches[name])
            if b is not None:
                out[i] = b
    return out


def look_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 = same colours, 1 = nothing in common; the average over parts both have."""
    both = ~np.isnan(a[:, 0]) & ~np.isnan(b[:, 0])
    if not both.any():
        return np.nan
    return float(np.mean(1.0 - np.sqrt(a[both] * b[both]).sum(axis=1)))


def video_looks(path: str, poses: list[dict], keep) -> dict[tuple[int, int], np.ndarray]:
    """{(pose index, person index): look} for the people keep(person) says yes to, reading
    the video once from start to end."""
    cap = cv2.VideoCapture(str(path))
    want = {p["frame"]: i for i, p in enumerate(poses)}
    out: dict[tuple[int, int], np.ndarray] = {}
    f = 0
    last = max(want) if want else -1
    while f <= last:
        if f in want:
            okr, img = cap.read()
            if not okr:
                break
            i = want[f]
            for j, q in enumerate(poses[i]["people"]):
                if keep(q):
                    out[i, j] = person_look(img, q["kpts"], q["box"])
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return out
