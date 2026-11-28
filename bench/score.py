"""Scorecard metrics: compare what the pipeline predicted for one clip with its hand labels.

Pure functions, no I/O, so they can be tested on tiny made-up inputs. bench.py loads the
labels and the pipeline output, turns the output into a `Prediction`, and calls `score_clip`.

Metrics (all restricted to rallies, serve to rally end, because only those frames are labelled):
  shuttle   recall ("detection rate"): labelled-visible frames with a prediction within
            `tol` pixels; precision: predicted frames that are right (a prediction where the
            shuttle is hidden, or far from it, is wrong)
  hits      greedy one-to-one matching within +-0.1 s; precision and recall. Predicted hits
            between rallies are ignored (nothing is labelled there; people pass the shuttle
            back to the server), except in the 0.5 s before a serve; they are counted
            separately as "between", since a pipeline should report no shots there
  rallies   rally starts: a found rally starting within +-0.5 s of a labelled serve; found
            rallies that match none are extra (e.g. started by the shuttle passed back)
  winners   the team that serves a rally won the one before it (the winner serves next), so
            every rally but a clip's last has a known winner. Each such rally is compared with
            the found rally that overlaps it most: right, wrong, or none (no rally found, or
            no winner named)
  landing   landings matched within +-0.5 s (the fitted landing time is rougher than a hit's),
            error in cm on the court floor (static cameras only)
  players   ID switches: along each labelled player, how often the predicted id under them
            changes (boxes matched at IoU >= 0.5), plus how many labelled boxes were matched
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

HIT_TOL_S = 0.14  # half the closest gap between two bench hits (0.28 s): 4 frames at 30 fps
LANDING_TOL_S = 0.5
SHUTTLE_TOL_FRAC = 0.01  # 1% of image width: 19 px at 1080p
BOX_IOU = 0.5


@dataclass
class Prediction:
    """What the pipeline said about one clip, in clip frames and pixels. Fields the pipeline
    can't produce yet stay None, and their metrics are reported as not available."""

    shuttle: dict[int, tuple[float, float]]  # frame -> (x, y); missing = not seen
    hits: list[int] | None = None  # frames
    landings: list[tuple[int, float, float]] | None = (
        None  # (frame, x, y) on the court, metres
    )
    rally_starts: list[int] | None = None  # frames
    winners: list[tuple[int, int, str | None]] | None = None
    """per found rally: (start frame, end frame, winning team "A"/"B" or None)"""
    boxes: dict[int, list[tuple[int, list[float]]]] = field(default_factory=dict)
    """frame -> [(track id, [x1, y1, x2, y2]), ...] on the frames the pipeline sampled"""


def rally_frames(labels) -> list[int]:
    return [f for r in labels.rallies for f in range(r.hits[0].frame, r.end_frame + 1)]


def ratio(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


# ---- shuttle -----------------------------------------------------------------------------


def not_labelled(**counts: int) -> dict:
    """A metric the clip has no labels for: no rates, and zero counts so totals skip it."""
    return {"note": "not labelled", **counts}


def score_shuttle(labels, pred: Prediction) -> dict:
    if "shuttle" not in labels.parts:
        return not_labelled(
            recall=None,
            precision=None,
            median_error_px=None,
            correct=0,
            visible=0,
            predicted=0,
        )
    tol = SHUTTLE_TOL_FRAC * labels.clip.width
    truth = {int(f): (x, y) for f, x, y in labels.shuttle}
    frames = rally_frames(labels)
    hit = pred_n = true_n = 0
    errors = []
    for f in frames:
        t, p = truth.get(f), pred.shuttle.get(f)
        true_n += t is not None
        pred_n += p is not None
        if t is not None and p is not None:
            e = float(np.hypot(t[0] - p[0], t[1] - p[1]))
            if e <= tol:
                hit += 1
                errors.append(e)
    return {
        "recall": ratio(hit, true_n),
        "precision": ratio(hit, pred_n),
        "median_error_px": round(float(np.median(errors)), 1) if errors else None,
        "correct": hit,
        "visible": true_n,
        "predicted": pred_n,
    }


# ---- hits --------------------------------------------------------------------------------


def match_frames(truth: list[int], pred: list[int], tol: int) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of event frames, closest pairs first."""
    pairs = sorted(
        (abs(t - p), i, j)
        for i, t in enumerate(truth)
        for j, p in enumerate(pred)
        if abs(t - p) <= tol
    )
    used_t, used_p, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            out.append((i, j))
    return out


def score_hits(labels, pred: Prediction) -> dict:
    truth = [h.frame for r in labels.rallies for h in r.hits]
    if pred.hits is None:
        return {
            "precision": None,
            "recall": None,
            "labelled": len(truth),
            "note": "not predicted",
        }
    tol = max(1, round(HIT_TOL_S * labels.clip.fps))
    lead = round(0.5 * labels.clip.fps)
    windows = [(r.hits[0].frame - lead, r.end_frame) for r in labels.rallies]
    inside = [f for f in pred.hits if any(a <= f <= b for a, b in windows)]
    m = match_frames(truth, inside, tol)
    return {
        "precision": ratio(len(m), len(inside)),
        "recall": ratio(len(m), len(truth)),
        "matched": len(m),
        "predicted": len(inside),
        "labelled": len(truth),
        "between": len(pred.hits) - len(inside),
    }


# ---- rallies -----------------------------------------------------------------------------

RALLY_START_TOL_S = 0.5


def score_rallies(labels, pred: Prediction) -> dict:
    serves = [r.hits[0].frame for r in labels.rallies]
    if pred.rally_starts is None:
        return {
            "matched": None,
            "labelled": len(serves),
            "found": None,
            "note": "not predicted",
        }
    tol = max(1, round(RALLY_START_TOL_S * labels.clip.fps))
    m = match_frames(serves, pred.rally_starts, tol)
    return {"matched": len(m), "labelled": len(serves), "found": len(pred.rally_starts)}


def score_winners(labels, pred: Prediction) -> dict:
    team = {p.id: p.team for p in labels.players}
    rallies = labels.rallies
    truth = [(r, team[nxt.hits[0].player_id]) for r, nxt in pairwise(rallies)]
    if pred.winners is None:
        return {
            "right": None,
            "wrong": None,
            "known": len(truth),
            "note": "not predicted",
        }
    right = wrong = 0
    for r, t in truth:
        a, b = r.hits[0].frame, r.end_frame
        overlap = [(min(b, e) - max(a, s), w) for s, e, w in pred.winners]
        best = max(overlap, key=lambda o: o[0], default=(0, None))
        if best[0] > 0 and best[1] is not None:
            right += best[1] == t
            wrong += best[1] != t
    return {"right": right, "wrong": wrong, "known": len(truth)}


# ---- landings ----------------------------------------------------------------------------


def score_landings(labels, pred: Prediction, to_court) -> dict:
    """Labelled landings are pixels, predicted ones court metres; to_court maps pixel points
    (n, 2) to court metres (n, 2) using the labelled corners."""
    truth = [(r.landing.frame, *r.landing.p_px) for r in labels.rallies if r.landing]
    if pred.landings is None:
        return {
            "mean_error_cm": None,
            "matched": None,
            "labelled": len(truth),
            "note": "not predicted",
        }
    if "moving-camera" in labels.clip.tags:
        return {
            "mean_error_cm": None,
            "matched": None,
            "labelled": len(truth),
            "note": "moving camera",
        }
    tol = max(1, round(LANDING_TOL_S * labels.clip.fps))
    m = match_frames([t[0] for t in truth], [p[0] for p in pred.landings], tol)
    errs = []
    for i, j in m:
        a = to_court(np.array([truth[i][1:]]))[0]
        b = np.array(pred.landings[j][1:])
        errs.append(float(np.hypot(*(a - b))) * 100)
    return {
        "mean_error_cm": round(float(np.mean(errs)), 1) if errs else None,
        "matched": len(m),
        "labelled": len(truth),
    }


# ---- players -----------------------------------------------------------------------------


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def score_players(labels, pred: Prediction) -> dict:
    """For each labelled player, walk their boxes in frame order (only frames the pipeline also
    sampled), take the predicted box with the best IoU, and count changes of predicted id."""
    if "players" not in labels.parts:
        return not_labelled(id_switches=0, coverage=None, matched=0, boxes=0)
    switches = matched = total = 0
    for track in labels.player_boxes.tracks:
        last_id = None
        for s in track.samples:
            if s.frame not in pred.boxes:
                continue
            total += 1
            best = max(
                pred.boxes[s.frame], key=lambda tb: iou(s.bbox_px, tb[1]), default=None
            )
            if best is None or iou(s.bbox_px, best[1]) < BOX_IOU:
                continue
            matched += 1
            if last_id is not None and best[0] != last_id:
                switches += 1
            last_id = best[0]
    return {
        "id_switches": switches,
        "coverage": ratio(matched, total),
        "matched": matched,
        "boxes": total,
    }


def score_clip(labels, pred: Prediction, to_court) -> dict:
    return {
        "shuttle": score_shuttle(labels, pred),
        "hits": score_hits(labels, pred),
        "rallies": score_rallies(labels, pred),
        "winners": score_winners(labels, pred),
        "landing": score_landings(labels, pred, to_court),
        "players": score_players(labels, pred),
    }
