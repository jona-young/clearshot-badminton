"""The shot type model's numbers for every labelled hit, made by the pipeline's own code.

For each match: per labelled hit (serves left out), the 50 numbers of clearshot.shot_type, with
the hit's flight fitted as the pipeline does (match_build._fit_after) and pulled toward the
who-hit pick's feet. The who-hit pick is fair: the which-of-2 model is retrained on the clicked
hitters of all OTHER matches (as bench/hit_who.py), then picks among the hitting side's players
(side of the net from bench/hit_sides.py). So a match's numbers look like the pipeline's on a
match it has never seen.

Saved in bench/outputs/shot_table/<match>.npz (not in git): x (hits x 50), frame, type (the
label, "unsure" included). bench/shot_train.py trains and scores on them.

    uv run --project pipeline --extra cuda python bench/shot_table.py BR01 BR02 BR03
    ... --dots DIR    # frames.json with other dots: DIR/<match>/frames.json where it exists

The who-hit records (candidates and their inputs per labelled hit) take a few minutes a match;
they are kept in bench/outputs/shot_table/who/<match>.pkl and reused.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import types
from pathlib import Path

import hit_who as hw
import numpy as np
import torch
from clearshot.court import CourtPlane
from clearshot.follow import follow
from clearshot.hit_detect.who import candidates, fill_at_hit, fill_by_look, pair_inputs
from clearshot.match_build import _fit_after, hitter_lookup
from clearshot.phase0.shuttle_clean import from_block
from clearshot.physics.calibrate import calibrate_court
from clearshot.shot_type import HitIn, numbers
from clearshot.weights import REPO_ROOT
from hit_sides import hit_sides
from labels import load

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
OUTPUTS = (
    TRAIN / "clips"
).resolve().parent / "outputs"  # outputs live in the main checkout
SAVE = BENCH / "outputs" / "shot_table"
WHO_ARGS = types.SimpleNamespace(iters=3000, batch=128, width=64, dropout=0.2, seed=0)


def load_doc(match: str, dots: Path | None) -> dict:
    p = dots / match / "frames.json" if dots is not None else None
    if p is None or not p.exists():
        p = OUTPUTS / match / "frames.json"
    return json.loads(p.read_text())


def who_records(match: str, doc: dict, device: str) -> list[dict]:
    """Per labelled hit: frame, the candidates' (frame, box), their pair inputs and which
    one was clicked (None if not clicked or no pair)."""
    cache = SAVE / "who" / f"{match}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    t0 = time.monotonic()
    labels = load(TRAIN / "labels" / f"{match}.json")
    fps = doc["video"]["fps"]
    poses = doc["poses"]
    tracks = follow(poses, fps)
    look = hw.Look(REPO_ROOT / doc["video"]["path"], device)
    pf = np.array([p["frame"] for p in poses])
    side = dict(hit_sides(doc, labels))
    hp = hw.HITTERS / f"{match}.json"
    clicks = json.loads(hp.read_text())["hitters"] if hp.exists() else {}
    out = []
    for r in labels.rallies:
        for h in r.hits:
            near = side.get(h.frame)
            if near is None:
                out.append({"frame": h.frame, "boxes": [], "x": None, "y": None})
                continue
            ft = fill_at_hit(poses, tracks, h.frame, near, fps)
            ft = fill_by_look(poses, ft, h.frame, near, fps, look)
            cands = candidates(poses, ft, h.frame, near)
            boxes = [
                (hw.hitter_boxes(poses, ft, pf, k, h.frame) or [None])[0] for k in cands
            ]
            x = y = None
            if len(cands) == 2:
                x = pair_inputs(doc, ft, cands, h.frame, pf)
                num = hw.clicked_number(poses, ft, pf, clicks.get(str(h.frame)))
                hit = [k == num for k in cands]
                if sum(hit) == 1:
                    y = hit.index(True)
            out.append({"frame": h.frame, "boxes": boxes, "x": x, "y": y})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    print(
        f"  {match}: who-hit records for {len(out)} hits ({time.monotonic() - t0:.0f} s)"
    )
    return out


def fair_picks(
    match: str, recs: dict[str, list[dict]], device: str
) -> dict[int, tuple]:
    """hit frame -> (body-point frame, box) picked by which-of-2 trained without this match."""
    xs = [
        r["x"] for m, rs in recs.items() if m != match for r in rs if r["y"] is not None
    ]
    ys = [
        r["y"] for m, rs in recs.items() if m != match for r in rs if r["y"] is not None
    ]
    net = hw.train(np.stack(xs), np.array(ys, np.int64), WHO_ARGS, device).eval()
    pick = {}
    for r in recs[match]:
        if r["x"] is not None:
            with torch.no_grad():
                i = int(net(torch.from_numpy(r["x"][None]).to(device))[0].argmax())
        elif len(r["boxes"]) == 1:
            i = 0
        else:
            continue
        if r["boxes"][i] is not None:
            pick[r["frame"]] = r["boxes"][i]
    return pick


def foot_of(poses: list[dict], pf: np.ndarray, pk) -> list[float] | None:
    """The feet (court m) of the person whose box overlaps the picked box most (IoU > 0.5)."""
    from clearshot.phase0.pose import iou_matrix

    i = int(np.argmin(np.abs(pf - pk[0])))
    people = [q for q in poses[i]["people"] if q.get("foot_m")]
    if not people:
        return None
    ov = iou_matrix(
        np.array([pk[1]], float), np.array([q["box"] for q in people], float)
    )[0]
    k = int(ov.argmax())
    return [float(v) for v in people[k]["foot_m"][:2]] if ov[k] > 0.5 else None


def run(match: str, recs: dict[str, list[dict]], dots: Path | None, device: str) -> str:
    t0 = time.monotonic()
    doc = load_doc(match, dots)
    labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
    shots = json.loads((TRAIN / "labels" / "shots" / f"{match}.json").read_text())
    typ = {int(f): t for f, t in shots["types"]}
    v = doc["video"]
    fps, n = v["fps"], v["frame_count"]
    court = CourtPlane.from_dict(doc["court"])
    cam, _ = calibrate_court(court, v["width"], v["height"])
    track = from_block(doc["shuttle"])
    x, y, vis = track.x, track.y, track.source > 0
    poses = doc["poses"]
    pf = np.array([p["frame"] for p in poses])
    hitter_at = hitter_lookup(poses)
    pick = fair_picks(match, recs, device)
    near_of = dict(hit_sides(doc, load(TRAIN / "labels" / f"{match}.json")))
    hits, frames, labs = [], [], []
    for r in labels["rallies"]:
        hf = [h["frame"] for h in r["hits"]]
        for j, f in enumerate(hf):
            t = typ.get(f)
            if j == 0 or t is None or t == "serve" or near_of.get(f) is None:
                continue
            last = j == len(hf) - 1
            until = int(min(max(r["end_frame"] if last else hf[j + 1], f + 1), n - 1))
            pk = pick.get(f)
            npk = None if last else pick.get(hf[j + 1])
            foot = None if pk is None else foot_of(poses, pf, pk)
            nfoot = None if npk is None else foot_of(poses, pf, npk)
            fit, t_last, feet_y = _fit_after(
                cam, x, y, vis, fps, f, near_of[f], until, last, hitter_at, foot, nfoot
            )
            hits.append(HitIn(f, near_of[f], until, last, fit, t_last, feet_y, pk, npk))
            frames.append(f)
            labs.append(t)
    video = REPO_ROOT / v["path"]
    xs = numbers(doc, video, court, hits, x, y, vis, device)
    SAVE.mkdir(parents=True, exist_ok=True)
    np.savez(SAVE / f"{match}.npz", x=xs, frame=np.array(frames), type=np.array(labs))
    ok = int(xs[:, 2].sum())
    return (
        f"{match}: {len(hits)} hits, picks {sum(h.pick is not None for h in hits)}, "
        f"flights {ok} ({time.monotonic() - t0:.0f} s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("matches", nargs="+", help="matches to make tables for")
    ap.add_argument("--dots", type=Path, help="DIR/<match>/frames.json with other dots")
    ap.add_argument(
        "--who-from",
        nargs="*",
        help="matches whose clicked hitters train which-of-2 (default: all BR)",
    )
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    who = args.who_from or sorted(p.stem for p in (TRAIN / "labels").glob("BR*.json"))
    recs = {
        m: who_records(m, load_doc(m, args.dots), device)
        for m in sorted(set(who) | set(args.matches))
    }
    for m in args.matches:
        print(run(m, recs, args.dots, device), flush=True)


if __name__ == "__main__":
    main()
