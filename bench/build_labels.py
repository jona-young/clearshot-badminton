"""Build the final ground-truth file bench/labels/<clip>.json for one clip.

Inputs:
  bench/labels/wip/<clip>.json   shuttle, hits, rally ends, landings (from shuttle_label.py)
  CVAT task named <clip>         court corners and player boxes, read from the local CVAT
                                 server's database (docker container `cvat_server`), so no export
  bench/clips/<clip>.mp4         fps, size, frame count

    uv run --project pipeline python bench/build_labels.py 001 --gym gymA --camera corner \\
        --tags bright-light background-shuttles

Rallies run from their first hit (the serve) to their rally end. Every frame inside a rally must
have been reviewed in the labeller; if not, nothing is written and the frames are listed.
Shuttle points between rallies are ignored. The result is checked with bench/labels.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from labels import ClipLabels  # noqa: E402

CORNERS = ["near-left", "near-right", "far-right", "far-left"]
STRIDE = 5

# Runs inside the CVAT server container; prints the task's corner and player tracks as JSON.
CVAT_QUERY = """
import json
from cvat.apps.engine.models import Task, LabeledTrack, TrackedShape, LabeledTrackAttributeVal
task = Task.objects.get(name=TASK)
out = []
labels = ['corner', 'player']
for tr in LabeledTrack.objects.filter(job__segment__task=task, label__name__in=labels):
    attrs = {a.spec.name: a.value for a in LabeledTrackAttributeVal.objects.filter(track=tr)}
    shapes = [[s.frame, s.outside, list(s.points)]
              for s in TrackedShape.objects.filter(track=tr).order_by('frame')]
    out.append({'label': tr.label.name, 'attrs': attrs, 'shapes': shapes})
print('JSON' + json.dumps(out))
"""


def cvat_tracks(task: str) -> list[dict]:
    code = f"TASK = {task!r}\n{CVAT_QUERY}"
    res = subprocess.run(
        [
            "docker",
            "exec",
            "cvat_server",
            "bash",
            "-c",
            'cd ~ && python3 manage.py shell -c "$0"',
            code,
        ],
        capture_output=True,
        text=True,
    )
    lines = [ln for ln in res.stdout.splitlines() if ln.startswith("JSON")]
    if res.returncode or not lines:
        raise SystemExit(f"could not read CVAT task {task!r}:\n{res.stderr[-2000:]}")
    return json.loads(lines[-1][4:])


def at(shapes: list, f: int) -> list[float] | None:
    """Track value at frame f the way CVAT shows it: linear between keyframes, hidden after an
    outside keyframe, held after the last keyframe."""
    if not shapes or f < shapes[0][0]:
        return None
    for (f0, out0, p0), (f1, _, p1) in zip(shapes, shapes[1:], strict=False):
        if f0 <= f < f1:
            if out0:
                return None
            t = (f - f0) / (f1 - f0)
            return [a + (b - a) * t for a, b in zip(p0, p1, strict=True)]
    last_f, last_out, last_p = shapes[-1]
    return None if last_out else list(last_p)


def build(args) -> dict:
    clip = args.clip
    wip = json.loads((BENCH / "labels" / "wip" / f"{clip}.json").read_text())
    cap = cv2.VideoCapture(str(BENCH / "clips" / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n != wip["frame_count"]:
        raise SystemExit(f"labeller file has {wip['frame_count']} frames, the clip has {n}")
    tracks = cvat_tracks(args.task or clip)
    problems: list[str] = []

    # Court corners: CVAT holds the corrected ones.
    corner = {t["attrs"].get("name"): at(t["shapes"], 0) for t in tracks if t["label"] == "corner"}
    if missing := [c for c in CORNERS if not corner.get(c)]:
        problems.append(f"CVAT has no corner on frame 0 for: {', '.join(missing)}")

    # Players: every CVAT track with the same id is one player (drafts may be split in pieces).
    players: dict[str, dict] = {}
    for t in tracks:
        if t["label"] != "player":
            continue
        pid, team = t["attrs"].get("id"), t["attrs"].get("team")
        p = players.setdefault(pid, {"team": team, "boxes": {}})
        if p["team"] != team:
            problems.append(
                f"player {pid} is on team {p['team']} in one track and {team} in another"
            )
        for f in range(0, n, STRIDE):
            if (box := at(t["shapes"], f)) is not None:
                if f in p["boxes"]:
                    problems.append(f"player {pid} has two boxes on frame {f}")
                p["boxes"][f] = [round(v, 1) for v in box]

    # Rallies: hits up to and including each rally end.
    hits = sorted((int(f), p) for f, p in wip["hits"])
    ends = sorted(int(f) for f in wip["rally_ends"])
    landings = {int(f): [x, y] for f, x, y in wip["landings"]}
    rallies, prev = [], -1
    for e in ends:
        rh = [(f, p) for f, p in hits if prev < f <= e]
        if not rh:
            problems.append(f"rally end at frame {e} has no hits before it")
        else:
            land = [f for f in landings if rh[-1][0] < f <= e]
            if len(land) > 1:
                problems.append(f"rally ending {e} has {len(land)} landings: {land}")
            rallies.append(
                {
                    "hits": [{"frame": f, "player_id": p} for f, p in rh],
                    "end_frame": e,
                    "landing": {"frame": land[0], "p_px": landings[land[0]]} if land else None,
                }
            )
        prev = e
    if late := [f for f, _ in hits if f > prev]:
        problems.append(f"hits after the last rally end (missing an `e`?): frames {late}")
    used = {r["landing"]["frame"] for r in rallies if r["landing"]}
    if stray := sorted(set(landings) - used):
        problems.append(f"landings outside any rally (or before its last hit): frames {stray}")

    # Shuttle: only inside rallies, and every frame there must be reviewed.
    shuttle, unreviewed = [], []
    for r in rallies:
        for f in range(r["hits"][0]["frame"], r["end_frame"] + 1):
            if not wip["reviewed"][f]:
                unreviewed.append(f)
            elif (p := wip["shuttle"][f]) is not None:
                shuttle.append([f, p[0], p[1]])
    if unreviewed:
        problems.append(f"{len(unreviewed)} unreviewed frames inside rallies: {ranges(unreviewed)}")

    if problems:
        raise SystemExit("not written:\n  " + "\n  ".join(problems))

    fmt = "singles" if len(players) == 2 else "doubles"
    return {
        "kind": "clearshot.bench.labels",
        "version": 1,
        "clip": {
            "name": clip,
            "gym": args.gym,
            "format": fmt,
            "camera": args.camera,
            "tags": args.tags,
            "fps": fps,
            "width": w,
            "height": h,
            "frame_count": n,
        },
        "court": {"corners_px": [[round(v, 1) for v in corner[c]] for c in CORNERS]},
        "players": [{"id": pid, "team": players[pid]["team"]} for pid in sorted(players)],
        "rallies": rallies,
        "shuttle": shuttle,
        "player_boxes": {
            "stride": STRIDE,
            "tracks": [
                {
                    "player_id": pid,
                    "samples": [
                        {"frame": f, "bbox_px": b} for f, b in sorted(players[pid]["boxes"].items())
                    ],
                }
                for pid in sorted(players)
            ],
        },
    }


def ranges(frames: list[int]) -> str:
    out, start = [], frames[0]
    for a, b in zip(frames, frames[1:] + [None], strict=True):
        if b != a + 1:
            out.append(f"{start}-{a}" if start != a else str(a))
            start = b
    return ", ".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clip")
    parser.add_argument("--gym", required=True)
    parser.add_argument("--camera", required=True, choices=["baseline", "corner"])
    parser.add_argument("--tags", nargs="*", default=[], help="hard conditions, e.g. bright-light")
    parser.add_argument("--task", help="CVAT task name (default: the clip name)")
    args = parser.parse_args()

    doc = build(args)
    labels = ClipLabels.model_validate(doc)  # the same check bench.py will use
    out = BENCH / "labels" / f"{args.clip}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    shots = sum(len(r.hits) for r in labels.rallies)
    print(
        f"wrote {out}: {len(labels.rallies)} rallies, {shots} hits, "
        f"{sum(r.landing is not None for r in labels.rallies)} landings, "
        f"{len(labels.shuttle)} shuttle points, {len(labels.players)} players"
    )


if __name__ == "__main__":
    main()
