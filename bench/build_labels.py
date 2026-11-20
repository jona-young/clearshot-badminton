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

--events-only: only hits, rally ends and landings (about 10 min per minute of video, against
about an hour for everything). No CVAT and no shuttle review: the court corners come from
bench/clips/<clip>.court.json (a window opens to click them if it doesn't exist), players are
p1/p2 (team A, near side at the start) and p3/p4 (team B), or p1/p2 in singles.

--serves-only: a training match in train/ (train/clips/<match>.mp4, labelled with
shuttle_label.py --train): each rally has only its serve and its rally end. Like
--events-only otherwise; written to train/labels/<match>.json, never to bench/labels/.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
sys.path.insert(0, str(BENCH))
from labels import ClipLabels, Part  # noqa: E402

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
    clip, root = args.clip, args.root
    wip = json.loads((root / "labels" / "wip" / f"{clip}.json").read_text())
    cap = cv2.VideoCapture(str(root / "clips" / f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = (
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n != wip["frame_count"]:
        raise SystemExit(f"labeller file has {wip['frame_count']} frames, the clip has {n}")
    problems: list[str] = []
    if args.events_only:
        tracks = []
        corner = dict(zip(CORNERS, court_corners(clip, root), strict=True))
        ids = ["p1", "p2"] if args.format == "singles" else ["p1", "p2", "p3", "p4"]
        players = {pid: {"team": "A" if pid in ("p1", "p2") else "B", "boxes": {}} for pid in ids}
    else:
        tracks = cvat_tracks(args.task or clip)
        # Court corners: CVAT holds the corrected ones.
        corner = {
            t["attrs"].get("name"): at(t["shapes"], 0) for t in tracks if t["label"] == "corner"
        }
        if missing := [c for c in CORNERS if not corner.get(c)]:
            problems.append(f"CVAT has no corner on frame 0 for: {', '.join(missing)}")
        players = {}

    # Players: every CVAT track with the same id is one player (drafts may be split in pieces).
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
            if args.serves_only and len(rh) > 1:
                problems.append(f"rally ending {e} has {len(rh)} hits; only the serve is wanted")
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

    if bad := sorted({p for _, p in hits} - set(players)):
        problems.append(f"hits by players who aren't in this clip: {bad}")

    # Shuttle: only inside rallies, and every frame there must be reviewed.
    shuttle, unreviewed = [], []
    for r in [] if args.events_only else rallies:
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
    if args.serves_only:
        parts = [Part.serves]
    elif args.events_only:
        parts = [Part.events]
    else:
        parts = [Part.events, Part.shuttle, Part.players]
    return {
        "kind": "clearshot.bench.labels",
        "version": 1,
        "parts": [str(p) for p in parts],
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
                if not args.events_only
            ],
        },
    }


def court_corners(clip: str, root: Path = BENCH) -> list[list[float]]:
    """The clip's court corners from <root>/clips/<clip>.court.json; if it doesn't exist, click
    them on frame 0 (same window as phase0 --court) and save it."""
    from clearshot.court import CourtPlane

    path = root / "clips" / f"{clip}.court.json"
    if not path.exists():
        from clearshot.phase0.court_picker import pick_points

        cap = cv2.VideoCapture(str(root / "clips" / f"{clip}.mp4"))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"could not read frame 0 of {clip}.mp4")
        points = pick_points(frame)
        if points is None:
            raise SystemExit("no court points clicked: not written")
        CourtPlane(points).save(path)
        print(f"saved {path}")
    return CourtPlane.load(path).corners_px.round(1).tolist()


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
    parser.add_argument(
        "--events-only",
        action="store_true",
        help="only hits, rally ends and landings: no CVAT, no shuttle review (see above)",
    )
    parser.add_argument(
        "--serves-only",
        action="store_true",
        help="a training match in train/: only each rally's serve and end (see above)",
    )
    parser.add_argument(
        "--format",
        choices=["singles", "doubles"],
        help="singles or doubles (--events-only)",
    )
    args = parser.parse_args()
    args.events_only |= args.serves_only
    args.root = TRAIN if args.serves_only else BENCH
    if args.events_only and not args.format:
        parser.error("--events-only and --serves-only need --format singles or doubles")

    doc = build(args)
    labels = ClipLabels.model_validate(doc)  # the same check bench.py will use
    out = args.root / "labels" / f"{args.clip}.json"
    out.write_text(json.dumps(doc, indent=1) + "\n")
    shots = sum(len(r.hits) for r in labels.rallies)
    print(
        f"wrote {out}: {len(labels.rallies)} rallies, {shots} hits, "
        f"{sum(r.landing is not None for r in labels.rallies)} landings, "
        f"{len(labels.shuttle)} shuttle points, {len(labels.players)} players"
        + (" (serves only)" if args.serves_only else " (events only)" if args.events_only else "")
    )


if __name__ == "__main__":
    main()
