"""Convert phase0 frames.json pre-labels into a "CVAT for video 1.1" annotation file.

Writes one `shuttle` points track (frames without a detection are marked outside, i.e. hidden),
four `corner` points on frame 0 if the run had court corners, and one `player` box track per
player with `id` and `team` set (see player_draft.py). Inpainted shuttle frames are guesses
rather than detections, so they are dropped (hidden) unless --keep-inpaint is set.

    uv run --project pipeline python bench/prelabel_to_cvat.py        # every prelabel run
    uv run --project pipeline python bench/prelabel_to_cvat.py 008 --keep-inpaint

Output, per clip in bench/outputs/prelabel/<clip>/:
  cvat.xml            upload in CVAT with the task's Actions -> Upload annotations, "CVAT 1.1"
  players_check.txt   frames where the player ids may be wrong: check these first
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

BENCH = Path(__file__).resolve().parent
PRELABEL = BENCH / "outputs" / "prelabel"
PLAYER_GAP = 15  # frames; a longer gap between detections hides the box instead of interpolating


def add_point(track: ET.Element, frame: int, xy: tuple[float, float], outside: bool) -> None:
    ET.SubElement(
        track,
        "points",
        frame=str(frame),
        outside=str(int(outside)),
        occluded="0",
        keyframe="1",
        points=f"{xy[0]:.1f},{xy[1]:.1f}",
        z_order="0",
    )


def add_box(track: ET.Element, frame: int, box: list[float], outside: bool, attrs: dict) -> None:
    x1, y1, x2, y2 = box
    el = ET.SubElement(
        track,
        "box",
        frame=str(frame),
        outside=str(int(outside)),
        occluded="0",
        keyframe="1",
        xtl=f"{x1:.1f}",
        ytl=f"{y1:.1f}",
        xbr=f"{x2:.1f}",
        ybr=f"{y2:.1f}",
        z_order="0",
    )
    for k, v in attrs.items():
        ET.SubElement(el, "attribute", name=k).text = v


def player_tracks(root: ET.Element, tracks: list[dict], n: int, stride: int, track_id: int) -> int:
    for tr in tracks:
        if not tr["samples"]:
            continue
        attrs = {"id": tr["id"], "team": tr["team"]}
        t = ET.SubElement(root, "track", id=str(track_id), label="player", source="auto")
        prev = None
        for f, box in tr["samples"]:
            if prev is not None and f - prev[0] > PLAYER_GAP:
                add_box(t, prev[0] + stride, prev[1], True, attrs)
            add_box(t, f, box, False, attrs)
            prev = (f, box)
        if prev[0] + stride < n:
            add_box(t, prev[0] + stride, prev[1], True, attrs)
        track_id += 1
    return track_id


def convert(frames_json: Path, keep_inpaint: bool) -> tuple[ET.Element, dict[str, int]]:
    doc = json.loads(frames_json.read_text())
    sh = doc["shuttle"]
    keep = {"tracknet", "cleaned", "filled"} | ({"inpaint"} if keep_inpaint else set())

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    track_id = 0

    track = ET.Element("track", id=str(track_id), label="shuttle", source="auto")
    last_xy: tuple[float, float] | None = None
    visible = False
    for f, x, y, src in zip(sh["frame"], sh["x_px"], sh["y_px"], sh["source"], strict=True):
        if src in keep and x is not None:
            last_xy = (x, y)
            add_point(track, f, last_xy, outside=False)
            visible = True
        elif visible:  # one outside keyframe hides the track until the next visible frame
            add_point(track, f, last_xy, outside=True)
            visible = False
    if len(track):
        root.append(track)
        track_id += 1

    court = doc.get("court")
    if court:
        for name, (x, y) in zip(court["corner_order"], court["corners_px"], strict=True):
            t = ET.SubElement(root, "track", id=str(track_id), label="corner", source="auto")
            add_point(t, 0, (x, y), outside=False)
            add_point(t, 1, (x, y), outside=True)  # corner exists on frame 0 only
            for p in t:
                ET.SubElement(p, "attribute", name="name").text = name
            track_id += 1

    from player_draft import draft_players

    name = frames_json.parent.name
    tracks, checks, fmt = draft_players(doc, BENCH / "clips" / f"{name}.mp4")
    player_tracks(root, tracks, doc["video"]["frame_count"], doc["pose_stride"], track_id)
    lines = [f"{name}: {fmt}, players drafted from phase0. Check these frames in CVAT:"]
    lines += [f"  frame {f:>5}  {why}" for f, why in checks] or ["  (none)"]
    frames_json.with_name("players_check.txt").write_text("\n".join(lines) + "\n")

    counts = {s: sh["source"].count(s) for s in ("tracknet", "inpaint", "none")}
    counts["players"] = len(tracks)
    counts["player checks"] = len(checks)
    return root, counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clips", nargs="*", help="clip names (default: all prelabel runs)")
    parser.add_argument(
        "--keep-inpaint", action="store_true", help="keep inpainted shuttle frames visible"
    )
    args = parser.parse_args()

    names = args.clips or sorted(p.parent.name for p in PRELABEL.glob("*/frames.json"))
    for name in names:
        src = PRELABEL / name / "frames.json"
        root, counts = convert(src, args.keep_inpaint)
        ET.indent(root)
        out = src.with_name("cvat.xml")
        ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
        print(f"{name}: {out}  ({', '.join(f'{k} {v}' for k, v in counts.items())})")


if __name__ == "__main__":
    main()
