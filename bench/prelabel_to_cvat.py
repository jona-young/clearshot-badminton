"""Convert phase0 frames.json pre-labels into a "CVAT for video 1.1" annotation file.

Writes one `shuttle` points track (frames without a detection are marked outside, i.e. hidden)
and, if the run had court corners, four `corner` points on frame 0. Inpainted shuttle frames
are guesses rather than detections, so they are dropped (hidden) unless --keep-inpaint is set.

    python3 bench/prelabel_to_cvat.py                # every bench/outputs/prelabel/<clip>/
    python3 bench/prelabel_to_cvat.py 008 --keep-inpaint

Output: bench/outputs/prelabel/<clip>/cvat.xml. Upload it in CVAT with the task's
Actions -> Upload annotations, format "CVAT 1.1".
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

PRELABEL = Path(__file__).resolve().parent / "outputs" / "prelabel"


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


def convert(frames_json: Path, keep_inpaint: bool) -> tuple[ET.Element, dict[str, int]]:
    doc = json.loads(frames_json.read_text())
    sh = doc["shuttle"]
    keep = {"tracknet", "inpaint"} if keep_inpaint else {"tracknet"}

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

    counts = {s: sh["source"].count(s) for s in ("tracknet", "inpaint", "none")}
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
