"""`clearshot phase0`: stock models on a club video -> annotated.mp4, frames.json, summary.txt.

Passes over the video:
  1. sample up to 1800 frames for TrackNet's median background
  2. TrackNet on every frame (streamed); detector + pose every `pose_stride` frames
  3. InpaintNet over the shuttle track, then render the annotated video
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from clearshot.court import CourtPlane

MEDIAN_SAMPLES = 1800


@dataclass
class VideoInfo:
    path: Path
    fps: float
    width: int
    height: int
    frame_count: int
    start: int
    end: int  # exclusive

    @property
    def n(self) -> int:
        return self.end - self.start


def probe(path: Path, start_s: float, end_s: float | None) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if not 0 < count < fps * 24 * 3600:
        # No usable count in the header (common for WebM from browsers / MediaRecorder):
        # count by decoding once.
        print("frame count missing from header: counting frames...", file=sys.stderr)
        count = 0
        while cap.grab():
            count += 1
    count = int(count)
    cap.release()
    start = int(round(start_s * fps))
    end = count if end_s is None else min(count, int(round(end_s * fps)))
    if end <= start:
        raise SystemExit(f"empty range: frames {start}..{end} of {count}")
    return VideoInfo(path, fps, w, h, count, start, end)


def frames(info: VideoInfo, step: int = 1):
    """Yield (absolute frame index, BGR frame) for every `step`-th frame in range."""
    cap = cv2.VideoCapture(str(info.path))
    if info.start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, info.start)
    try:
        for f in range(info.start, info.end):
            if (f - info.start) % step:
                if not cap.grab():
                    return
                continue
            ok, img = cap.read()
            if not ok:
                return
            yield f, img
    finally:
        cap.release()


def read_frame(info: VideoInfo, f: int) -> np.ndarray:
    for _, img in frames(VideoInfo(**{**info.__dict__, "start": f, "end": f + 1})):
        return img
    raise SystemExit(f"cannot read frame {f}")


class Progress:
    def __init__(self, label: str, total: int) -> None:
        self.label, self.total, self.t0, self.next = label, max(total, 1), time.perf_counter(), 0.0

    def __call__(self, done: int) -> None:
        frac = done / self.total
        if frac >= self.next or done == self.total:
            dt = time.perf_counter() - self.t0
            print(f"  {self.label}: {frac:4.0%}  ({dt:5.1f}s)", file=sys.stderr, flush=True)
            self.next = frac + 0.1


@dataclass
class Timer:
    totals: dict[str, float] = field(default_factory=dict)

    def add(self, key: str, t0: float) -> None:
        self.totals[key] = self.totals.get(key, 0.0) + time.perf_counter() - t0


def resolve_court(info: VideoInfo, court_path: Path | None) -> CourtPlane | None:
    if court_path is None:
        return None
    if court_path.exists():
        return CourtPlane.load(court_path)
    from clearshot.phase0.court_picker import pick_points

    print(f"{court_path} not found: opening the court picker", file=sys.stderr)
    points = pick_points(read_frame(info, info.start))
    if points is None:
        raise SystemExit("court picking cancelled")
    court = CourtPlane(points)
    court_path.parent.mkdir(parents=True, exist_ok=True)
    court.save(court_path)
    print(f"saved {court_path}", file=sys.stderr)
    return court


def run(
    video: Path,
    out_dir: Path,
    court_path: Path | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
    pose_fps: float = 12.0,
    device: str = "cuda",
    batch_size: int = 16,
    amp: bool = True,
    render: bool = True,
) -> None:
    import torch  # noqa: F401  (loads the CUDA libs onnxruntime-gpu links against)

    from clearshot.phase0.pose import IouTracker, PersonDetector, PoseEstimator, foot_point
    from clearshot.phase0.shuttle import (
        HEIGHT,
        WIDTH,
        ShuttleTracker,
        median_frame,
        to_model_frame,
    )
    from clearshot.phase0.shuttle_chain import chain_track
    from clearshot.phase0.shuttle_clean import clean as clean_shuttle
    from clearshot.phase0.shuttle_clean import to_block
    from clearshot.phase0.shuttle_pick import Scene, load_picker, pick_track

    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU (slow)", file=sys.stderr)
        device = "cpu"

    info = probe(video, start_s, end_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    court = resolve_court(info, court_path)
    if court is not None:
        court.save(out_dir / "court.json")
    pose_stride = max(1, round(info.fps / pose_fps))
    print(
        f"{video.name}: {info.width}x{info.height} @ {info.fps:.2f} fps, frames "
        f"{info.start}..{info.end} ({info.n / info.fps:.1f}s), pose every {pose_stride} frames",
        file=sys.stderr,
    )
    timer = Timer()
    t_all = time.perf_counter()

    # ---- pass 1: median background ------------------------------------------------------
    t0 = time.perf_counter()
    step = max(1, info.n // MEDIAN_SAMPLES)
    median = median_frame([to_model_frame(img) for _, img in frames(info, step)], device)
    timer.add("median (decode + sample)", t0)

    # ---- pass 2: TrackNet every frame, pose every pose_stride frames ---------------------
    tracker = ShuttleTracker(device=device, batch_size=batch_size, amp=amp)
    detector, poser = PersonDetector(device), PoseEstimator(device)
    ids = IouTracker()
    tracker.begin(median)

    n = info.n
    sx = np.full(n, np.nan)
    sy = np.full(n, np.nan)
    sconf = np.full(n, np.nan)
    ssrc = np.zeros(n, dtype=np.int8)
    w_scale, h_scale = info.width / WIDTH, info.height / HEIGHT

    candidates: list[list[list[float]]] = [[] for _ in range(n)]

    def take(results) -> None:
        for i, pt, cands in results:
            if i >= n:
                continue
            if pt is not None:
                sx[i], sy[i], sconf[i], ssrc[i] = pt[0] * w_scale, pt[1] * h_scale, pt[2], 1
            candidates[i] = [
                [round(cx * w_scale, 1), round(cy * h_scale, 1), round(pk, 3)]
                for cx, cy, pk in cands
            ]

    poses: list[dict] = []
    prog = Progress("track", n)
    seen = 0
    t_decode = time.perf_counter()
    for f, img in frames(info):
        timer.add("decode", t_decode)
        i = f - info.start
        t0 = time.perf_counter()
        take(tracker.push(to_model_frame(img)))
        timer.add("tracknet", t0)

        if i % pose_stride == 0:
            t0 = time.perf_counter()
            boxes, scores = detector(img)
            timer.add("detect", t0)
            t0 = time.perf_counter()
            kpts, kscores = poser(img, boxes)
            timer.add("pose", t0)
            people = []
            triples = zip(boxes, kpts, kscores, strict=True)
            feet = np.array([foot_point(b, k, s) for b, k, s in triples]).reshape(-1, 2)
            on = court.on_court(feet) if court is not None and len(feet) else [True] * len(boxes)
            on_idx = [j for j in range(len(boxes)) if on[j]]
            track_ids = ids.update(boxes[on_idx]) if on_idx else ids.update(np.zeros((0, 4)))
            id_of = dict(zip(on_idx, track_ids, strict=True))
            for j in range(len(boxes)):
                p = {
                    "id": id_of.get(j),
                    "box": [round(float(v), 1) for v in boxes[j]],
                    "score": round(float(scores[j]), 3),
                    "on_court": bool(on[j]) if court is not None else None,
                    "foot_px": [round(float(v), 1) for v in feet[j]],
                }
                if court is not None:
                    p["foot_m"] = [round(float(v), 2) for v in court.to_court(feet[j])[0]]
                if on[j]:
                    p["kpts"] = [
                        [round(float(x), 1), round(float(y), 1), round(float(s), 3)]
                        for (x, y), s in zip(kpts[j], kscores[j], strict=True)
                    ]
                people.append(p)
            poses.append({"frame": f, "people": people})
        seen += 1
        prog(seen)
        t_decode = time.perf_counter()
    t0 = time.perf_counter()
    take(tracker.finish())
    timer.add("tracknet", t0)
    if seen < n:
        print(f"  video ended early: {seen} of {n} frames decoded", file=sys.stderr)
        n = seen
        sx, sy, sconf, ssrc = sx[:n], sy[:n], sconf[:n], ssrc[:n]

    # The shuttle is the learned picker's choice among every frame's candidate spots
    # (shuttle_pick.py); without its weights, the best chain through them (shuttle_chain.py).
    # Not upstream TrackNet's pick of the biggest spot per frame (sx, sy: no longer used).
    corners = court.corners_px if court is not None else None
    picker = load_picker()
    if picker is not None:
        scene = Scene(info.width, info.height, info.fps, corners, poses, info.start)
        raw = pick_track(candidates[:n], scene, picker)
        shuttle_model = "TrackNetV3 (stock) + shuttle picker + InpaintNet + shuttle_clean"
    else:
        raw = chain_track(candidates[:n], info.width, info.fps, corners)
        shuttle_model = "TrackNetV3 (stock) + chain + InpaintNet + shuttle_clean"
    t0 = time.perf_counter()
    inpainted = tracker.inpaint(raw, info.width, info.height)
    timer.add("inpaint", t0)
    t0 = time.perf_counter()
    track, clean_stats = clean_shuttle(inpainted, info.width, info.fps)
    timer.add("clean shuttle", t0)

    # ---- outputs -----------------------------------------------------------------------
    doc = {
        "kind": "clearshot.phase0.frames",
        "version": 1,
        "video": {
            "path": str(video),
            "fps": info.fps,
            "width": info.width,
            "height": info.height,
            "frame_count": info.frame_count,
            "start_frame": info.start,
            "end_frame": info.start + n,
        },
        "models": {
            "shuttle": shuttle_model,
            "detector": "YOLOX-m HumanArt (OpenMMLab ONNX)",
            "pose": "RTMPose-m body7 256x192 (OpenMMLab ONNX)",
            "tracker": "greedy IoU (phase 0 only)",
        },
        "court": None if court is None else court.to_dict(),
        "shuttle": to_block(track, info.start),
        "shuttle_raw": to_block(inpainted, info.start),  # before cleaning
        # every shuttle-like spot per frame, [x_px, y_px, peak], strongest first
        "shuttle_candidates": candidates[:n],
        "pose_stride": pose_stride,
        "poses": poses,
    }
    t0 = time.perf_counter()
    (out_dir / "frames.json").write_text(json.dumps(doc, separators=(",", ":")))
    timer.add("write json", t0)

    if court is not None:  # the rest of the pipeline needs the court points for the camera
        from clearshot.match_build import build_match

        t0 = time.perf_counter()
        match = build_match(doc, court, match_id=video.stem)
        (out_dir / "match.json").write_text(json.dumps(match, separators=(",", ":")))
        timer.add("match (hits, 3D fit)", t0)

    if render:
        t0 = time.perf_counter()
        render_video(info, n, track, poses, court, out_dir / "annotated.mp4")
        timer.add("render", t0)

    total = time.perf_counter() - t_all
    summary = summarize(info, n, raw, inpainted, poses, court, timer, total, device, pose_stride)
    summary += (
        f"\nshuttle cleaning: {clean_stats['spikes']} spikes fixed, {clean_stats['still']} "
        f"points on still things dropped, {clean_stats['dropped']} points on other objects "
        f"dropped, {clean_stats['filled']} frames filled\n"
    )
    (out_dir / "summary.txt").write_text(summary)
    print(summary)


def render_video(info, n, track, poses, court, path: Path) -> None:
    from clearshot.phase0.render import VideoWriter, draw_court, draw_hud, draw_person, draw_shuttle

    writer = VideoWriter(path, info.fps, info.width, info.height)
    pose_by_frame = {p["frame"]: p["people"] for p in poses}
    current: list[dict] = []
    prog = Progress("render", n)
    try:
        for f, img in frames(VideoInfo(**{**info.__dict__, "end": info.start + n})):
            i = f - info.start
            current = pose_by_frame.get(f, current)
            if court is not None:
                draw_court(img, court.corners_px)
            for p in sorted(current, key=lambda p: bool(p.get("on_court", True))):
                draw_person(img, p)
            draw_shuttle(img, track.x, track.y, track.source, i)
            draw_hud(img, f, info.fps)
            writer.write(img)
            prog(i + 1)
    finally:
        writer.close()


def summarize(info, n, raw, track, poses, court, timer, total, device, pose_stride) -> str:
    dur = n / info.fps
    lines = [
        f"video        {info.path.name}  {info.width}x{info.height} @ {info.fps:.2f} fps",
        f"range        frames {info.start}..{info.start + n}  ({dur:.1f}s)",
        f"device       {device}",
        "",
        "shuttle",
        f"  tracknet visible   {raw.visible.mean():6.1%} of frames",
        f"  + inpaint          {track.visible.mean():6.1%} of frames "
        f"({int((track.source == 2).sum())} filled)",
    ]
    if raw.visible.any():
        c = raw.conf[raw.visible]
        med, p10 = np.median(c), np.percentile(c, 10)
        lines.append(f"  conf               median {med:.2f}, p10 {p10:.2f}")
    lines += ["  (visible % counts all frames, including between rallies: judge by eye)", ""]

    people = [len(p["people"]) for p in poses]
    lines += [
        f"people (every {pose_stride} frames, {len(poses)} pose frames)",
        f"  detected / frame   mean {np.mean(people):.1f}, max {max(people, default=0)}",
    ]
    if court is not None:
        on = [sum(1 for q in p["people"] if q["on_court"]) for p in poses]
        hist = Counter(on)
        dist = ", ".join(f"{k}: {v / len(on):.0%}" for k, v in sorted(hist.items()))
        n_ids = len({q["id"] for p in poses for q in p["people"] if q["id"] is not None})
        lines += [
            f"  on court / frame   mean {np.mean(on):.1f}   distribution {dist}",
            f"  track IDs created  {n_ids}  (ideal = players on court; more = ID switches)",
        ]
    else:
        lines.append("  no court given: every detection counted (use --court to filter)")

    lines += ["", f"timing (total {total:.1f}s = {total / dur:.2f}x realtime)"]
    for k, v in sorted(timer.totals.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {k:<26} {v:7.1f}s  ({v / dur * 60:5.1f}s per video minute)")
    return "\n".join(lines) + "\n"
