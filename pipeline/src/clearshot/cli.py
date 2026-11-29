"""Command-line entry point. Stages get wired in as they are built."""

import argparse
import json
from pathlib import Path

import clearshot


def main() -> None:
    parser = argparse.ArgumentParser(prog="clearshot")
    parser.add_argument("--version", action="version", version=clearshot.__version__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("env", help="print torch / CUDA availability")

    sim = sub.add_parser("simulate", help="write a synthetic match JSON (physics simulator)")
    sim.add_argument("-o", "--out", type=Path, required=True, help="output .match.json path")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--rallies", type=int, default=10)
    sim.add_argument("--format", choices=["singles", "doubles"], default="singles")
    sim.add_argument("--fps", type=float, default=60.0)
    sim.add_argument("--pixel-noise", type=float, default=0.0, help="2D track noise, px (sigma)")
    sim.add_argument("--created-at", help="fixed ISO timestamp (for reproducible files)")

    w = sub.add_parser("weights", help="download + verify model weights into weights/")
    w.add_argument("names", nargs="*", help="archives to fetch (default: all)")
    w.add_argument("--force", action="store_true", help="re-download even if present")

    p0 = sub.add_parser("phase0", help="stock TrackNetV3 + RTMPose on a video (Gate 0)")
    p0.add_argument("video", type=Path)
    p0.add_argument("--out", type=Path, help="output dir (default: outputs/<video name>/)")
    p0.add_argument(
        "--court",
        type=Path,
        help="court corners JSON; if the file doesn't exist, a window opens to click them",
    )
    p0.add_argument("--start", type=float, default=0.0, help="start time, seconds")
    p0.add_argument("--end", type=float, help="end time, seconds")
    p0.add_argument("--pose-fps", type=float, default=12.0, help="pose sampling rate")
    p0.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p0.add_argument("--batch-size", type=int, default=16, help="TrackNet windows per batch")
    p0.add_argument("--no-amp", action="store_true", help="TrackNet in fp32 instead of fp16")
    p0.add_argument("--no-video", action="store_true", help="skip annotated.mp4")

    cl = sub.add_parser(
        "clean-shuttle", help="re-clean the shuttle in existing frames.json files (no GPU)"
    )
    cl.add_argument("frames", nargs="+", type=Path, help="frames.json files from phase0")

    mt = sub.add_parser("match", help="build match.json from an existing phase0 frames.json")
    mt.add_argument("frames", type=Path, help="frames.json from phase0 (run with --court)")
    mt.add_argument("--out", type=Path, help="output path (default: match.json next to it)")
    mt.add_argument(
        "--uneven", action="store_true",
        help="the video starts mid-game with one team on an odd score, the other even (as 1-0)",
    )  # fmt: skip
    mt.add_argument(
        "--shot-finder", action="store_true",
        help="find shots the old way (growing flights) instead of the hit detector and naming",
    )  # fmt: skip

    args = parser.parse_args()

    if args.cmd == "env":
        try:
            import torch
        except ImportError:
            print("torch not installed: run `uv sync --extra cuda` (or --extra cpu)")
            return
        print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"device: {torch.cuda.get_device_name(0)}")
    elif args.cmd == "weights":
        from clearshot.weights import fetch

        fetch(args.names or None, force=args.force)
    elif args.cmd == "phase0":
        from clearshot.phase0.run import run
        from clearshot.weights import REPO_ROOT

        run(
            video=args.video,
            out_dir=args.out or REPO_ROOT / "outputs" / args.video.stem,
            court_path=args.court,
            start_s=args.start,
            end_s=args.end,
            pose_fps=args.pose_fps,
            device=args.device,
            batch_size=args.batch_size,
            amp=not args.no_amp,
            render=not args.no_video,
        )
    elif args.cmd == "match":
        from clearshot.court import CourtPlane
        from clearshot.match_build import build_match

        doc = json.loads(args.frames.read_text())
        if not doc.get("court"):
            raise SystemExit(f"{args.frames} has no court points: rerun phase0 with --court")
        court = CourtPlane.from_dict(doc["court"])
        match = build_match(
            doc, court, match_id=args.frames.resolve().parent.name, uneven=args.uneven,
            finder="shot_finder" if args.shot_finder else "hits",
        )  # fmt: skip
        out = args.out or args.frames.with_name("match.json")
        out.write_text(json.dumps(match, separators=(",", ":")))
        shots = sum(len(r["shots"]) for r in match["rallies"])
        print(f"{out}: {len(match['rallies'])} rallies, {shots} shots")
    elif args.cmd == "clean-shuttle":
        from clearshot.phase0.shuttle_clean import reclean_frames_json

        for path in args.frames:
            stats = reclean_frames_json(path)
            print(f"{path}: {stats}")
    elif args.cmd == "simulate":
        from clearshot.physics.synth import synth_match
        from clearshot.schema import Match

        match = synth_match(
            seed=args.seed,
            n_rallies=args.rallies,
            fmt=args.format,
            fps=args.fps,
            pixel_noise=args.pixel_noise,
            created_at=args.created_at,
        )
        Match.model_validate(match)  # fail loudly if the generator drifts from the schema
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(match, separators=(",", ":")) + "\n")
        shots = sum(len(r["shots"]) for r in match["rallies"])
        print(f"wrote {args.out}: {len(match['rallies'])} rallies, {shots} shots")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
