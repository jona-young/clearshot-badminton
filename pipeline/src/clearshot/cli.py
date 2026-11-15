"""Command-line entry point. Stages get wired in as they are built."""

import argparse
from pathlib import Path

import clearshot


def main() -> None:
    parser = argparse.ArgumentParser(prog="clearshot")
    parser.add_argument("--version", action="version", version=clearshot.__version__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("env", help="print torch / CUDA availability")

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
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
