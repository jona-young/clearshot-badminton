"""Benchmark harness: run the pipeline on every labelled clip and print the scorecard.

Placeholder until the pipeline runs end to end (PLAN.md, session 5). For now it only
checks the clip / label layout and records the git commit a run would be saved under.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parent
VIDEO_EXTS = {".mp4", ".mov", ".mkv"}


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BENCH,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nogit"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=BENCH / "clips")
    parser.add_argument("--labels", type=Path, default=BENCH / "labels")
    args = parser.parse_args()

    clips = sorted(p for p in args.clips.glob("*") if p.suffix.lower() in VIDEO_EXTS)
    print(f"commit {git_commit()}: {len(clips)} clip(s) in {args.clips}")
    for clip in clips:
        label = args.labels / f"{clip.stem}.json"
        print(f"  {clip.name}: {'labelled' if label.exists() else 'NO LABELS'}")
    print("Scoring not implemented yet.")


if __name__ == "__main__":
    main()
