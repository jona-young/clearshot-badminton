"""Benchmark harness: run the pipeline on every labelled clip and print the scorecard.

    # run the pipeline on every labelled clip, then score it
    uv run --project pipeline --extra cuda python bench/bench.py
    # score outputs that already exist, e.g. the pre-label runs
    uv run --project pipeline --extra cuda python bench/bench.py --outputs bench/outputs/prelabel

A clip is benchmarked when both bench/clips/<name>.mp4 and bench/labels/<name>.json exist.
The pipeline gets the labelled court corners (in the product the user clicks them).
Outputs go to bench/outputs/<commit>/<clip>/ and are reused if present (--rerun to redo).
The scorecard is printed and saved as bench/scores/<commit>.json ("-dirty" when pipeline/,
bench/ or shared/ have uncommitted changes, since then the commit doesn't describe the code
that ran). With --outputs nothing is saved: those outputs came from some other code.

Today the pipeline is phase0 (shuttle track + person tracks) and match.json (shots, rallies,
3D fit). Hits are the shots' hit frames in match.json, landings its rallies' last shots, and
winners its rallies' winner_team.
Outputs without a match.json fall back to the old 2D hit detector, run here on frames.json.
Metrics are defined in score.py.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
from labels import ClipLabels, Part, load  # noqa: E402
from score import Prediction, ratio, score_clip  # noqa: E402

from clearshot.court import CourtPlane  # noqa: E402
from clearshot.hits import detect_hits  # noqa: E402
from clearshot.phase0.shuttle_clean import from_block  # noqa: E402

VIDEO_EXTS = (".mp4", ".mov", ".mkv")


def git(*args: str) -> str:
    try:
        out = subprocess.run(
            ["git", *args], cwd=BENCH.parent, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def run_id() -> str:
    commit = git("rev-parse", "--short", "HEAD") or "nogit"
    # only code that can change the scores counts (e.g. not an edit in web/)
    dirty = git(
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        "pipeline",
        "bench",
        "shared",
    )
    return commit + ("-dirty" if dirty else "")


def find_clips(clips_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    out = []
    for label in sorted(labels_dir.glob("*.json")):
        video = next(
            (
                clips_dir / f"{label.stem}{e}"
                for e in VIDEO_EXTS
                if (clips_dir / f"{label.stem}{e}").exists()
            ),
            None,
        )
        if video is None:
            print(f"  {label.stem}: labelled but no clip in {clips_dir}, skipped")
        else:
            out.append((video, label))
    return out


def run_pipeline(video: Path, labels: ClipLabels, out_dir: Path) -> None:
    from clearshot.phase0.run import run

    out_dir.mkdir(parents=True, exist_ok=True)
    court = out_dir / "court.json"
    CourtPlane(labels.court.corners_px).save(court)
    run(video=video, out_dir=out_dir, court_path=court, render=False)


def prediction(frames_json: Path) -> Prediction:
    """Turn phase0's frames.json into what score.py compares against the labels."""
    doc = json.loads(frames_json.read_text())
    sh = doc["shuttle"]
    shuttle = {
        f: (x, y)
        for f, x, y, s in zip(
            sh["frame"], sh["x_px"], sh["y_px"], sh["source"], strict=True
        )
        if s != "none" and x is not None
    }
    boxes = {
        p["frame"]: [
            (q["id"], q["box"]) for q in p["people"] if q.get("id") is not None
        ]
        for p in doc["poses"]
    }
    landings = winners = None
    match_json = frames_json.with_name("match.json")
    if match_json.exists():  # hits and landings (the last shot's 3D fit) of each rally
        match = json.loads(match_json.read_text())
        hits = [s["hit_frame"] for r in match["rallies"] for s in r["shots"]]
        rally_starts = [r["start_frame"] for r in match["rallies"]]
        winners = [
            (r["start_frame"], r["end_frame"], r.get("winner_team"))
            for r in match["rallies"]
        ]
        landings = [
            (s["end_frame"], *s["landing"]["p_m"])
            for r in match["rallies"]
            for s in r["shots"][-1:]
            if s.get("landing")
        ]
    else:
        rally_starts = None
        v = doc["video"]
        track = from_block(sh)
        hits = [
            h.frame
            for h in detect_hits(
                track, doc["poses"], doc["pose_stride"], v["fps"], v["width"]
            )
        ]
    return Prediction(
        shuttle=shuttle,
        hits=hits,
        landings=landings,
        boxes=boxes,
        rally_starts=rally_starts,
        winners=winners,
    )


def totals(clips: dict[str, dict]) -> dict:
    """Pooled over all clips (counts summed, then ratios), so long clips weigh more."""

    def total(section: str, key: str) -> int:
        return sum(c[section].get(key) or 0 for c in clips.values())

    hits_known = all(c["hits"].get("predicted") is not None for c in clips.values())
    return {
        "shuttle": {
            "recall": ratio(total("shuttle", "correct"), total("shuttle", "visible")),
            "precision": ratio(
                total("shuttle", "correct"), total("shuttle", "predicted")
            ),
        },
        "hits": {
            "precision": ratio(total("hits", "matched"), total("hits", "predicted"))
            if hits_known
            else None,
            "recall": ratio(total("hits", "matched"), total("hits", "labelled"))
            if hits_known
            else None,
            "between": total("hits", "between") if hits_known else None,
        },
        "rallies": {
            "matched": total("rallies", "matched") if hits_known else None,
            "labelled": total("rallies", "labelled"),
            "found": total("rallies", "found") if hits_known else None,
        },
        "winners": {
            "right": total("winners", "right") if hits_known else None,
            "wrong": total("winners", "wrong") if hits_known else None,
            "known": total("winners", "known"),
        },
        "landing": {
            "matched": total("landing", "matched") if hits_known else None,
            "labelled": total("landing", "labelled"),
        },
        "players": {
            "id_switches": total("players", "id_switches")
            if total("players", "boxes")
            else None,
            "coverage": ratio(total("players", "matched"), total("players", "boxes")),
        },
    }


def fmt(v, pct: bool = True) -> str:
    if v is None:
        return "–"
    return f"{v:.1%}" if pct else str(v)


# (column title, width, how to read it from a clip's score); totals have no px / cm columns
COLUMNS = [
    ("shuttle R", 10, lambda c: fmt(c["shuttle"]["recall"])),
    ("shuttle P", 10, lambda c: fmt(c["shuttle"]["precision"])),
    ("err px", 8, lambda c: fmt(c["shuttle"].get("median_error_px"), pct=False)),
    ("hits P", 8, lambda c: fmt(c["hits"]["precision"])),
    ("hits R", 8, lambda c: fmt(c["hits"]["recall"])),
    ("between", 9, lambda c: fmt(c["hits"].get("between"), pct=False)),
    ("rallies", 9, lambda c: rally_count(c.get("rallies"))),
    ("winner", 9, lambda c: winner_count(c.get("winners"))),
    ("land cm", 9, lambda c: fmt(c.get("landing", {}).get("mean_error_cm"), pct=False)),
    ("land n", 8, lambda c: landing_count(c.get("landing"))),
    (
        "ID sw",
        7,
        lambda c: (
            "–"
            if c["players"].get("note")
            else fmt(c["players"]["id_switches"], pct=False)
        ),
    ),
    ("boxes", 8, lambda c: fmt(c["players"]["coverage"])),
]


def rally_count(rallies: dict | None) -> str:
    """Rally starts matched / labelled, plus extra rallies found: e.g. 3/4 +1."""
    if not rallies or rallies.get("matched") is None:
        return "–"
    extra = rallies["found"] - rallies["matched"]
    return f"{rallies['matched']}/{rallies['labelled']}" + (
        f" +{extra}" if extra else ""
    )


def winner_count(winners: dict | None) -> str:
    """Right / known, plus wrong ones: e.g. 3/5 -1 (the other one: no rally or no winner)."""
    if not winners or winners.get("right") is None:
        return "–"
    wrong = f" -{winners['wrong']}" if winners["wrong"] else ""
    return f"{winners['right']}/{winners['known']}{wrong}"


def landing_count(landing: dict | None) -> str:
    """matched / labelled, e.g. 0/3: a landing was predicted but not within 0.5 s of a label."""
    if not landing or landing.get("matched") is None:
        return "–"
    return f"{landing['matched']}/{landing['labelled']}"


def print_card(rid: str, clips: dict[str, dict], tot: dict) -> None:
    print(f"\nscorecard {rid}")
    head = f"{'clip':<8}" + "".join(f"{t:>{w}}" for t, w, _ in COLUMNS)
    print(head)
    print("-" * len(head))
    for name, c in [*clips.items(), ("all", tot)]:
        print(f"{name:<8}" + "".join(f"{get(c):>{w}}" for _, w, get in COLUMNS))
    print(
        "\nshuttle R/P: recall (detection rate) / precision inside rallies, within 1% of width; "
        "err: median px of correct ones.\nhits: within 0.1 s. between: shots reported between "
        "rallies (should be 0). rallies: starts within 0.5 s of a serve / labelled, +extra.\n"
        "winner: rally winners right / known (the next server's team), -wrong. "
        "land: mean landing error. "
        "ID sw: predicted id changes along each labelled player; boxes: labelled boxes matched."
    )
    notes = {
        n
        for c in clips.values()
        for sec in c.values()
        if isinstance(sec, dict) and (n := sec.get("note"))
    }
    if notes:
        print("– = " + ", ".join(sorted(notes)))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--clips", type=Path, default=BENCH / "clips")
    parser.add_argument("--labels", type=Path, default=BENCH / "labels")
    parser.add_argument(
        "--outputs",
        type=Path,
        help="score existing outputs in DIR/<clip>/ instead of running",
    )
    parser.add_argument(
        "--rerun", action="store_true", help="run the pipeline even if outputs exist"
    )
    parser.add_argument(
        "--no-save", action="store_true", help="print only, don't write bench/scores/"
    )
    args = parser.parse_args()

    rid = run_id()
    out_root = args.outputs or BENCH / "outputs" / rid
    clips = find_clips(args.clips, args.labels)
    if not clips:
        raise SystemExit("no labelled clips found")

    results = {}
    for video, label_path in clips:
        labels = load(label_path)
        if Part.serves in labels.parts or Part.hits in labels.parts:
            raise SystemExit(f"{label_path}: training labels (serves or hits only), not for bench")
        out_dir = out_root / labels.clip.name
        frames = out_dir / "frames.json"
        if args.outputs is None and (args.rerun or not frames.exists()):
            print(f"{labels.clip.name}: running the pipeline -> {out_dir}")
            run_pipeline(video, labels, out_dir)
        if not frames.exists():
            raise SystemExit(f"{labels.clip.name}: no {frames}")
        court = CourtPlane(labels.court.corners_px)
        results[labels.clip.name] = score_clip(
            labels, prediction(frames), court.to_court
        )

    tot = totals(results)
    print_card(rid, results, tot)
    # A scorecard is saved under the commit only when this commit's pipeline made the outputs.
    if args.outputs is None and not args.no_save:
        card = {
            "run": rid,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "outputs": str(out_root.relative_to(BENCH.parent)),
            "totals": tot,
            "clips": results,
        }
        path = BENCH / "scores" / f"{rid}.json"
        path.write_text(json.dumps(card, indent=1) + "\n")
        print(f"\nsaved {path.relative_to(BENCH.parent)}")


if __name__ == "__main__":
    main()
