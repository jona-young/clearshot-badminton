"""Review hits whose label looks wrong, one after another across all clips.

    uv run --project pipeline python bench/label_review.py           # build the list, review
    uv run --project pipeline python bench/label_review.py --list    # only print the list

Flagged: hits where the box you clicked as the hitter (train/labels/hitters/) stands on the
other side of the net from the labelled player's team that rally (side of each team from
hit_sides.py), and hits whose hitter click was skipped. Each one opens on the frame of your
click, with your click in green and the label in the status line; under it, a few pictures
of p1, p2, p3 and p4 from the same clip (from your other hitter clicks) to compare with.

Keys
  Enter          the label is right; next
  1 2 3 4        the hitter is p1..p4: changes the hit label (train/labels/<clip>.json, its
                 work-in-progress file if there is one, or bench/labels/<clip>.json); next
  click a box    your hitter click was wrong: this box is the hitter; next
  left / right   other body-point frames        b  back        Esc  stop (progress is kept)
The list is saved once (train/outputs/label_checks/flagged.json), so the same hits come up
until you delete that file. Progress: train/outputs/label_checks/review.json; reopening
carries on.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from hit_sides import rally_sides
from labels import load
from look_crops import clip_list
from server_label import App, sources

TEAM = {"p1": "A", "p2": "A", "p3": "B", "p4": "B"}
CHECKS = ROOT / "train" / "outputs" / "label_checks"
REVIEW = CHECKS / "review.json"
FLAGGED = (
    CHECKS / "flagged.json"
)  # the list, fixed once made, so fixing a hit doesn't drop it


def flagged() -> dict[str, list[int]]:
    """{clip: [hit frames]} to review."""
    out: dict[str, list[int]] = {}
    for name, fj, lab in clip_list():
        hp = ROOT / "train" / "labels" / "hitters" / f"{name}.json"
        if not hp.exists():
            continue
        doc = json.loads(fj.read_text())
        labels = load(lab)
        clicks = json.loads(hp.read_text())["hitters"]
        by = {p["frame"]: p for p in doc["poses"]}
        a_near = [s["a_near"] for s in rally_sides(doc, labels)]
        for r_i, r in enumerate(labels.rallies):
            for h in r.hits:
                c = clicks.get(str(h.frame), "missing")
                if c is None:  # skipped
                    out.setdefault(name, []).append(h.frame)
                    continue
                if c == "missing" or c["frame"] not in by:
                    continue
                q = next(
                    (q for q in by[c["frame"]]["people"] if q["box"] == c["box"]), None
                )
                if q is None or q.get("foot_m") is None:
                    continue
                label_near = a_near[r_i] == (TEAM[h.player_id] == "A")
                if (q["foot_m"][1] < 0) != label_near:
                    out.setdefault(name, []).append(h.frame)
    return out


def relabel(clip: str, frame: int, player: str) -> None:
    """Set the hitter of the hit at `frame` in the clip's labels (and work-in-progress file)."""
    lab, _, _ = sources(clip)
    doc = json.loads(lab.read_text())
    for r in doc["rallies"]:
        for h in r["hits"]:
            if h["frame"] == frame:
                h["player_id"] = player
    lab.write_text(json.dumps(doc, indent=1) + "\n")
    wip = ROOT / "train" / "labels" / "wip" / "hits" / f"{clip}.json"
    if wip.exists():
        w = json.loads(wip.read_text())
        for h in w["hits"]:
            if h[0] == frame:
                h[1] = player
        wip.write_text(json.dumps(w, separators=(",", ":")))


REF_PER_PLAYER = 3
REF_H = 140  # height of each reference picture (pixels)


class Review(App):
    def __init__(self, clip: str, frames: list[int], state: dict) -> None:
        super().__init__(clip, hits=True, extra_h=REF_H + 40)
        players = dict(self.serves)
        self.serves = [(f, players[f]) for f in frames]
        self.show_references(players, set(frames))
        self.state = state
        self.state.setdefault(clip, {})
        self.word, self.role = "check", "LABELLED HITTER"
        r = self.root
        r.title(f"Clearshot label review: {clip}")
        r.bind("<Return>", lambda e: self.verdict("ok"))
        for k in "1234":
            r.bind(k, lambda e, k=k: self.verdict(f"p{k}"))
        r.unbind("s")
        r.bind("g", lambda e: None)
        self.open(self.next_open(-1))

    def show_references(self, players: dict[int, str], skip: set[int]) -> None:
        """A strip under the picture: a few pictures of p1..p4 from this clip, from your other
        hitter clicks (box and label agree there), so you needn't remember who is who."""
        import tkinter as tk

        import cv2

        cols = []
        for p in ("p1", "p2", "p3", "p4"):
            hits = [
                f
                for f, q in sorted(players.items())
                if q == p and f not in skip and self.done.get(f)
            ]
            pics = []
            for f in hits[:: max(1, len(hits) // REF_PER_PLAYER)][:REF_PER_PLAYER]:
                c = self.done[f]
                img = self.frames.get(c["frame"])
                x1, y1, x2, y2 = (int(v) for v in c["box"])
                crop = img[max(y1, 0) : max(y2, 1), max(x1, 0) : max(x2, 1)]
                if crop.size:
                    w = max(1, int(crop.shape[1] * REF_H / crop.shape[0]))
                    pics.append(cv2.resize(crop, (w, REF_H)))
            col = np.hstack(pics) if pics else np.zeros((REF_H, 60, 3), np.uint8)
            col = cv2.copyMakeBorder(
                col, 28, 0, 6, 6, cv2.BORDER_CONSTANT, value=(40, 40, 40)
            )
            cv2.putText(
                col, p, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            cols.append(col)
        strip = np.hstack(cols)
        if strip.shape[1] > self.dw:
            strip = cv2.resize(
                strip, (self.dw, int(strip.shape[0] * self.dw / strip.shape[1]))
            )
        rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
        self.ref_img = tk.PhotoImage(
            data=f"P6 {rgb.shape[1]} {rgb.shape[0]} 255 ".encode() + rgb.tobytes(),
            format="PPM",
        )
        tk.Label(self.root, image=self.ref_img, bg="black").pack()

    def next_open(self, k: int) -> int:
        done = getattr(self, "state", {}).get(self.clip, {})
        for j in range(k + 1, len(self.serves)):
            if str(self.serves[j][0]) not in done:
                return j
        return -1

    def open(self, k: int) -> None:
        if k < 0:  # this clip is done
            self.root.after(10, self.root.destroy)
            return
        self.k = k
        f = self.serves[k][0]
        click = self.done.get(f)
        target = click["frame"] if click else f
        self.pi = int(np.argmin(np.abs(self.pose_frames - target)))
        self.render()

    def progress(self) -> int:
        return len(getattr(self, "state", {}).get(self.clip, {}))

    def verdict(self, v: str) -> None:
        f, label = self.serves[self.k]
        if v != "ok" and v != label:
            relabel(self.clip, f, v)
        self.state[self.clip][str(f)] = v
        save_state(self.state)
        self.msg = f"{label} -> {v}" if v != "ok" else "kept"
        self.open(self.next_open(self.k))

    def record(self, value: dict | None) -> None:  # a click: the hitter box was wrong
        f, _ = self.serves[self.k]
        self.done[f] = value
        self.save()
        self.state[self.clip][str(f)] = "clicked again"
        save_state(self.state)
        self.open(self.next_open(self.k))


def save_state(state: dict) -> None:
    CHECKS.mkdir(parents=True, exist_ok=True)
    REVIEW.write_text(json.dumps(state, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", action="store_true", help="only print the hits to review")
    args = ap.parse_args()
    if FLAGGED.exists():
        todo = {c: fs for c, fs in json.loads(FLAGGED.read_text()).items()}
    else:
        todo = flagged()
        CHECKS.mkdir(parents=True, exist_ok=True)
        FLAGGED.write_text(json.dumps(todo, indent=1))
    state = json.loads(REVIEW.read_text()) if REVIEW.exists() else {}
    left = {
        c: [f for f in fs if str(f) not in state.get(c, {})] for c, fs in todo.items()
    }
    print(
        f"{sum(map(len, todo.values()))} hits to review, {sum(map(len, left.values()))} left"
    )
    for c, fs in left.items():
        if fs:
            print(f"  {c}: {fs}")
    if args.list:
        return
    for c, fs in left.items():
        if fs:
            Review(c, fs, state).root.mainloop()
    print("review finished")


if __name__ == "__main__":
    main()
