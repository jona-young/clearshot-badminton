"""Server labeller: click the person serving, once per rally (or, with --hits, the person
hitting, at every labelled hit).

Your serve labels already say who served each rally (e.g. p3) and when. This tool jumps to
each serve and draws a box around everyone the code sees on court; you click the server's
box. That ties a person in the picture to a name, so the code's player names can be checked
(and the look model can learn what each player looks like across a match).

    uv run --project pipeline python bench/server_label.py BR01
    uv run --project pipeline python bench/server_label.py 001       # a bench clip
    uv run --project pipeline python bench/server_label.py 001 --hits    # every hitter

With --hits it steps through every labelled hit and you click the hitter (the serves are
filled in from your server clicks, so it skips them);
saved to train/labels/hitters/<clip>.json. That checks the hit detector's choice of player
against the person you saw, without going through the code's player names.

Boxes exist only on the frames with body points (every few frames), so the tool shows the one
nearest the serve; left / right step to the ones before and after (e.g. when the server is
hidden). Saved to train/labels/servers/<clip>.json after every click; reopening carries on.

Keys
  click a box        that person is serving; goes to the next rally
  left / right       body-point frame before / after
  s                  no box fits the server (skip this rally); goes to the next rally
  b                  back to the previous rally
  g                  next rally without a click yet
  Esc / close        quit (everything is already saved)
"""

from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))

from clearshot.follow import in_play_area
from shuttle_label import Frames

OUT = ROOT / "train" / "labels" / "servers"
OUT_HITS = ROOT / "train" / "labels" / "hitters"  # --hits
BENCH_OUTPUTS = "f2575d7"


def sources(clip: str) -> tuple[Path, Path, Path]:
    """Labels, phase0 frames.json and video of a training match or bench clip."""
    if clip.startswith("BR"):
        t = ROOT / "train"
        return (
            t / "labels" / f"{clip}.json",
            t / "outputs" / clip / "frames.json",
            t / "clips" / f"{clip}.mp4",
        )
    return (
        BENCH / "labels" / f"{clip}.json",
        BENCH / "outputs" / BENCH_OUTPUTS / clip / "frames.json",
        BENCH / "clips" / f"{clip}.mp4",
    )


class App:
    def __init__(self, clip: str, hits: bool = False, extra_h: int = 0) -> None:
        lab, fj, video = sources(clip)
        labels = json.loads(lab.read_text())
        # what to click: the server of each rally, or (--hits) the hitter of every hit
        self.serves = [
            (h["frame"], h["player_id"])
            for r in labels["rallies"]
            for h in (r["hits"] if hits else r["hits"][:1])
        ]
        self.word, self.role, self.key = (
            ("hit", "HITTER", "hitters") if hits else ("serve", "SERVER", "servers")
        )
        self.out = OUT_HITS if hits else OUT
        poses = json.loads(fj.read_text())["poses"]
        self.pose_frames = np.array([p["frame"] for p in poses])
        self.people = [
            [
                q["box"]
                for q in p["people"]
                if q.get("foot_m") is not None and in_play_area(q["foot_m"])
            ]
            for p in poses
        ]
        self.path = self.out / f"{clip}.json"
        self.done: dict[int, dict | None] = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())[self.key]
            self.done = {int(k): v for k, v in saved.items()}
        self.clip = clip
        if (
            hits
        ):  # the serves are already clicked as servers: copy them, never overwrite
            servers = OUT / f"{clip}.json"
            if servers.exists():
                clicked = json.loads(servers.read_text())["servers"]
                serve_frames = {r["hits"][0]["frame"] for r in labels["rallies"]}
                new = {
                    f: clicked[str(f)]
                    for f in serve_frames
                    if f not in self.done and str(f) in clicked
                }
                if new:
                    self.done.update(new)
                    self.save()

        self.frames = Frames(video)
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]
        self.root = tk.Tk()
        self.root.title(f"Clearshot server labeller: {clip}")
        sw, sh = (
            self.root.winfo_screenwidth() - 40,
            self.root.winfo_screenheight() - 140 - extra_h,
        )
        self.s = min(sw / self.w, sh / self.h, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root, width=self.dw, height=self.dh, highlightthickness=0, bg="black"
        )
        self.canvas.pack()
        self.status = tk.Label(
            self.root, font=("TkFixedFont", 12), anchor="w", justify="left"
        )
        self.status.pack(fill="x")
        self.img = None
        self.msg = ""

        r = self.root
        self.canvas.bind("<Button-1>", self.on_click)
        r.bind("<Right>", lambda e: self.step(+1))
        r.bind("<Left>", lambda e: self.step(-1))
        r.bind("s", lambda e: self.record(None))
        r.bind("b", lambda e: self.open(max(self.k - 1, 0)))
        r.bind("g", lambda e: self.open(self.next_open(self.k)))
        r.bind("<Escape>", lambda e: self.root.destroy())
        r.protocol("WM_DELETE_WINDOW", self.root.destroy)
        self.k = 0
        self.open(self.next_open(-1))

    # ---- moving around -------------------------------------------------------------------

    def next_open(self, k: int) -> int:
        for j in [*range(k + 1, len(self.serves)), *range(k + 1)]:
            if self.serves[j][0] not in self.done:
                return j
        return min(max(k, 0), len(self.serves) - 1)

    def open(self, k: int) -> None:
        self.k = k
        f = self.serves[k][0]
        self.pi = int(np.argmin(np.abs(self.pose_frames - f)))
        self.render()

    def step(self, d: int) -> None:
        self.pi = int(np.clip(self.pi + d, 0, len(self.pose_frames) - 1))
        self.render()

    # ---- labelling -----------------------------------------------------------------------

    def on_click(self, e) -> None:
        x, y = e.x / self.s, e.y / self.s
        inside = [
            b for b in self.people[self.pi] if b[0] <= x <= b[2] and b[1] <= y <= b[3]
        ]
        if not inside:
            self.msg = "no box there: click inside a box, or press s if none fits"
            self.render()
            return
        box = min(inside, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        self.record({"frame": int(self.pose_frames[self.pi]), "box": box})

    def record(self, value: dict | None) -> None:
        serve, who = self.serves[self.k]
        self.done[serve] = value
        self.save()
        self.msg = f"{self.word} {self.k + 1}: {'skipped' if value is None else who + ' saved'}"
        if len(self.done) == len(self.serves):
            self.msg += "   ALL DONE"
        self.open(self.next_open(self.k))

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        doc = {
            "kind": f"clearshot.train.{self.key}",
            "version": 1,
            "clip": self.clip,
            # serve (or hit) frame -> that player's box on a body-point frame near it, or null
            # (skipped)
            self.key: {str(k): v for k, v in sorted(self.done.items())},
        }
        self.path.write_text(json.dumps(doc, indent=1) + "\n")

    def progress(self) -> int:
        return len(self.done)

    # ---- drawing -------------------------------------------------------------------------

    def render(self) -> None:
        f = int(self.pose_frames[self.pi])
        img = self.frames.get(f).copy()
        serve, who = self.serves[self.k]
        saved = self.done.get(serve, "none")
        for b in self.people[self.pi]:
            mine = isinstance(saved, dict) and saved["frame"] == f and saved["box"] == b
            colour = (0, 220, 0) if mine else (0, 200, 255)
            p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
            cv2.rectangle(img, p1, p2, colour, 3 if mine else 2)
        if self.s < 1:
            img = cv2.resize(img, (self.dw, self.dh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.img = tk.PhotoImage(
            data=f"P6 {rgb.shape[1]} {rgb.shape[0]} 255 ".encode() + rgb.tobytes(),
            format="PPM",
        )
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.img, anchor="nw")
        state = (
            "not done"
            if saved == "none"
            else ("skipped" if saved is None else "done (green box)")
        )
        self.status.config(
            text=f"{self.word} {self.k + 1}/{len(self.serves)}   {self.role}: {who}   "
            f"frame {f} ({f - serve:+d} from the {self.word})   {state}   "
            f"done {self.progress()}/{len(self.serves)}   {self.msg}\n"
            f"click the {self.role.lower()}'s box | left/right other frames | s skip | b back | "
            "g next not done"
        )
        self.msg = ""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("clip", help="training match (BR01) or bench clip (001)")
    ap.add_argument(
        "--hits", action="store_true",
        help="click the hitter of every labelled hit instead of the server of each rally",
    )  # fmt: skip
    args = ap.parse_args()
    App(args.clip, args.hits).root.mainloop()


if __name__ == "__main__":
    main()
