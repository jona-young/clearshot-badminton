"""Server labeller: click the person serving, once per rally.

Your serve labels already say who served each rally (e.g. p3) and when. This tool jumps to
each serve and draws a box around everyone the code sees on court; you click the server's
box. That ties a person in the picture to a name, so the code's player names can be checked
(and the look model can learn what each player looks like across a match).

    uv run --project pipeline python bench/server_label.py BR01
    uv run --project pipeline python bench/server_label.py 001       # a bench clip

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
    def __init__(self, clip: str) -> None:
        lab, fj, video = sources(clip)
        labels = json.loads(lab.read_text())
        self.serves = [
            (r["hits"][0]["frame"], r["hits"][0]["player_id"])
            for r in labels["rallies"]
        ]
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
        self.path = OUT / f"{clip}.json"
        self.done: dict[int, dict | None] = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())["servers"]
            self.done = {int(k): v for k, v in saved.items()}
        self.clip = clip

        self.frames = Frames(video)
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]
        self.root = tk.Tk()
        self.root.title(f"Clearshot server labeller: {clip}")
        sw, sh = (
            self.root.winfo_screenwidth() - 40,
            self.root.winfo_screenheight() - 140,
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
        OUT.mkdir(parents=True, exist_ok=True)
        doc = {
            "kind": "clearshot.train.servers",
            "version": 1,
            "clip": self.clip,
            # serve frame -> the server's box on a body-point frame near it, or null (skipped)
            "servers": {str(k): v for k, v in sorted(self.done.items())},
        }
        self.path.write_text(json.dumps(doc, indent=1) + "\n")
        self.msg = (
            f"rally {self.k + 1}: {'skipped' if value is None else who + ' saved'}"
        )
        if len(self.done) == len(self.serves):
            self.msg += "   ALL RALLIES DONE"
        self.open(self.next_open(self.k))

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
            text=f"rally {self.k + 1}/{len(self.serves)}   SERVER: {who}   "
            f"frame {f} ({f - serve:+d} from the serve)   {state}   "
            f"done {len(self.done)}/{len(self.serves)}   {self.msg}\n"
            "click the server's box | left/right other frames | s skip | b back | g next not done"
        )
        self.msg = ""


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("clip", help="training match (BR01) or bench clip (001)")
    App(ap.parse_args().clip).root.mainloop()


if __name__ == "__main__":
    main()
