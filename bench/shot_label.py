"""Shot type labeller: one key per hit says what kind of shot it is.

Works on the training matches and the bench clips. Every hit is already labelled
(train/labels/<match>.json, built by bench/hit_label.py, or bench/labels/<clip>.json). This tool
jumps from hit to hit and loops the moment slowed down: from just before the racket meets the
shuttle until the next hit (at most 2.5 s), so you see where the shuttle goes. Press the key for
the shot type and it moves to the next hit. The serve (first hit of each rally) is filled in.
Progress and result: train/labels/shots/<match>.json, or bench/labels/shots/<clip>.json for a
bench clip (autosave every 30 s, Ctrl+S, and on quit); reopening carries on at the first hit
without a type.

    uv run --project pipeline python bench/shot_label.py BR01
    uv run --project pipeline python bench/shot_label.py 001     # a bench clip
    uv run --project pipeline python bench/shot_label.py BR01 --count   # how many of each type

Shot types (what the shuttle does after the hit, not what came before it)
  c  clear      high and deep, to the back of the court
  d  drop       soft, from the back, falls near the net
  s  smash      fast and steep, downwards
  n  net shot   from the net, just over it, to the other side's net area
  r  drive      flat and fast, crosses the net low
  l  lift       from the front, up high to the back
  p  push       from the net, flat and soft, to the other side's mid-court
  b  block      soft, from mid-court, falls near the net
  k  net kill   fast, downwards, at the net
  u  unsure     can't tell (shuttle hidden, mishit, ...)

Other keys
  space               pause / play the loop again from its start
  left / right        previous / next frame (pauses; shift: 10 frames)
  [ / ]               play slower / faster
  , / .               previous / next hit
  g                   next hit without a type
  Backspace           clear this hit's type
  Ctrl+S              save          Esc / close window   save and quit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tkinter as tk
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"


def where(match: str) -> tuple[Path, Path, Path]:
    """(hit labels, video, shot types file) for a bench clip or a training match."""
    if (BENCH / "labels" / f"{match}.json").exists():
        root = BENCH
    else:
        root = TRAIN
    return (
        root / "labels" / f"{match}.json",
        root / "clips" / f"{match}.mp4",
        root / "labels" / "shots" / f"{match}.json",
    )

sys.path.insert(0, str(BENCH))

from shuttle_label import Frames  # noqa: E402

TYPES = {
    "c": "clear",
    "d": "drop",
    "s": "smash",
    "n": "net_shot",
    "r": "drive",
    "l": "lift",
    "p": "push",
    "b": "block",
    "k": "net_kill",
    "u": "unsure",
}
SERVE = "serve"
BEFORE_S = 0.3  # the loop starts this long before the hit
AFTER_NEXT_S = 0.15  # and ends this long after the next hit (or the rally end)
MAX_S = 2.5  # but at most this long after the hit


class ShotWork:
    """Every labelled hit of a match, with the shot types given so far."""

    def __init__(self, match: str) -> None:
        self.match = match
        hits_path, _, self.path = where(match)
        labels = json.loads(hits_path.read_text())
        # Bench clips always have every hit; training matches say so in "parts".
        if hits_path.parent.parent == TRAIN and "hits" not in labels.get("parts", []):
            raise SystemExit(f"{match}: not every hit is labelled yet (bench/hit_label.py)")
        # (frame, player, rally number, hit number in rally, frame where the loop should end)
        self.hits: list[tuple[int, str, int, int, int]] = []
        for k, r in enumerate(labels["rallies"]):
            frames = [h["frame"] for h in r["hits"]] + [r["end_frame"]]
            for j, h in enumerate(r["hits"]):
                self.hits.append((h["frame"], h["player_id"], k, j, frames[j + 1]))
        self.n_rallies = len(labels["rallies"])
        self.types: dict[int, str] = {}
        if self.path.exists():
            self.types = {int(f): t for f, t in json.loads(self.path.read_text())["types"]}
        for f, _, _, j, _ in self.hits:
            if j == 0:
                self.types[f] = SERVE
        self.dirty = False

    def first_todo(self, after: int = -1) -> int | None:
        todo = [i for i, h in enumerate(self.hits) if h[0] not in self.types and i > after]
        todo = todo or [i for i, h in enumerate(self.hits) if h[0] not in self.types]
        return todo[0] if todo else None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "kind": "clearshot.train.shot_types",
            "version": 1,
            "clip": self.match,
            "types": sorted([f, t] for f, t in self.types.items()),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        tmp.replace(self.path)
        self.dirty = False


class App:
    def __init__(self, match: str) -> None:
        self.frames = Frames(where(match)[1])
        self.work = ShotWork(match)
        fps = self.frames.fps
        self.before, self.after_next, self.max_len = (
            round(BEFORE_S * fps),
            round(AFTER_NEXT_S * fps),
            round(MAX_S * fps),
        )
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]

        self.root = tk.Tk()
        self.root.title(f"Clearshot shot type labeller: {match}")
        sw, sh = self.root.winfo_screenwidth() - 40, self.root.winfo_screenheight() - 200
        self.s = min(sw / self.w, sh / self.h, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root, width=self.dw, height=self.dh + 18, highlightthickness=0, bg="black"
        )
        self.canvas.pack()
        self.status = tk.Label(self.root, font=("TkFixedFont", 11), anchor="w", justify="left")
        self.status.pack(fill="x")

        self.k = 0  # which hit
        self.i = 0  # which frame
        self.playing = False
        self.play_fps = 20  # 1/3 speed for 60 fps video
        self.msg = ""
        self.img_main = self.img_tl = None
        self.last_save = time.monotonic()
        self.after_id = None

        r = self.root
        for key, t in TYPES.items():
            r.bind(key, lambda e, t=t: self.set_type(t))
        r.bind("<space>", self.toggle_play)
        r.bind("[", lambda e: self.speed(-1))
        r.bind("]", lambda e: self.speed(+1))
        r.bind("<Right>", lambda e: self.step(1))
        r.bind("<Left>", lambda e: self.step(-1))
        r.bind("<Shift-Right>", lambda e: self.step(10))
        r.bind("<Shift-Left>", lambda e: self.step(-10))
        r.bind(",", lambda e: self.to_hit(self.k - 1))
        r.bind(".", lambda e: self.to_hit(self.k + 1))
        r.bind("g", lambda e: self.next_todo())
        r.bind("<BackSpace>", self.clear_type)
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Escape>", lambda e: self.quit())
        r.protocol("WM_DELETE_WINDOW", self.quit)
        todo = self.work.first_todo()
        self.to_hit(0 if todo is None else todo)

    # ---- the loop around one hit --------------------------------------------------------

    def window(self) -> tuple[int, int]:
        f, _, _, _, nxt = self.work.hits[self.k]
        start = max(0, f - self.before)
        end = min(f + self.max_len, nxt + self.after_next, self.frames.n - 1)
        return start, end

    def to_hit(self, k: int) -> None:
        self.k = int(np.clip(k, 0, len(self.work.hits) - 1))
        self.i = self.window()[0]
        self.play()

    def next_todo(self) -> None:
        k = self.work.first_todo(after=self.k)
        if k is None:
            self.msg = "every hit has a type"
            self.render()
            return
        self.to_hit(k)

    def play(self) -> None:
        self.playing = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self.tick()

    def tick(self) -> None:
        self.after_id = None
        if not self.playing:
            return
        t0 = time.monotonic()
        start, end = self.window()
        self.render()
        self.i = start if self.i >= end else self.i + 1
        delay = max(1, int(1000 / self.play_fps - (time.monotonic() - t0) * 1000))
        self.after_id = self.root.after(delay, self.tick)

    def toggle_play(self, _e=None) -> None:
        if self.playing:
            self.playing = False
            self.render()
        else:
            self.i = self.window()[0]
            self.play()

    def step(self, d: int) -> None:
        self.playing = False
        self.i = int(np.clip(self.i + d, 0, self.frames.n - 1))
        self.render()

    def speed(self, d: int) -> None:
        steps = [5, 10, 15, 20, 30, 60]
        j = min(range(len(steps)), key=lambda j: abs(steps[j] - self.play_fps))
        self.play_fps = steps[int(np.clip(j + d, 0, len(steps) - 1))]
        self.render()

    # ---- edits ------------------------------------------------------------------------------

    def set_type(self, t: str) -> None:
        w = self.work
        f, _, _, j, _ = w.hits[self.k]
        if j == 0:
            self.msg = "the serve is filled in; , / . move between hits"
            self.render()
            return
        w.types[f] = t
        w.dirty = True
        if time.monotonic() - self.last_save > 30:
            self.save()
        self.msg = f"hit at frame {f}: {t}"
        self.next_todo()

    def clear_type(self, _e=None) -> None:
        w = self.work
        f, _, _, j, _ = w.hits[self.k]
        if j > 0 and w.types.pop(f, None):
            w.dirty = True
            self.msg = "type cleared"
        self.render()

    def save(self) -> None:
        self.work.save()
        self.last_save = time.monotonic()
        self.render()

    def quit(self) -> None:
        self.work.save()
        self.root.destroy()

    # ---- drawing ---------------------------------------------------------------------------

    @staticmethod
    def photo(bgr: np.ndarray) -> tk.PhotoImage:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return tk.PhotoImage(data=f"P6 {w} {h} 255 ".encode() + rgb.tobytes(), format="PPM")

    def render(self) -> None:
        img = self.frames.get(self.i)
        if self.s < 1:
            img = cv2.resize(img, (self.dw, self.dh), interpolation=cv2.INTER_AREA)
        f = self.work.hits[self.k][0]
        if abs(self.i - f) <= 2:  # a red frame around the picture marks the hit itself
            img = cv2.rectangle(img.copy(), (0, 0), (self.dw - 1, self.dh - 1), (0, 0, 255), 8)
        self.img_main = self.photo(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.img_main, anchor="nw")
        self.draw_timeline()
        self.draw_status()

    def draw_timeline(self) -> None:
        """The loop as a bar: grey = before the hit, red tick = the hit, yellow = now."""
        start, end = self.window()
        f = self.work.hits[self.k][0]
        col = lambda g: int((g - start) / max(1, end - start) * (self.dw - 1))  # noqa: E731
        bar = np.full((18, self.dw, 3), 50, np.uint8)
        bar[:, : col(f)] = 90
        bar[:, max(0, col(f) - 1) : col(f) + 2] = (0, 0, 255)
        bar[:, col(self.i)] = (0, 220, 255)
        self.img_tl = self.photo(bar)
        self.canvas.create_image(0, self.dh, image=self.img_tl, anchor="nw")

    def draw_status(self) -> None:
        w = self.work
        f, pid, rk, j, _ = w.hits[self.k]
        t = f / self.frames.fps
        done = sum(1 for h in w.hits if h[0] in w.types)
        typed = w.types.get(f, "no type yet")
        when = "HIT" if abs(self.i - f) <= 2 else f"{self.i - f:+d} frames from the hit"
        play = f"PLAYING {self.play_fps} fps" if self.playing else f"paused ({self.play_fps} fps)"
        keys = "  ".join(f"{k} {t.replace('_', ' ')}" for k, t in TYPES.items())
        self.status.config(
            text=f"rally {rk + 1}/{w.n_rallies}  hit {j + 1} by {pid}  at "
            f"{int(t // 60)}:{t % 60:05.2f} (frame {f}):  {typed.upper().replace('_', ' ')}"
            f"   [{when}]\n"
            f"hits with a type {done}/{len(w.hits)}   {play}   "
            f"{'unsaved' if w.dirty else 'saved'}   {self.msg}\n"
            f"{keys}\n"
            "space pause/replay | arrows step | [ ] speed | , . prev/next hit | "
            "g next without type | Backspace clear"
        )
        self.msg = ""


def count(match: str) -> None:
    w = ShotWork(match)
    c = Counter(w.types.get(f, "no type yet") for f, *_ in w.hits)
    print(f"{match}: {len(w.hits)} hits")
    for t, n in c.most_common():
        print(f"  {t:12s} {n:4d}  {n / len(w.hits):5.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("match", help="training match (e.g. BR01) or bench clip (e.g. 001)")
    parser.add_argument("--count", action="store_true", help="how many hits of each type")
    args = parser.parse_args()
    if args.count:
        count(args.match)
    else:
        App(args.match).root.mainloop()


if __name__ == "__main__":
    main()
