"""Hit labeller for hard moments: short windows of a match (bench/hit_moments.py) where you
mark every hit, instead of labelling whole matches.

    uv run --project pipeline python bench/moment_label.py BR10

Each moment is a 2 s window of live play. Mark EVERY hit inside it (or none): the hit
detector learns from the whole window, so a hit left out teaches it "no hit here". The
detector's sure hits are shown as drafts (orange); confirm, move or delete them.

For each moment: it plays the window once and pauses at its end. Step to the frame the
racket meets the shuttle and press n (hitter on the near side of the net, the camera's side)
or f (far side). Enter accepts a draft that is already right. When every hit in the window
is marked, press c. If you can't tell (shuttle and racket both hidden, video too blurry),
press u: the moment is left out of training.

Progress: train/labels/moments/<match>.json (autosave every 30 s, Ctrl+S, and on quit);
reopening carries on at the first moment not done. Commit that file.

Keys
  space / p           play / pause (stops at the window end)    r   replay the window
  [ / ]               play slower / faster
  left / right        previous / next frame (shift: 10 frames)
  n / f               hit from the near / far side on this frame; replaces a draft or hit
                      within 0.25 s (same key again on the same frame removes it)
  Enter               the draft on this frame is right            h   next draft
  x                   remove the draft or hit nearest this frame (within 0.25 s)
  c                   done: every hit in the window is marked (needs no drafts left)
  u                   unclear: leave this moment out              b   previous moment
  Ctrl+S              save          Esc / close window   save and quit
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
sys.path.insert(0, str(BENCH))

from shuttle_label import Frames

CONTEXT_S = 0.5  # you can step this far outside the window, to see what led up to it
DRAFT, HIT, WIN, CUR = (0, 140, 255), (255, 255, 255), (150, 90, 40), (255, 220, 0)


class MomentWork:
    """The moments of a match with their labels; created from the moments list on first use."""

    def __init__(self, match: str, fps: float) -> None:
        self.path = TRAIN / "labels" / "moments" / f"{match}.json"
        if self.path.exists():
            self.doc = json.loads(self.path.read_text())
        else:
            src = TRAIN / "outputs" / "hit_moments" / f"{match}.json"
            if not src.exists():
                raise SystemExit(
                    f"{src} missing: run bench/hit_moments.py {match} first"
                )
            picked = json.loads(src.read_text())
            self.doc = {
                "kind": "clearshot.train.hit_moments",
                "version": 1,
                "clip": match,
                "fps": picked["fps"],
                "moments": [
                    {
                        "kind": m["kind"], "start": m["start"], "end": m["end"],
                        "status": "todo", "hits": [], "drafts": m["drafts"],
                    }
                    for m in picked["moments"]
                ],
            }  # fmt: skip
        self.moments = self.doc["moments"]
        self.near = round(0.25 * fps)  # real hits are never closer than ~0.28 s
        self.dirty = False

    def nearest(self, pool: list, f: int) -> int | None:
        """Index in pool ([frame, side] pairs) of the one nearest f, within 0.25 s."""
        close = [j for j, (g, _) in enumerate(pool) if abs(g - f) <= self.near]
        return min(close, key=lambda j: abs(pool[j][0] - f)) if close else None

    def counts(self) -> dict[str, int]:
        out = {"todo": 0, "done": 0, "unclear": 0}
        for m in self.moments:
            out[m["status"]] += 1
        return out

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for m in self.moments:
            m["hits"].sort()
            m["drafts"].sort()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.doc, indent=1) + "\n")
        tmp.replace(self.path)
        self.dirty = False


class App:
    def __init__(self, match: str) -> None:
        self.frames = Frames(TRAIN / "clips" / f"{match}.mp4")
        self.work = MomentWork(match, self.frames.fps)
        self.ctx = round(CONTEXT_S * self.frames.fps)
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]

        self.root = tk.Tk()
        self.root.title(f"Clearshot moment labeller: {match}")
        sw, sh = (
            self.root.winfo_screenwidth() - 40,
            self.root.winfo_screenheight() - 160,
        )
        self.s = min(sw / self.w, sh / self.h, 1920 / self.w, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root,
            width=self.dw,
            height=self.dh + 18,
            highlightthickness=0,
            bg="black",
        )
        self.canvas.pack()
        self.status = tk.Label(
            self.root, font=("TkFixedFont", 11), anchor="w", justify="left"
        )
        self.status.pack(fill="x")

        self.k = 0  # current moment
        self.i = 0  # current frame
        self.playing = False
        self.play_fps = 15
        self.msg = ""
        self.img_main = self.img_tl = None
        self.last_save = time.monotonic()

        c, r = self.canvas, self.root
        c.bind("<Button-1>", self.on_click)
        r.bind("<space>", self.toggle_play)
        r.bind("p", self.toggle_play)
        r.bind("r", lambda e: self.replay())
        r.bind("[", lambda e: self.speed(-1))
        r.bind("]", lambda e: self.speed(+1))
        r.bind("<Right>", lambda e: self.go(self.i + 1))
        r.bind("<Left>", lambda e: self.go(self.i - 1))
        r.bind("<Shift-Right>", lambda e: self.go(self.i + 10))
        r.bind("<Shift-Left>", lambda e: self.go(self.i - 10))
        r.bind("n", lambda e: self.set_hit("near"))
        r.bind("f", lambda e: self.set_hit("far"))
        r.bind("<Return>", self.accept_draft)
        r.bind("x", self.remove)
        r.bind("h", lambda e: self.next_draft())
        r.bind("c", lambda e: self.finish("done"))
        r.bind("u", lambda e: self.finish("unclear"))
        r.bind("b", lambda e: self.open(self.k - 1))
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Escape>", lambda e: self.quit())
        r.protocol("WM_DELETE_WINDOW", self.quit)

        todo = [j for j, m in enumerate(self.work.moments) if m["status"] == "todo"]
        if todo:
            self.open(todo[0])
        else:
            self.msg = "every moment is labelled"
            self.open(0, play=False)

    @property
    def m(self) -> dict:
        return self.work.moments[self.k]

    # ---- navigation and edits ------------------------------------------------------------

    def open(self, k: int, play: bool = True) -> None:
        self.k = int(np.clip(k, 0, len(self.work.moments) - 1))
        if play:
            self.replay()
        else:
            self.go(self.m["start"])

    def replay(self) -> None:
        self.i = self.m["start"]
        self.playing = True
        self.tick()

    def go(self, f: int) -> None:
        lo, hi = self.m["start"] - self.ctx, self.m["end"] + self.ctx
        self.i = int(np.clip(f, max(0, lo), min(self.frames.n - 1, hi)))
        self.render()

    def next_draft(self) -> None:
        later = [g for g, _ in self.m["drafts"] if g > self.i] or [
            g for g, _ in self.m["drafts"]
        ]
        if later:
            self.go(later[0])

    def edited(self) -> None:
        self.work.dirty = True
        if time.monotonic() - self.last_save > 30:
            self.save()
        self.render()

    def set_hit(self, side: str) -> None:
        m, f, w = self.m, self.i, self.work
        self.playing = False
        if not m["start"] <= f <= m["end"]:
            self.msg = "outside the window (dark part of the timeline): no hit set"
            self.render()
            return
        if [f, side] in m["hits"]:
            m["hits"].remove([f, side])
            self.msg = f"removed hit {side}"
            self.edited()
            return
        for pool in (m["drafts"], m["hits"]):
            j = w.nearest(pool, f)
            if j is not None:
                pool.pop(j)
        m["hits"].append([f, side])
        self.msg = f"hit {side}"
        self.edited()

    def accept_draft(self, _e=None) -> None:
        d = next((x for x in self.m["drafts"] if x[0] == self.i), None)
        if d is None:
            self.msg = "no draft on this frame (h jumps to the next one)"
            self.render()
            return
        self.m["drafts"].remove(d)
        self.m["hits"].append(d)
        self.msg = f"draft accepted: {d[1]}"
        self.edited()

    def remove(self, _e=None) -> None:
        m, w = self.m, self.work
        for pool in (m["hits"], m["drafts"]):
            j = w.nearest(pool, self.i)
            if j is not None:
                g = pool.pop(j)[0]
                self.msg = f"removed the hit at frame {g}"
                self.edited()
                return
        self.msg = "nothing within 0.25 s to remove"
        self.render()

    def finish(self, status: str) -> None:
        m = self.m
        if status == "done" and m["drafts"]:
            self.msg = (
                f"{len(m['drafts'])} drafts left: Enter, move (n/f) or x each (h jumps)"
            )
            self.render()
            return
        m["status"] = status
        self.edited()
        todo = [j for j, x in enumerate(self.work.moments) if x["status"] == "todo"]
        after = [j for j in todo if j > self.k] or todo
        if after:
            self.open(after[0])
        else:
            self.msg = "every moment is labelled: close the window and commit the file"
            self.render()

    def on_click(self, e) -> None:
        self.playing = False
        if e.y >= self.dh:
            lo, hi = self.m["start"] - self.ctx, self.m["end"] + self.ctx
            self.go(lo + round(e.x / self.dw * (hi - lo)))

    def toggle_play(self, _e=None) -> None:
        self.playing = not self.playing
        if self.playing:
            if self.i >= self.m["end"]:
                self.i = self.m["start"]
            self.tick()
        else:
            self.render()

    def speed(self, d: int) -> None:
        steps = [2, 5, 10, 15, 30, 60]
        k = min(range(len(steps)), key=lambda j: abs(steps[j] - self.play_fps))
        self.play_fps = steps[int(np.clip(k + d, 0, len(steps) - 1))]
        self.render()

    def tick(self) -> None:
        if not self.playing:
            return
        t0 = time.monotonic()
        self.go(self.i + 1)
        if self.i >= self.m["end"]:
            self.playing = False
            self.render()
            return
        delay = max(1, int(1000 / self.play_fps - (time.monotonic() - t0) * 1000))
        self.root.after(delay, self.tick)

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
        return tk.PhotoImage(
            data=f"P6 {w} {h} 255 ".encode() + rgb.tobytes(), format="PPM"
        )

    def render(self) -> None:
        img = self.frames.get(self.i)
        if self.s < 1:
            img = cv2.resize(img, (self.dw, self.dh), interpolation=cv2.INTER_AREA)
        self.img_main = self.photo(img)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.img_main, anchor="nw")
        self.draw_timeline()
        self.draw_status()

    def draw_timeline(self) -> None:
        """This moment only: the window (brown) with a little time either side (dark)."""
        m = self.m
        lo, hi = m["start"] - self.ctx, m["end"] + self.ctx
        col = lambda f: int(
            np.clip((f - lo) * self.dw // max(1, hi - lo), 0, self.dw - 1)
        )
        bar = np.full((18, self.dw, 3), 50, np.uint8)
        bar[:, col(m["start"]) : col(m["end"]) + 1] = WIN
        for f, _ in m["drafts"]:
            bar[:12, max(0, col(f) - 1) : col(f) + 2] = DRAFT
        for f, _ in m["hits"]:
            bar[:12, max(0, col(f) - 1) : col(f) + 2] = HIT
        bar[:, col(self.i)] = CUR
        self.img_tl = self.photo(bar)
        self.canvas.create_image(0, self.dh, image=self.img_tl, anchor="nw")

    def draw_status(self) -> None:
        m, i, w = self.m, self.i, self.work
        here = [f"HIT {s}" for g, s in m["hits"] if g == i]
        d = next((s for g, s in m["drafts"] if g == i), None)
        if d:
            here.append(f"DRAFT {d} (Enter if right)")
        elif (j := w.nearest(m["drafts"], i)) is not None:
            here.append(
                f"draft {m['drafts'][j][1]} at {m['drafts'][j][0] - i:+d} frames"
            )
        if not m["start"] <= i <= m["end"]:
            here.append("(outside the window)")
        n = w.counts()
        play = (
            f"PLAYING {self.play_fps} fps"
            if self.playing
            else f"paused ({self.play_fps} fps)"
        )
        t = i / self.frames.fps
        self.status.config(
            text=f"moment {self.k + 1}/{len(w.moments)} ({m['kind']}, {m['status']})   "
            f"frame {i}  {int(t // 60)}:{t % 60:05.2f}   hits {len(m['hits'])}  "
            f"drafts {len(m['drafts'])}   {'  '.join(here)}\n"
            f"done {n['done']}  unclear {n['unclear']}  left {n['todo']}   {play}   "
            f"{'unsaved' if w.dirty else 'saved'}   {self.msg}\n"
            "space play | r replay | arrows step | n/f hit near/far | Enter draft right | "
            "x remove | h next draft | c done | u unclear | b back"
        )
        self.msg = ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "match", help="training match, e.g. BR10 for train/clips/BR10.mp4"
    )
    App(parser.parse_args().match).root.mainloop()


if __name__ == "__main__":
    main()
