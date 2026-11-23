"""Hit labeller for the training matches: every hit after the serve, starting from the code's hits.

The serve and rally end of each rally are already labelled (train/labels/<match>.json). The
code's own hits (bench/hit_prefill.py) are shown as draft hits; you confirm, move or delete them,
and add the ones it missed. Progress: train/labels/wip/hits/<match>.json (autosave every 30 s,
Ctrl+S, and on quit); reopening carries on where you left off.

    uv run --project pipeline python bench/hit_label.py BR01
    uv run --project pipeline python bench/hit_label.py BR01 --build   # write the final labels

Per rally: g goes to the next rally you haven't finished. Play with space; it pauses on each
draft hit and at the rally end. Step to the frame the racket meets the shuttle, press 1-4 for
the hitter (Enter if the draft is already right), x if it is not a hit. Press 1-4 for any hit
the code missed. When the rally is done, c marks it finished and goes to the next one.

Keys
  space / p           play / pause            [ / ]   play slower / faster
  left / right        previous / next frame (shift: 10 frames)
  1 2 3 4             hit by p1..p4 on this frame; it replaces a draft or hit within 0.25 s
                      (press again on the same frame to remove)
  Enter               the draft hit on this frame is right (frame and player)
  x                   remove the draft or hit nearest this frame (within 0.25 s)
  h                   next draft hit
  c                   this rally is finished (needs no drafts left in it), go to the next one
  g                   start of the next unfinished rally
  click timeline      jump there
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

from shuttle_label import Frames  # noqa: E402

LEAD_IN_S = 0.5  # g starts this long before the serve


class HitWork:
    """Rallies from the serves-only labels, plus the hits file the prefill step wrote."""

    def __init__(self, match: str, fps: float) -> None:
        self.path = TRAIN / "labels" / "wip" / "hits" / f"{match}.json"
        if not self.path.exists():
            raise SystemExit(f"{self.path} missing: run bench/hit_prefill.py {match} first")
        labels = json.loads((TRAIN / "labels" / f"{match}.json").read_text())
        self.rallies = [
            (r["hits"][0]["frame"], r["hits"][0]["player_id"], r["end_frame"])
            for r in labels["rallies"]
        ]
        self.serves = {s: p for s, p, _ in self.rallies}
        w = json.loads(self.path.read_text())
        self.draft = {int(f): p for f, p in w["draft"]}
        self.hits = {int(f): p for f, p in w["hits"]}
        self.checked = set(w["checked_rallies"])
        self.near = round(0.25 * fps)  # real hits are never closer than ~0.28 s
        self.dirty = False

    def rally_at(self, f: int) -> int | None:
        """Index of the rally whose serve-to-end span holds frame f."""
        return next((k for k, (s, _, e) in enumerate(self.rallies) if s <= f <= e), None)

    def nearest(self, f: int, pool: dict[int, str]) -> int | None:
        close = [g for g in pool if abs(g - f) <= self.near]
        return min(close, key=lambda g: abs(g - f)) if close else None

    def drafts_in(self, k: int) -> list[int]:
        s, _, e = self.rallies[k]
        return sorted(f for f in self.draft if s < f <= e)

    def hits_in(self, k: int) -> list[int]:
        s, _, e = self.rallies[k]
        return sorted(f for f in self.hits if s < f <= e)

    def save(self) -> None:
        doc = {
            "kind": "clearshot.train.hits_wip",
            "version": 1,
            "clip": self.path.stem,
            "draft": sorted([f, p] for f, p in self.draft.items()),
            "hits": sorted([f, p] for f, p in self.hits.items()),
            "checked_rallies": sorted(self.checked),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")))
        tmp.replace(self.path)
        self.dirty = False


class App:
    def __init__(self, match: str) -> None:
        self.frames = Frames(TRAIN / "clips" / f"{match}.mp4")
        self.work = HitWork(match, self.frames.fps)
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]

        self.root = tk.Tk()
        self.root.title(f"Clearshot hit labeller: {match}")
        sw, sh = self.root.winfo_screenwidth() - 40, self.root.winfo_screenheight() - 160
        self.s = min(sw / self.w, sh / self.h, 1920 / self.w, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root, width=self.dw, height=self.dh + 18, highlightthickness=0, bg="black"
        )
        self.canvas.pack()
        self.status = tk.Label(self.root, font=("TkFixedFont", 11), anchor="w", justify="left")
        self.status.pack(fill="x")

        self.i = 0
        self.playing = False
        self.play_fps = 15
        self.msg = ""
        self.img_main = self.img_tl = None
        self.last_save = time.monotonic()

        c, r = self.canvas, self.root
        c.bind("<Button-1>", self.on_click)
        r.bind("<space>", self.toggle_play)
        r.bind("p", self.toggle_play)
        r.bind("[", lambda e: self.speed(-1))
        r.bind("]", lambda e: self.speed(+1))
        r.bind("<Right>", lambda e: self.go(self.i + 1))
        r.bind("<Left>", lambda e: self.go(self.i - 1))
        r.bind("<Shift-Right>", lambda e: self.go(self.i + 10))
        r.bind("<Shift-Left>", lambda e: self.go(self.i - 10))
        for k in "1234":
            r.bind(k, lambda e, k=k: self.set_hit(f"p{k}"))
        r.bind("<Return>", self.accept_draft)
        r.bind("x", self.remove)
        r.bind("h", lambda e: self.next_draft())
        r.bind("c", self.finish_rally)
        r.bind("g", lambda e: self.next_rally())
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Escape>", lambda e: self.quit())
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.next_rally(from_start=True)

    # ---- navigation and edits ------------------------------------------------------------

    def go(self, k: int) -> None:
        self.i = int(np.clip(k, 0, self.frames.n - 1))
        self.render()

    def next_draft(self) -> None:
        self.go(min((f for f in self.work.draft if f > self.i), default=self.i))

    def next_rally(self, from_start: bool = False) -> None:
        w = self.work
        todo = [s for s, _, _ in w.rallies if s not in w.checked and (from_start or s > self.i)]
        todo = todo or [s for s, _, _ in w.rallies if s not in w.checked]
        if not todo:
            self.msg = "every rally is finished: close and run with --build"
            self.render()
            return
        self.go(todo[0] - round(LEAD_IN_S * self.frames.fps))

    def edited(self) -> None:
        self.work.dirty = True
        if time.monotonic() - self.last_save > 30:
            self.save()
        self.render()

    def set_hit(self, pid: str) -> None:
        w, f = self.work, self.i
        self.playing = False
        k = w.rally_at(f)
        if k is None or f == w.rallies[k][0]:
            self.msg = "not inside a rally (after its serve): no hit set"
            self.render()
            return
        if w.hits.get(f) == pid:
            del w.hits[f]
            self.msg = f"removed hit {pid}"
            self.edited()
            return
        for pool in (w.draft, w.hits):
            g = w.nearest(f, pool)
            if g is not None:
                del pool[g]
        w.hits[f] = pid
        self.msg = f"hit {pid}"
        self.edited()

    def accept_draft(self, _e=None) -> None:
        w = self.work
        if self.i not in w.draft:
            self.msg = "no draft hit on this frame"
            self.render()
            return
        w.hits[self.i] = w.draft.pop(self.i)
        self.msg = f"draft accepted: {w.hits[self.i]}"
        self.edited()

    def remove(self, _e=None) -> None:
        w = self.work
        both = {**w.draft, **w.hits}
        g = w.nearest(self.i, both)
        if g is None:
            self.msg = "nothing within 0.25 s to remove"
            self.render()
            return
        (w.hits if g in w.hits else w.draft).pop(g)
        self.msg = f"removed the hit at frame {g}"
        self.edited()

    def finish_rally(self, _e=None) -> None:
        w = self.work
        k = w.rally_at(self.i)
        if k is None:
            self.msg = "not inside a rally"
            self.render()
            return
        if left := w.drafts_in(k):
            self.msg = f"{len(left)} draft hits left in this rally (h jumps to them)"
            self.render()
            return
        w.checked.add(w.rallies[k][0])
        self.msg = f"rally {k + 1} finished"
        self.edited()
        self.next_rally()

    def on_click(self, e) -> None:
        self.playing = False
        if e.y >= self.dh:
            self.go(int(e.x / self.dw * self.frames.n))

    def toggle_play(self, _e=None) -> None:
        self.playing = not self.playing
        if self.playing:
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
        w = self.work
        ends = {e for _, _, e in w.rallies}
        if self.i >= self.frames.n - 1 or self.i in w.draft or self.i in ends:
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
        return tk.PhotoImage(data=f"P6 {w} {h} 255 ".encode() + rgb.tobytes(), format="PPM")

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
        w, n = self.work, self.frames.n
        col = lambda f: min(f * self.dw // n, self.dw - 1)  # noqa: E731
        bar = np.full((18, self.dw, 3), 50, np.uint8)
        for s, _, e in w.rallies:
            bar[:, col(s) : col(e) + 1] = (60, 160, 60) if s in w.checked else (150, 90, 40)
        for f in w.draft:
            bar[:12, col(f)] = (0, 140, 255)
        for f in [*w.hits, *w.serves]:
            bar[:12, col(f)] = (255, 255, 255)
        bar[:, col(self.i)] = (255, 220, 0)
        self.img_tl = self.photo(bar)
        self.canvas.create_image(0, self.dh, image=self.img_tl, anchor="nw")

    def draw_status(self) -> None:
        w, i = self.work, self.i
        t = i / self.frames.fps
        k = w.rally_at(i)
        if k is None:
            where = "between rallies"
        else:
            s, server, e = w.rallies[k]
            done = "FINISHED" if s in w.checked else f"{len(w.drafts_in(k))} drafts left"
            where = (
                f"rally {k + 1}/{len(w.rallies)} (served by {server}): "
                f"{len(w.hits_in(k))} hits, {done}"
            )
        here = []
        if i in w.serves:
            here.append(f"SERVE {w.serves[i]}")
        if i in w.hits:
            here.append(f"HIT {w.hits[i]}")
        if i in w.draft:
            here.append(f"DRAFT {w.draft[i]} (Enter if right)")
        elif (g := w.nearest(i, w.draft)) is not None:
            here.append(f"draft {w.draft[g]} at {g - i:+d} frames")
        if any(i == e for _, _, e in w.rallies):
            here.append("RALLY END")
        play = f"PLAYING {self.play_fps} fps" if self.playing else f"paused ({self.play_fps} fps)"
        self.status.config(
            text=f"frame {i}/{self.frames.n - 1}  {int(t // 60)}:{t % 60:05.2f}   {where}   "
            f"{'  '.join(here)}\nrallies finished {len(w.checked)}/{len(w.rallies)}   {play}   "
            f"{'unsaved' if w.dirty else 'saved'}   {self.msg}\n"
            "space play | arrows step | 1-4 hit | Enter draft right | x remove | h next draft | "
            "c rally finished | g next rally"
        )
        self.msg = ""


def build(match: str) -> None:
    """Write train/labels/<match>.json with every hit, once every rally is finished."""
    from labels import ClipLabels, Part

    path = TRAIN / "labels" / f"{match}.json"
    doc = json.loads(path.read_text())
    w = json.loads((TRAIN / "labels" / "wip" / "hits" / f"{match}.json").read_text())
    hits = sorted((int(f), p) for f, p in w["hits"])
    checked = set(w["checked_rallies"])
    problems = []
    if w["draft"]:
        problems.append(f"{len(w['draft'])} draft hits left: {[f for f, _ in w['draft']][:20]}")
    used = 0
    for r in doc["rallies"]:
        s, e = r["hits"][0]["frame"], r["end_frame"]
        if s not in checked:
            problems.append(f"rally served at frame {s} not finished")
        rh = [(f, p) for f, p in hits if s < f <= e]
        used += len(rh)
        r["hits"] = r["hits"][:1] + [{"frame": f, "player_id": p} for f, p in rh]
    if used != len(hits):
        problems.append(f"{len(hits) - used} hits outside any rally")
    if problems:
        raise SystemExit("not written:\n  " + "\n  ".join(problems))
    doc["parts"] = [str(Part.hits)]
    ClipLabels.model_validate(doc)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {path}: {len(doc['rallies'])} rallies, {used} hits after the serve")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("match", help="training match, e.g. BR01 for train/clips/BR01.mp4")
    parser.add_argument("--build", action="store_true", help="write the final labels")
    args = parser.parse_args()
    if args.build:
        build(args.match)
    else:
        App(args.match).root.mainloop()


if __name__ == "__main__":
    main()
