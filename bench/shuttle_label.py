"""Shuttle + rally-event labeller for benchmark clips (Tk window via WSLg).

Starts from the phase0 draft (bench/outputs/prelabel/<clip>/frames.json): you only act where
the draft is wrong. Draft points outside the court (neighbouring courts) start hidden but are
still shown as a red x, so one click restores them if they were right.

    uv run --project pipeline python bench/shuttle_label.py 001
    uv run --project pipeline python bench/shuttle_label.py m01 --train  # train/clips/m01.mp4
    uv run --project pipeline python bench/shuttle_label.py BR01 --train --stretches

--stretches labels the shuttle only in the stretches listed for that match in
train/labels/shuttle_stretches.json (shown in blue on the timeline; g jumps to the next one).
Its progress goes to labels/wip/shuttle/<clip>.json, apart from the serve labels.

Progress is saved to bench/labels/wip/<clip>.json, or train/labels/wip/ with --train
(autosave every 30 s, Ctrl+S, and on quit), and reopening the clip carries on where you left off.

Mouse
  left click          shuttle is here (then next frame)
  right click         shuttle not visible (then next frame)
  shift + left click  landing point on this frame
  click timeline      jump to that frame

Keys
  space               accept what is shown (then next frame); hold to run through
  p                   play / pause: accepts each frame as it goes; any click pauses
  [ / ]               play slower / faster
  left / right        previous / next frame without changing anything (shift: 10 frames)
  n                   next frame you haven't reviewed (with --stretches: inside a stretch)
  g                   start of the next stretch (with --stretches)
  j                   next suspicious frame (big jump from the previous point, or a red x)
  1 2 3 4             hit by p1..p4 on this frame (press again to remove)
  e                   rally end on this frame (press again to remove)
  shift + right click remove the landing on this frame
  Ctrl+S              save          Esc / close window   save and quit
"""

from __future__ import annotations

import argparse
import json
import time
import tkinter as tk
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

BENCH = Path(__file__).resolve().parent
TRAIN = BENCH.parent / "train"
CACHE_BYTES = 1_500_000_000
TRAIL = 8
MAG_SRC = 64  # full-res pixels shown in the magnifier
MAG_OUT = 256
# Unreviewed dots by where the draft point came from (phase0 frames.json `source`).
DRAFT_COLOURS = {"tracknet": "#ff0", "inpaint": "#fa0", "cleaned": "#0ff", "filled": "#0ff"}


class Frames:
    """Sequential reader with a memory-bounded cache, because seeking costs 0.3-0.7 s."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.next = 0
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.max_items = 32

    def get(self, i: int) -> np.ndarray:
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        if not (self.next <= i < self.next + 30):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.next = i
        while True:
            ok, img = self.cap.read()
            if not ok:
                raise SystemExit(f"could not read frame {self.next}")
            if len(self.cache) == 0:
                self.max_items = max(32, CACHE_BYTES // img.nbytes)
            self.cache[self.next] = img
            while len(self.cache) > self.max_items:
                self.cache.popitem(last=False)
            self.next += 1
            if self.next > i:
                return img


def court_mask_test(corners: np.ndarray | None):
    """True if a pixel could be this court's shuttle: inside the court, or anywhere straight above
    it (the shuttle flies high), widened sideways by 15%. Works for baseline and corner cameras."""
    if corners is None:
        return lambda x, y: True
    up = corners - [0, 10_000]
    hull = cv2.convexHull(np.vstack([corners, up]).astype(np.float32)).reshape(-1, 2)
    cx = corners[:, 0].mean()
    hull[:, 0] = cx + (hull[:, 0] - cx) * 1.15
    poly = hull.astype(np.float32)
    return lambda x, y: cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0


class Work:
    """Per-frame labels plus rally events; the JSON written to bench/labels/wip/<clip>.json."""

    def __init__(self, clip: str, n: int, path: Path, prelabel: Path) -> None:
        self.clip, self.n, self.path = clip, n, path
        doc = json.loads(prelabel.read_text()) if prelabel.exists() else None
        corners = np.array(doc["court"]["corners_px"]) if doc and doc.get("court") else None
        self.corners = corners
        self.draft: list[list[float] | None] = [None] * n
        self.draft_src: list[str] = ["none"] * n
        if doc:
            sh = doc["shuttle"]
            for f, x, y, s in zip(sh["frame"], sh["x_px"], sh["y_px"], sh["source"], strict=True):
                if 0 <= f < n and x is not None and s != "none":
                    self.draft[f] = [x, y]
                    self.draft_src[f] = s
        if path.exists():
            w = json.loads(path.read_text())
            assert w["frame_count"] == n, "wip file is for a different clip length"
            self.pos = w["shuttle"]
            self.reviewed = [bool(r) for r in w["reviewed"]]
            self.hits = {int(f): p for f, p in w["hits"]}
            self.ends = set(w["rally_ends"])
            self.landings = {int(f): [x, y] for f, x, y in w["landings"]}
        else:
            self.pos = [None] * n
            self.reviewed = [False] * n
            self.hits, self.ends, self.landings = {}, set(), {}
        # Frames you haven't reviewed always show the latest draft, so re-cleaning the phase0
        # output (clearshot clean-shuttle) reaches clips you have already started.
        ok = court_mask_test(corners)
        for i, d in enumerate(self.draft):
            if not self.reviewed[i]:
                self.pos[i] = d if d and ok(*d) else None
        self.dirty = False

    def rejected(self, i: int) -> bool:
        return self.draft[i] is not None and self.pos[i] is None and not self.reviewed[i]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        r1 = lambda p: None if p is None else [round(p[0], 1), round(p[1], 1)]  # noqa: E731
        doc = {
            "kind": "clearshot.bench.shuttle_wip",
            "version": 1,
            "clip": self.clip,
            "frame_count": self.n,
            "shuttle": [r1(p) for p in self.pos],
            "reviewed": [int(r) for r in self.reviewed],
            "hits": sorted([f, p] for f, p in self.hits.items()),
            "rally_ends": sorted(self.ends),
            "landings": sorted([f, *r1(p)] for f, p in self.landings.items()),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")))
        tmp.replace(self.path)
        self.dirty = False


def load_stretches(root: Path, clip: str) -> list[tuple[int, int]]:
    """(first, last) frame of each stretch listed for this clip, in frame order."""
    path = root / "labels" / "shuttle_stretches.json"
    rows = json.loads(path.read_text())
    out = sorted((r["start"], r["end"]) for r in rows if r["match"] == clip)
    if not out:
        raise SystemExit(f"no stretches for {clip} in {path}")
    return out


class App:
    def __init__(self, clip: str, root: Path = BENCH, stretches: bool = False) -> None:
        video = root / "clips" / f"{clip}.mp4"
        self.frames = Frames(video)
        self.stretches = load_stretches(root, clip) if stretches else None
        wip = root / "labels" / "wip" / ("shuttle" if stretches else "") / f"{clip}.json"
        self.work = Work(
            clip,
            self.frames.n,
            wip,
            root / "outputs" / "prelabel" / clip / "frames.json",
        )
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]

        self.root = tk.Tk()
        self.root.title(f"Clearshot shuttle labeller: {clip}")
        sw, sh = self.root.winfo_screenwidth() - 40, self.root.winfo_screenheight() - 160
        # Tk is slow with big images, so cap at 1920 wide; the magnifier keeps full resolution.
        self.s = min(sw / self.w, sh / self.h, 1920 / self.w, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root, width=self.dw, height=self.dh + 18, highlightthickness=0, bg="black"
        )
        self.canvas.pack()
        self.status = tk.Label(self.root, font=("TkFixedFont", 11), anchor="w", justify="left")
        self.status.pack(fill="x")

        self.i = next((k for k, r in enumerate(self.work.reviewed) if not r and self.wanted(k)), 0)
        self.playing = False
        self.play_fps = 15
        self.mouse = (self.dw // 2, self.dh // 2)
        self.img_main = self.img_mag = self.img_tl = None
        self.last_save = time.monotonic()

        c, r = self.canvas, self.root
        c.bind("<Button-1>", self.on_left)
        c.bind("<Shift-Button-1>", self.on_landing)
        c.bind("<Button-3>", self.on_right)
        c.bind("<Shift-Button-3>", self.on_landing_remove)
        c.bind("<Motion>", self.on_motion)
        r.bind("<space>", lambda e: self.commit(self.work.pos[self.i]))
        r.bind("<Right>", lambda e: self.go(self.i + 1))
        r.bind("<Left>", lambda e: self.go(self.i - 1))
        r.bind("<Shift-Right>", lambda e: self.go(self.i + 10))
        r.bind("<Shift-Left>", lambda e: self.go(self.i - 10))
        r.bind(
            "n",
            lambda e: self.go(self.find(lambda k: not self.work.reviewed[k] and self.wanted(k))),
        )
        r.bind("g", lambda e: self.next_stretch())
        r.bind("j", lambda e: self.go(self.find(self.suspicious)))
        r.bind("p", self.toggle_play)
        r.bind("[", lambda e: self.speed(-1))
        r.bind("]", lambda e: self.speed(+1))
        r.bind("e", self.toggle_end)
        for k in "1234":
            r.bind(k, lambda e, k=k: self.toggle_hit(f"p{k}"))
        r.bind("<Control-s>", lambda e: self.save())
        r.bind("<Escape>", lambda e: self.quit())
        r.protocol("WM_DELETE_WINDOW", self.quit)
        self.render()

    # ---- navigation and edits ------------------------------------------------------------

    def wanted(self, k: int) -> bool:
        """Inside a stretch (or anywhere, without --stretches)."""
        return self.stretches is None or any(a <= k <= b for a, b in self.stretches)

    def stretch_at(self, k: int) -> int | None:
        if self.stretches is None:
            return None
        return next((j for j, (a, b) in enumerate(self.stretches) if a <= k <= b), None)

    def next_stretch(self) -> None:
        if self.stretches is None:
            return
        starts = [a for a, _ in self.stretches]
        self.go(next((a for a in starts if a > self.i), starts[0]))

    def find(self, pred) -> int:
        for k in range(self.i + 1, self.frames.n):
            if pred(k):
                return k
        return self.i

    def suspicious(self, k: int) -> bool:
        w = self.work
        if w.reviewed[k]:
            return False
        if w.rejected(k):
            return True
        a, b = w.pos[k - 1] if k else None, w.pos[k]
        return (
            a is not None and b is not None and np.hypot(a[0] - b[0], a[1] - b[1]) > 0.05 * self.w
        )

    def go(self, k: int) -> None:
        self.i = int(np.clip(k, 0, self.frames.n - 1))
        self.render()

    def commit(self, p) -> None:
        w = self.work
        w.pos[self.i] = p
        w.reviewed[self.i] = True
        w.dirty = True
        if time.monotonic() - self.last_save > 30:
            self.save()
        self.go(self.i + 1)

    def to_px(self, e) -> list[float]:
        return [round(e.x / self.s, 1), round(e.y / self.s, 1)]

    def on_left(self, e) -> None:
        self.playing = False
        if e.y >= self.dh:  # timeline
            self.go(int(e.x / self.dw * self.frames.n))
        else:
            self.commit(self.to_px(e))

    def on_right(self, e) -> None:
        self.playing = False
        if e.y < self.dh:
            self.commit(None)

    def on_landing(self, e) -> None:
        if e.y < self.dh:
            self.work.landings[self.i] = self.to_px(e)
            self.work.dirty = True
            self.render()

    def on_landing_remove(self, _e) -> None:
        if self.work.landings.pop(self.i, None):
            self.work.dirty = True
            self.render()

    def toggle_hit(self, pid: str) -> None:
        h = self.work.hits
        if h.get(self.i) == pid:
            del h[self.i]
        else:
            h[self.i] = pid
        self.work.dirty = True
        self.render()

    def toggle_end(self, _e=None) -> None:
        self.work.ends ^= {self.i}
        self.work.dirty = True
        self.render()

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
        if self.i >= self.frames.n - 1:
            self.playing = False
            self.render()
            return
        t0 = time.monotonic()
        self.commit(self.work.pos[self.i])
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
    def photo(rgb_or_bgr: np.ndarray) -> tk.PhotoImage:
        rgb = cv2.cvtColor(rgb_or_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return tk.PhotoImage(data=f"P6 {w} {h} 255 ".encode() + rgb.tobytes(), format="PPM")

    def render(self) -> None:
        w, i, s, c = self.work, self.i, self.s, self.canvas
        img = self.frames.get(i)
        shown = (
            cv2.resize(img, (self.dw, self.dh), interpolation=cv2.INTER_LINEAR) if s < 1 else img
        )
        self.img_main = self.photo(shown)
        c.delete("all")
        c.create_image(0, 0, image=self.img_main, anchor="nw")

        if w.corners is not None:
            pts = (w.corners * s).ravel().tolist()
            c.create_polygon(*pts, outline="#3a7", fill="", width=1)

        trail = [(k, w.pos[k]) for k in range(max(0, i - TRAIL), i) if w.pos[k] is not None]
        for k, p in trail:
            r = 2 + 3 * (k - i + TRAIL) / TRAIL
            c.create_oval(
                p[0] * s - r, p[1] * s - r, p[0] * s + r, p[1] * s + r, fill="#4af", width=0
            )

        p = w.pos[i]
        if p is not None:
            colour = "#0f6" if w.reviewed[i] else DRAFT_COLOURS.get(w.draft_src[i], "#ff0")
            x, y = p[0] * s, p[1] * s
            c.create_oval(x - 9, y - 9, x + 9, y + 9, outline=colour, width=2)
        elif w.rejected(i):
            x, y = w.draft[i][0] * s, w.draft[i][1] * s
            c.create_line(x - 7, y - 7, x + 7, y + 7, fill="#f33", width=2)
            c.create_line(x - 7, y + 7, x + 7, y - 7, fill="#f33", width=2)
        if i in w.landings:
            x, y = w.landings[i][0] * s, w.landings[i][1] * s
            c.create_rectangle(x - 6, y - 6, x + 6, y + 6, outline="#f0f", width=2)

        self.draw_timeline()
        self.draw_magnifier()
        self.draw_status()

    def draw_timeline(self) -> None:
        w, n = self.work, self.frames.n
        cols = np.minimum((np.arange(n) * self.dw) // n, self.dw - 1)
        bar = np.zeros((18, self.dw, 3), np.uint8)
        state = np.zeros(self.dw)
        rev = np.array(w.reviewed)
        np.maximum.at(state, cols, np.where(rev, 1, 0))
        bar[:12][:, state > 0] = (60, 160, 60)
        bar[:12][:, state == 0] = (70, 70, 70)
        for a, b in self.stretches or []:
            bar[12:, cols[a] : cols[b] + 1] = (255, 140, 0)
        for f in w.hits:
            bar[:, cols[f]] = (255, 255, 255)
        for f in w.ends:
            bar[:, cols[f]] = (40, 40, 255)
        for f in w.landings:
            bar[:, cols[f]] = (255, 0, 255)
        bar[12:, cols[self.i]] = (0, 220, 255)
        bar[:, cols[self.i]] = (0, 220, 255)
        self.img_tl = self.photo(bar)
        self.canvas.create_image(0, self.dh, image=self.img_tl, anchor="nw")

    def on_motion(self, e) -> None:
        self.mouse = (e.x, min(e.y, self.dh - 1))
        self.draw_magnifier()

    def draw_magnifier(self) -> None:
        img = self.frames.get(self.i)
        mx, my = self.mouse[0] / self.s, self.mouse[1] / self.s
        half = MAG_SRC // 2
        x0 = int(np.clip(mx - half, 0, self.w - MAG_SRC))
        y0 = int(np.clip(my - half, 0, self.h - MAG_SRC))
        crop = cv2.resize(
            img[y0 : y0 + MAG_SRC, x0 : x0 + MAG_SRC],
            (MAG_OUT, MAG_OUT),
            interpolation=cv2.INTER_NEAREST,
        )
        z = MAG_OUT / MAG_SRC
        cx, cy = int((mx - x0) * z), int((my - y0) * z)
        cv2.line(crop, (cx - 12, cy), (cx - 4, cy), (255, 255, 255), 1)
        cv2.line(crop, (cx + 4, cy), (cx + 12, cy), (255, 255, 255), 1)
        cv2.line(crop, (cx, cy - 12), (cx, cy - 4), (255, 255, 255), 1)
        cv2.line(crop, (cx, cy + 4), (cx, cy + 12), (255, 255, 255), 1)
        p = self.work.pos[self.i]
        if p is not None:
            cv2.circle(crop, (int((p[0] - x0) * z), int((p[1] - y0) * z)), 14, (0, 255, 255), 1)
        cv2.rectangle(crop, (0, 0), (MAG_OUT - 1, MAG_OUT - 1), (255, 255, 255), 1)
        self.img_mag = self.photo(crop)
        # keep the magnifier on the side away from the cursor
        x = 8 if self.mouse[0] > self.dw / 2 else self.dw - MAG_OUT - 8
        self.canvas.delete("mag")
        self.canvas.create_image(x, 8, image=self.img_mag, anchor="nw", tags="mag")

    def draw_status(self) -> None:
        w, i = self.work, self.i
        p = w.pos[i]
        if w.reviewed[i]:
            what = "done: " + ("hidden" if p is None else "shuttle")
        elif p is not None:
            what = f"draft ({w.draft_src[i]})"
        else:
            what = "draft: red x outside court" if w.rejected(i) else "draft: none"
        ev = []
        if i in w.hits:
            ev.append(f"HIT {w.hits[i]}")
        if i in w.ends:
            ev.append("RALLY END")
        if i in w.landings:
            ev.append("LANDING")
        done = sum(w.reviewed)
        if self.stretches is not None:
            j = self.stretch_at(i)
            if j is None:
                ev.insert(0, "outside stretches (g = next)")
            else:
                a, b = self.stretches[j]
                ev.insert(
                    0, f"STRETCH {j + 1} of {len(self.stretches)}, frame {i - a + 1} of {b - a + 1}"
                )
        t = i / self.frames.fps
        play = f"PLAYING {self.play_fps} fps" if self.playing else f"paused ({self.play_fps} fps)"
        self.status.config(
            text=f"frame {i}/{self.frames.n - 1}  {int(t // 60)}:{t % 60:05.2f}   {what}"
            f"   {'  '.join(ev)}\nreviewed {done}/{self.frames.n} ({done / self.frames.n:.0%})"
            f"   {play}   {'unsaved' if w.dirty else 'saved'}\n"
            "click = here | right click = hidden | space = accept | p = play | n/j = next "
            "unreviewed/suspicious | 1-4 hit | e end | shift+click landing"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clip", help="clip name, e.g. 001 for bench/clips/001.mp4")
    parser.add_argument(
        "--train", action="store_true", help="a training match in train/clips/, not a bench clip"
    )
    parser.add_argument(
        "--stretches",
        action="store_true",
        help="label the shuttle only in this clip's stretches (labels/shuttle_stretches.json)",
    )
    args = parser.parse_args()
    root = TRAIN if args.train else BENCH
    (root / "labels" / "wip").mkdir(parents=True, exist_ok=True)
    App(args.clip, root, args.stretches).root.mainloop()


if __name__ == "__main__":
    main()
