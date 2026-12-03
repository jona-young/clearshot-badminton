"""Shot type labeller: per hit, one key for the kind of shot and one for forehand or backhand.

Works on the training matches and the bench clips. Every hit is already labelled
(train/labels/<match>.json, built by bench/hit_label.py, or bench/labels/<clip>.json). This tool
jumps from hit to hit and loops the moment slowed down: from just before the racket meets the
shuttle until the next hit (at most 2.5 s), so you see where the shuttle goes. Hold a key to see
its name big on the video; let go to save it. A hit moves on once it has a type and a hand. The
serve (first hit of each rally) is filled in as a backhand serve, so it is skipped; press f or
x on it to change the hand.
Progress and result: train/labels/shots/<match>.json, or bench/labels/shots/<clip>.json for a
bench clip (autosave every 30 s, Ctrl+S, and on quit); reopening carries on at the first hit
without a type.

    uv run --project pipeline python bench/shot_label.py BR01
    uv run --project pipeline python bench/shot_label.py 001     # a bench clip
    uv run --project pipeline python bench/shot_label.py BR01 --count   # how many of each type
    uv run --project pipeline python bench/shot_label.py BR01 --recheck 50   # label 50 again
    uv run --project pipeline python bench/shot_label.py BR01 --compare      # old vs new
    uv run --project pipeline python bench/shot_label.py BR01 --relabel drive,push   # all of them
    uv run --project pipeline python bench/shot_label.py BR01 --relabel drive,push --apply
    uv run --project pipeline python bench/shot_label.py BR01 --relabel drive,push --frames F

Recheck: label some already-labelled hits again without seeing the old types, to measure how
often the same person gives the same type twice. 4 in 5 picked hits were labelled block, push,
drive or lift (the types that are hard to tell apart; evenly where there are enough of each),
the rest any other type except serve and unsure. Only the type is asked for. Saved in
train/labels/shots/<match>.recheck.json; --compare prints how often the two passes agree and
which pairs changed.

Relabel: every hit of the given types again, blind (after a rule change). Saved in
train/labels/shots/<match>.relabel-<types>.json; --compare shows what changed, --apply writes
the new types into <match>.json (any type may come out, e.g. a push that is now a block).
With --frames F (a JSON file {"BR01": [frame, ...], ...}) only those hits of the given types
come up; saved as <match>.relabel-<types>-picked.json (--compare and --apply take --frames too).

Shot types (the shot the player is trying to hit, not what came before it)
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

Forehand or backhand (the side of the body the racket meets the shuttle on)
  f  forehand
  h  backhand
  x  can't tell

Other keys
  space               pause / play the loop again from its start
  left / right        previous / next frame (pauses; shift: 10 frames)
  [ / ]               play slower / faster
  , / .               previous / next hit
  g                   next hit without a type
  Backspace           clear this hit's type and hand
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
HANDS = {"f": "forehand", "h": "backhand", "x": "unsure"}
SERVE = "serve"
HARD = {"block", "push", "drive", "lift"}  # the types a recheck mostly picks
RELEASE_MS = 80  # a key-up followed by a key-down within this time is the key repeating, not let go
BEFORE_S = 0.3  # the loop starts this long before the hit
AFTER_NEXT_S = 0.15  # and ends this long after the next hit (or the rally end)
MAX_S = 2.5  # but at most this long after the hit


FONT_BIG = ("Helvetica", 72, "bold")
FONT_MID = ("Helvetica", 28, "bold")
FONT_SMALL = ("Helvetica", 15)


class ShotWork:
    """Every labelled hit of a match, with the shot types given so far."""

    def __init__(
        self,
        match: str,
        recheck: int | None = None,
        relabel: list[str] | None = None,
        only: set[int] | None = None,
    ) -> None:
        self.match = match
        self.only = only
        hits_path, _, self.path = where(match)
        self.recheck = recheck is not None or relabel is not None
        self.relabel = relabel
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
        self.hands: dict[int, str] = {}
        if self.recheck:
            self.start_recheck(recheck)
            return
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            self.types = {int(f): t for f, t in saved["types"]}
            self.hands = {int(f): h for f, h in saved.get("hands", [])}
        for f, _, _, j, _ in self.hits:
            if j == 0:
                self.types[f] = SERVE
                self.hands.setdefault(f, "backhand")  # 277 of 279 labelled serves were backhand
        self.dirty = False

    def start_recheck(self, n: int | None) -> None:
        """Keep only the hits picked for a recheck (picked once, then read back), types empty."""
        first = self.path
        self.path = recheck_path(first, self.match, self.relabel, self.only is not None)
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            picked = set(saved["frames"])
            self.types = {int(f): t for f, t in saved["types"]}
        else:
            if not first.exists():
                raise SystemExit(f"{self.match}: no shot types to recheck yet ({first})")
            old = {int(f): t for f, t in json.loads(first.read_text())["types"]}
            if self.relabel is not None:
                picked = {
                    f
                    for f, t in old.items()
                    if t in self.relabel and (self.only is None or f in self.only)
                }
                n = None
            rng = np.random.default_rng(0)

            def pick(fs: list[int], k: int) -> set[int]:
                return set(rng.choice(sorted(fs), min(k, len(fs)), replace=False).tolist())

            # The hard types as evenly as there are hits of them, so lifts don't fill the 4 in 5.
            n_hard = 0 if n is None else round(n * 0.8)
            if n is not None:
                picked = set()
            for t in sorted(HARD) if n is not None else []:
                picked |= pick([f for f, x in old.items() if x == t], n_hard // len(HARD))
            if n is not None:
                hard_left = [f for f, x in old.items() if x in HARD and f not in picked]
                picked |= pick(hard_left, n_hard - len(picked))
                other = [f for f, x in old.items() if x not in HARD | {SERVE, "unsure"}]
                picked |= pick(other, n - len(picked))
        self.picked = sorted(int(f) for f in picked)
        self.hits = [h for h in self.hits if h[0] in picked]
        self.save()

    def done(self, f: int) -> bool:
        if self.recheck:
            return f in self.types
        return f in self.types and f in self.hands

    def first_todo(self, after: int = -1) -> int | None:
        todo = [i for i, h in enumerate(self.hits) if not self.done(h[0]) and i > after]
        todo = todo or [i for i, h in enumerate(self.hits) if not self.done(h[0])]
        return todo[0] if todo else None

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.recheck:
            doc = {
                "kind": "clearshot.train.shot_types_recheck",
                "version": 1,
                "clip": self.match,
                "frames": self.picked,
                "types": sorted([f, t] for f, t in self.types.items()),
            }
        else:
            doc = {
                "kind": "clearshot.train.shot_types",
                "version": 2,
                "clip": self.match,
                "types": sorted([f, t] for f, t in self.types.items()),
                "hands": sorted([f, h] for f, h in self.hands.items()),
            }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
        tmp.replace(self.path)
        self.dirty = False


class App:
    def __init__(
        self,
        match: str,
        recheck: int | None = None,
        relabel: list[str] | None = None,
        only: set[int] | None = None,
    ) -> None:
        self.frames = Frames(where(match)[1])
        self.work = ShotWork(match, recheck, relabel, only)
        fps = self.frames.fps
        self.before, self.after_next, self.max_len = (
            round(BEFORE_S * fps),
            round(AFTER_NEXT_S * fps),
            round(MAX_S * fps),
        )
        first = self.frames.get(0)
        self.h, self.w = first.shape[:2]

        self.root = tk.Tk()
        title = f"Clearshot shot type labeller: {match}"
        blind = recheck is not None or relabel is not None
        self.root.title(title + (" (recheck: type only)" if blind else ""))
        sw, sh = self.root.winfo_screenwidth() - 40, self.root.winfo_screenheight() - 240
        self.s = min(sw / self.w, sh / self.h, 1.0)
        self.dw, self.dh = int(self.w * self.s), int(self.h * self.s)
        self.canvas = tk.Canvas(
            self.root, width=self.dw, height=self.dh + 18, highlightthickness=0, bg="black"
        )
        self.canvas.pack()
        self.status = tk.Label(self.root, font=FONT_SMALL, anchor="w", justify="left")
        self.status.pack(fill="x", padx=8)

        self.k = 0  # which hit
        self.i = 0  # which frame
        self.playing = False
        self.play_fps = 20  # 1/3 speed for 60 fps video
        self.msg = ""
        self.img_main = self.img_tl = None
        self.last_save = time.monotonic()
        self.after_id = None
        self.held: str | None = None  # the type or hand key being held down
        self.release_id = None
        self.last_done = ""  # what the previous hit got, shown on the next one

        r = self.root
        for key in [*TYPES, *HANDS]:
            r.bind(f"<KeyPress-{key}>", lambda e, k=key: self.key_down(k))
            r.bind(f"<KeyRelease-{key}>", lambda e, k=key: self.key_up(k))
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

    def key_down(self, key: str) -> None:
        """Holding a key shows its name big on the video; nothing is saved yet."""
        if self.release_id is not None:  # the key repeating while held
            self.root.after_cancel(self.release_id)
            self.release_id = None
        if self.held != key:
            self.held = key
            self.render()

    def key_up(self, key: str) -> None:
        """Letting go saves it (after a short wait, so a repeating held key isn't let go)."""
        if self.release_id is not None:
            self.root.after_cancel(self.release_id)
        self.release_id = self.root.after(RELEASE_MS, lambda: self.let_go(key))

    def let_go(self, key: str) -> None:
        self.release_id = None
        if self.held != key:
            return
        self.held = None
        if key in TYPES:
            self.set_type(TYPES[key])
        else:
            self.set_hand(HANDS[key])

    def set_type(self, t: str) -> None:
        w = self.work
        f, _, _, j, _ = w.hits[self.k]
        if j == 0:
            self.msg = "the serve is filled in (backhand): press f or x only to change the hand"
            self.render()
            return
        w.types[f] = t
        self.saved_edit()

    def set_hand(self, hand: str) -> None:
        if self.work.recheck:
            self.msg = "recheck: only the type is asked for"
            self.render()
            return
        self.work.hands[self.work.hits[self.k][0]] = hand
        self.saved_edit()

    def saved_edit(self) -> None:
        """After a type or hand: move on once the hit has both, else wait for the other one."""
        w = self.work
        f, _, _, j, _ = w.hits[self.k]
        w.dirty = True
        if time.monotonic() - self.last_save > 30:
            self.save()
        if w.done(f):
            self.last_done = f"hit {j + 1}: {self.label(f)}"
            self.next_todo()
        else:
            self.render()

    def clear_type(self, _e=None) -> None:
        w = self.work
        f, _, _, j, _ = w.hits[self.k]
        gone = w.hands.pop(f, None)
        if j > 0:
            gone = w.types.pop(f, None) or gone
        if gone:
            w.dirty = True
            self.msg = "cleared"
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
        self.draw_overlay()
        self.draw_timeline()
        self.draw_status()

    def label(self, f: int) -> str:
        t = self.work.types.get(f)
        hand = self.work.hands.get(f)
        t = t.replace("_", " ").upper() if t else "TYPE ?"
        if self.work.recheck:
            return t
        hand = {"forehand": "FOREHAND", "backhand": "BACKHAND", "unsure": "HAND UNSURE"}.get(
            hand, "HAND ?"
        )
        return f"{t} · {hand}"

    def text(self, x: int, y: int, s: str, font, fill: str, anchor: str = "nw") -> None:
        """Text on the video, on a dark box so it reads on any background."""
        item = self.canvas.create_text(x, y, text=s, font=font, fill=fill, anchor=anchor)
        x1, y1, x2, y2 = self.canvas.bbox(item)
        box = self.canvas.create_rectangle(x1 - 10, y1 - 4, x2 + 10, y2 + 4, fill="black", width=0)
        self.canvas.tag_lower(box, item)

    def draw_overlay(self) -> None:
        """What this hit is and has so far (top), the held key (middle), HIT on the hit frame."""
        w = self.work
        f, pid, rk, j, _ = w.hits[self.k]
        top = f"rally {rk + 1}/{w.n_rallies} · hit {j + 1} by {pid}"
        self.text(14, 12, top, FONT_MID, "white")
        need = "yellow" if not w.done(f) else "#7CFC00"
        self.text(14, 62, self.label(f), FONT_MID, need)
        if self.last_done:
            self.text(self.dw - 14, 12, f"before: {self.last_done}", FONT_SMALL, "#BBBBBB", "ne")
        if abs(self.i - f) <= 2:
            self.text(self.dw - 14, self.dh - 14, "HIT", FONT_MID, "#FF4040", "se")
        if self.held is not None:
            name = TYPES.get(self.held) or HANDS[self.held]
            name = {"unsure": "UNSURE"}.get(name, name.replace("_", " ").upper())
            if self.held in HANDS and self.held == "x":
                name = "HAND: CAN'T TELL"
            self.text(self.dw // 2, 20, name, FONT_BIG, "yellow", "n")
            self.text(self.dw // 2, 142, "let go to save", FONT_SMALL, "white", "center")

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
        f = w.hits[self.k][0]
        t = f / self.frames.fps
        done = sum(1 for h in w.hits if w.done(h[0]))
        when = "HIT" if abs(self.i - f) <= 2 else f"{self.i - f:+d} frames from the hit"
        play = f"PLAYING {self.play_fps} fps" if self.playing else f"paused ({self.play_fps} fps)"
        keys = "   ".join(f"{k} {t.replace('_', ' ')}" for k, t in TYPES.items())
        self.status.config(
            text=f"type:  {keys}\n"
            "hand:  f forehand   h backhand   x can't tell\n"
            f"hits done {done}/{len(w.hits)}   {play}   [{when}]   at "
            f"{int(t // 60)}:{t % 60:05.2f} (frame {f})   "
            f"{'unsaved' if w.dirty else 'saved'}   {self.msg}\n"
            "space pause/replay | arrows step | [ ] speed | , . prev/next hit | "
            "g next not done | Backspace clear"
        )
        self.msg = ""


def count(match: str) -> None:
    w = ShotWork(match)
    print(f"{match}: {len(w.hits)} hits")
    for what, d in (("type", w.types), ("hand", w.hands)):
        c = Counter(d.get(f, f"no {what} yet") for f, *_ in w.hits)
        for t, n in c.most_common():
            print(f"  {t:12s} {n:4d}  {n / len(w.hits):5.1%}")


def recheck_path(first: Path, match: str, relabel: list[str] | None, picked: bool = False) -> Path:
    if relabel is None:
        return first.with_name(f"{match}.recheck.json")
    tail = "-picked" if picked else ""
    return first.with_name(f"{match}.relabel-{'-'.join(sorted(relabel))}{tail}.json")


def apply(match: str, relabel: list[str], picked: bool = False) -> None:
    """Write a finished relabel's types into the match's shot types file."""
    _, _, path = where(match)
    doc = json.loads(path.read_text())
    new_doc = json.loads(recheck_path(path, match, relabel, picked).read_text())
    new = {int(f): t for f, t in new_doc["types"]}
    missing = set(new_doc["frames"]) - set(new)
    if missing:
        raise SystemExit(f"{match}: {len(missing)} hits still have no new type; finish them first")
    types = {int(f): t for f, t in doc["types"]}
    changed = sum(types[f] != t for f, t in new.items())
    types.update(new)
    doc["types"] = sorted([f, t] for f, t in types.items())
    path.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"{match}: {len(new)} hits written, {changed} changed type")


def compare(match: str, relabel: list[str] | None = None, picked: bool = False) -> None:
    """How often the recheck gives the same type as the first labels, and which pairs changed."""
    _, _, path = where(match)
    old = {int(f): t for f, t in json.loads(path.read_text())["types"]}
    new_path = recheck_path(path, match, relabel, picked)
    if not new_path.exists():
        raise SystemExit(f"{match}: no recheck yet ({new_path.name})")
    new = {int(f): t for f, t in json.loads(new_path.read_text())["types"]}
    both = sorted(f for f in new if f in old)
    if not both:
        raise SystemExit(f"{match}: the recheck has no types yet")
    same = sum(old[f] == new[f] for f in both)
    print(f"{match}: {same}/{len(both)} hits got the same type twice ({same / len(both):.0%})")
    print("\n  per first type     same")
    for t in sorted({old[f] for f in both}):
        fs = [f for f in both if old[f] == t]
        k = sum(new[f] == t for f in fs)
        print(f"  {t:12s} {k:4d}/{len(fs):<4d}")
    changed = Counter((old[f], new[f]) for f in both if old[f] != new[f])
    if changed:
        print("\n  changed (first -> recheck)")
        for (a, b), n in changed.most_common():
            print(f"  {a:>10s} -> {b:10s} {n:3d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("match", help="training match (e.g. BR01) or bench clip (e.g. 001)")
    parser.add_argument("--count", action="store_true", help="how many hits of each type")
    parser.add_argument(
        "--recheck", type=int, metavar="N", help="label N already-labelled hits again, blind"
    )
    parser.add_argument("--compare", action="store_true", help="first labels vs the recheck")
    parser.add_argument(
        "--relabel",
        metavar="TYPES",
        help="label every hit of these types again, blind (drive,push)",
    )
    parser.add_argument("--apply", action="store_true", help="write a finished --relabel back")
    parser.add_argument(
        "--frames",
        type=Path,
        metavar="F",
        help='with --relabel: only these hits, JSON {"BR01": [frame, ...], ...}',
    )
    args = parser.parse_args()
    relabel = args.relabel.split(",") if args.relabel else None
    only = None
    if args.frames is not None:
        if relabel is None:
            raise SystemExit("--frames needs --relabel TYPES")
        only = {int(f) for f in json.loads(args.frames.read_text()).get(args.match, [])}
        if not only:
            raise SystemExit(f"{args.match}: no frames listed in {args.frames}")
    picked = only is not None
    if relabel and set(relabel) - set(TYPES.values()):
        raise SystemExit(f"unknown types: {sorted(set(relabel) - set(TYPES.values()))}")
    if args.count:
        count(args.match)
    elif args.apply:
        if relabel is None:
            raise SystemExit("--apply needs --relabel TYPES")
        apply(args.match, relabel, picked)
    elif args.compare:
        compare(args.match, relabel, picked)
    else:
        App(args.match, args.recheck, relabel, only).root.mainloop()


if __name__ == "__main__":
    main()
