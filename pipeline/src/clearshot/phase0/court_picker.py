"""Click court points on a frame (dev tool, Tk window via WSLg).

Any 4 or more named court points work (clearshot.court.COURT_POINTS_M), so a video with the
near corners cut off can use the service lines instead. More points and points spread over
the whole court give a better camera.

Window: the frame on the left, a small court map on the right. The highlighted dot on the map
is the point to click next; click another dot to pick a different one. Then:
  left click on the frame   place the highlighted point there (again = move it)
  Tab                       skip the highlighted point (it's cut off or hidden)
  right click               remove the nearest placed point; Backspace removes the last one
  Enter                     accept (needs 4+ points that fit a court); Esc cancels
Once 4 points fit, the whole court is drawn over the frame: its lines should sit on the
painted lines. The status line shows how far the worst click is from the fitted court.
The product does this in the browser; the maths lives in clearshot.court.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from clearshot.court import COURT_LINES_M, COURT_POINTS_M, CourtPlane

# The order the window suggests points in: the corners first, then the near service lines
# (what a camera close behind the baseline still sees), then the rest.
_FIRST = [
    "far-left",
    "far-right",
    "near-left",
    "near-right",
    "near-long-service-left",
    "near-long-service-right",
    "near-short-service-left",
    "near-short-service-right",
]
SUGGESTED = list(dict.fromkeys([*_FIRST, *COURT_POINTS_M]))

GOOD, NEXT, MAP, FIT = "#00ff66", "#ffd400", "#888888", "#33ccff"


def next_point(placed: dict, skipped: set, after: str | None = None) -> str | None:
    """The first suggested point not yet placed or skipped, looking after `after` first."""
    start = SUGGESTED.index(after) + 1 if after in SUGGESTED else 0
    for k in SUGGESTED[start:] + SUGGESTED[:start]:
        if k not in placed and k not in skipped:
            return k
    return None


def try_court(placed: dict) -> CourtPlane | None:
    """The fitted court if the placed points are enough, else None."""
    try:
        return CourtPlane(placed) if len(placed) >= 4 else None
    except ValueError:
        return None


def pick_points(
    frame_bgr: np.ndarray, max_w: int = 1400, max_h: int = 900
) -> dict[str, np.ndarray] | None:
    """{point name: (x, y) in frame pixels}, or None if cancelled."""
    import tkinter as tk

    h, w = frame_bgr.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    shown = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", shown)
    if not ok:
        raise RuntimeError("could not encode frame")

    root = tk.Tk()
    root.title("Clearshot: click court points")
    img = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode())
    photo = tk.Canvas(root, width=img.width(), height=img.height(), highlightthickness=0)
    photo.grid(row=0, column=0)
    photo.create_image(0, 0, image=img, anchor="nw")

    # court map: near side at the bottom, as the camera sees it; 32 px per metre
    ppm, pad = 32, 24
    map_w, map_h = int(6.1 * ppm) + 2 * pad, int(13.4 * ppm) + 2 * pad
    court_map = tk.Canvas(root, width=map_w, height=map_h, bg="#1e1e1e", highlightthickness=0)
    court_map.grid(row=0, column=1, sticky="n", padx=8, pady=8)

    def to_map(x: float, y: float) -> tuple[float, float]:
        return map_w / 2 + x * ppm, map_h / 2 - y * ppm

    for a, b in COURT_LINES_M:
        court_map.create_line(*to_map(*a), *to_map(*b), fill=MAP, width=2)

    status = tk.Label(root, font=("TkDefaultFont", 12), anchor="w", justify="left")
    status.grid(row=1, column=0, columnspan=2, sticky="we", padx=6)

    placed: dict[str, tuple[float, float]] = {}  # in shown-image pixels
    skipped: set[str] = set()
    state: dict = {"sel": next_point(placed, skipped), "result": None}

    def redraw() -> None:
        photo.delete("ov")
        court_map.delete("ov")
        court = try_court({k: np.array(p) / s for k, p in placed.items()})
        if court is not None:
            for a, b in COURT_LINES_M:
                (x0, y0), (x1, y1) = court.to_image(np.array([a, b])) * s
                photo.create_line(x0, y0, x1, y1, fill=FIT, width=1, tags="ov")
        for k, (x, y) in placed.items():
            colour = NEXT if k == state["sel"] else GOOD
            photo.create_oval(x - 5, y - 5, x + 5, y + 5, outline=colour, width=2, tags="ov")
            photo.create_text(x + 8, y - 8, text=k, fill=colour, anchor="sw", tags="ov")
        for k, (x, y) in COURT_POINTS_M.items():
            mx, my = to_map(x, y)
            r = 7 if k == state["sel"] else 4
            fill = NEXT if k == state["sel"] else GOOD if k in placed else ""
            outline = "#555555" if k in skipped else NEXT if k == state["sel"] else "#cccccc"
            court_map.create_oval(
                mx - r, my - r, mx + r, my + r, fill=fill, outline=outline, width=2, tags="ov"
            )

        lines = []
        if state["sel"]:
            lines.append(f"Click {state['sel']}  (Tab = it's not visible, skip it)")
        else:
            lines.append("No more points to suggest: click a dot on the map to pick one")
        if court is not None:
            worst = court.residuals_px().max()
            lines.append(
                f"{len(placed)} points; worst click {worst:.1f} px off the fitted court. "
                "Enter = accept"
            )
        elif len(placed) >= 4:
            lines.append(f"{len(placed)} points, but they don't fit a court: move or add some")
        else:
            lines.append(f"{len(placed)} of at least 4 points")
        status.config(text="\n".join(lines))

    def place(e) -> None:
        if state["sel"] is None:
            return
        k = state["sel"]
        placed[k] = (e.x, e.y)
        skipped.discard(k)
        state["sel"] = next_point(placed, skipped, after=k)
        redraw()

    def pick_on_map(e) -> None:
        best = min(
            COURT_POINTS_M,
            key=lambda k: np.hypot(*np.subtract(to_map(*COURT_POINTS_M[k]), (e.x, e.y))),
        )
        if np.hypot(*np.subtract(to_map(*COURT_POINTS_M[best]), (e.x, e.y))) < 12:
            state["sel"] = best
            redraw()

    def skip(_e=None) -> str:
        if state["sel"]:
            skipped.add(state["sel"])
            state["sel"] = next_point(placed, skipped, after=state["sel"])
            redraw()
        return "break"  # keep Tab from moving the keyboard focus

    def remove_nearest(e) -> None:
        if placed:
            k = min(placed, key=lambda k: np.hypot(placed[k][0] - e.x, placed[k][1] - e.y))
            if np.hypot(placed[k][0] - e.x, placed[k][1] - e.y) < 20:
                del placed[k]
                state["sel"] = k
                redraw()

    def undo(_e=None) -> None:
        if placed:
            k = list(placed)[-1]
            del placed[k]
            state["sel"] = k
            redraw()

    def accept(_e=None) -> None:
        if try_court({k: np.array(p) / s for k, p in placed.items()}) is not None:
            state["result"] = {k: np.array(p, dtype=np.float64) / s for k, p in placed.items()}
            root.destroy()

    photo.bind("<Button-1>", place)
    photo.bind("<Button-3>", remove_nearest)
    court_map.bind("<Button-1>", pick_on_map)
    root.bind("<Tab>", skip)
    root.bind("<BackSpace>", undo)
    root.bind("<Return>", accept)
    root.bind("<Escape>", lambda _e: root.destroy())
    redraw()
    root.mainloop()
    return state["result"]
