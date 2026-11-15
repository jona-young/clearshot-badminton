"""Click the 4 outer court corners on a frame (dev tool, Tk window via WSLg).

Order: near-left, near-right, far-right, far-left (as seen from the camera), on the outer
doubles lines. Left click adds, right click / Backspace undoes, Enter accepts, Esc cancels.
The product does this in the browser; the maths lives in clearshot.court.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np

from clearshot.court import CORNER_NAMES


def pick_corners(frame_bgr: np.ndarray, max_w: int = 1600, max_h: int = 900) -> np.ndarray | None:
    import tkinter as tk

    h, w = frame_bgr.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    shown = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", shown)
    if not ok:
        raise RuntimeError("could not encode frame")

    root = tk.Tk()
    root.title("Clearshot: click court corners")
    img = tk.PhotoImage(data=base64.b64encode(png.tobytes()).decode())
    canvas = tk.Canvas(root, width=img.width(), height=img.height(), highlightthickness=0)
    canvas.pack()
    canvas.create_image(0, 0, image=img, anchor="nw")
    status = tk.Label(root, font=("TkDefaultFont", 12), anchor="w")
    status.pack(fill="x")

    pts: list[tuple[float, float]] = []
    result: dict[str, np.ndarray | None] = {"corners": None}

    def redraw() -> None:
        canvas.delete("ov")
        for i, (x, y) in enumerate(pts):
            canvas.create_oval(x - 5, y - 5, x + 5, y + 5, outline="#00ff66", width=2, tags="ov")
            canvas.create_text(
                x + 8, y - 8, text=CORNER_NAMES[i], fill="#00ff66", anchor="sw", tags="ov"
            )
        if len(pts) > 1:
            flat = [c for p in pts + ([pts[0]] if len(pts) == 4 else []) for c in p]
            canvas.create_line(*flat, fill="#00ff66", width=2, tags="ov")
        if len(pts) < 4:
            status.config(text=f"Click {CORNER_NAMES[len(pts)]} corner  (right click = undo)")
        else:
            status.config(text="Enter = accept, right click = undo, Esc = cancel")

    def click(e) -> None:
        if len(pts) < 4:
            pts.append((e.x, e.y))
            redraw()

    def undo(_e=None) -> None:
        if pts:
            pts.pop()
            redraw()

    def accept(_e=None) -> None:
        if len(pts) == 4:
            result["corners"] = np.array(pts, dtype=np.float64) / s
            root.destroy()

    canvas.bind("<Button-1>", click)
    canvas.bind("<Button-3>", undo)
    root.bind("<BackSpace>", undo)
    root.bind("<Return>", accept)
    root.bind("<Escape>", lambda _e: root.destroy())
    redraw()
    root.mainloop()
    return result["corners"]
