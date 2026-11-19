"""Find shots with physics: a shot is a stretch of dots that one 3D flight explains.

Between two hits the shuttle flies under gravity and drag only, so its dots fit one flight
(physics/fit.py). A racket changes that flight. So we grow a flight from a starting frame,
adding dots while one flight still fits them, and where it stops fitting there was a hit:
the next flight starts there.

  1. pieces    grow flights over the whole track; each stretch that fits is a "piece"
  2. shots     a piece is a rally shot when its fit is good, it starts on or near the court,
               and its flight crosses the net at least NET_MIN_M high (a real shot clears the
               1.55 m net; the fitted height is rough, so the bar is lower)
  3. rallies   rally shots close in time are one rally; the piece right after a rally's last
               rally shot is its final shot (into the net or onto the floor), if it fits.
               A serve after a pause starts a new rally, and a short rally needs a serve
               (see "Serves" below)

Junk between rallies (the shuttle held, carried, or the track sitting on another object)
rarely fits a flight that crosses the net, so it doesn't start fake rallies.

Serves: a serve is hit below 1.15 m. The fitted contact comes out ~0.2 m high, so a shot
whose fit starts at most SERVE_Z_M high "looks like a serve". On the bench (8 clips), 25 of
28 found serves came after a pause of 1 s+ since the last rally shot; inside rallies the
median pause is 0.15 s. So a serve-like shot after SERVE_PAUSE_S starts a new rally. This
cuts off the shuttle passed back over the net before a serve, which used to join the rally.
A rally that doesn't start with a serve-like shot (its serve was missed, or it is junk)
needs 3+ shots. Requiring more drops real rallies whose serve was missed.

Speed: a full 3D fit takes ~0.1-0.5 s, so refitting at every new dot costs ~12 min per
minute of video. Instead a new dot is first compared with where the current flight says it
should be; if it is close, it is accepted without a refit (~3.6 min per minute). A refit runs
every REFIT_EVERY dots, and whenever a dot is off the predicted flight, and starts from the
current fit instead of from scratch (~3x faster). Each finished piece gets one fresh fit, since
a warm-started one can settle on a worse flight. Result on bench clip 001: ~1.8 min per minute.
Long clean flights cost the most (a 2 s flight is ~120 dots), so a cleaner track is slower.

Settings are rough on purpose: bench clip 001 is the only labelled clip, so it is also the
test set. On 001: all 4 rallies found and no fake ones; half the labelled hits found, 4 in 5
reported hits real. Most missed shots have good dots (11 of 16 have the dot on the shuttle in
94%+ of frames): their pieces are found, but fail the rally-shot check, probably because one
camera's depth is ambiguous and the fitted net height comes out wrong. Only 3 of 16 misses
are mostly dots on something else (a serve, a high shot leaving the frame).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from clearshot.court import COURT_LENGTH_M, COURT_WIDTH_M
from clearshot.physics.camera import Camera
from clearshot.physics.fit import FitResult, fit_shot_robust, fly

MIN_DOTS = 8  # fewer dots than this can't pin down a 3D flight
TAIL = 3  # the newest dots of a growing flight ...
TAIL_PX = 10.0  # ... must all sit this close to it
RMSE_PX = 6.0  # and the kept dots on average this close
MIN_KEEP = 0.8  # at most 1 in 5 dots may be dropped as off the flight (wrong detections)
MAX_FLIGHT_S = 2.5  # longest a shuttle stays in the air between two hits
SKIP_S = 0.05  # where no flight starts, move on this far and try again
REFIT_EVERY = 6  # dots accepted on the prediction alone before a full refit

NET_MIN_M = 1.2  # a rally shot's fitted flight crosses the net at least this high
COURT_MARGIN_M = 1.5  # a shot starts at most this far outside the court lines
MAX_GAP_S = MAX_FLIGHT_S  # rally shots further apart (end to next start) are two rallies:
# a gap is allowed for one missed shot, e.g. a high clear that left the top of the frame
SERVE_Z_M = 1.6  # a shot whose fit starts at most this high looks like a serve
SERVE_PAUSE_S = 1.0  # a serve-like shot this long after the last rally shot starts a rally
MIN_SHOTS_NO_SERVE = 3  # shots a rally needs when its first shot doesn't look like a serve


@dataclass
class Piece:
    """A stretch of dots that one flight explains. start is the first dot: the hit."""

    start: int  # frame
    end: int  # frame of the last dot that fits
    fit: FitResult

    @property
    def on_court(self) -> bool:
        x, y, _ = self.fit.p0
        return (
            abs(x) <= COURT_WIDTH_M / 2 + COURT_MARGIN_M
            and abs(y) <= COURT_LENGTH_M / 2 + COURT_MARGIN_M
        )

    @property
    def serve_like(self) -> bool:
        return self.fit.p0[2] <= SERVE_Z_M

    @cached_property
    def net_height(self) -> float | None:
        """Height where the fitted flight (continued to the floor) crosses the net, if it does."""
        flight = self.fit.flight()
        if flight.t_end < 0.01:
            return None
        crossing = flight.net_crossing()
        return None if crossing is None else crossing[1]

    @property
    def rally_shot(self) -> bool:
        if not self.on_court:
            return False
        z = self.net_height
        return z is not None and z >= NET_MIN_M


# ---- 1. pieces ---------------------------------------------------------------------------


# frame, shuttle pixel at that frame -> where the hitter stands on the court (m), or None
HitterAt = Callable[[int, np.ndarray], "np.ndarray | None"]


def _fit(
    cam: Camera,
    frames: np.ndarray,
    px: np.ndarray,
    fps: float,
    guess: FitResult | None = None,
    start_xy: np.ndarray | None = None,
) -> FitResult | None:
    """One flight through these dots, or None if they don't make one (well enough).
    guess: the fit of the same flight with fewer dots, to start from (faster).
    start_xy: where the hitter stands, to pull the flight's start toward."""
    if len(frames) < MIN_DOTS:
        return None
    t = (frames - frames[0]) / fps
    fit, keep = fit_shot_robust(cam, t, px, guess=guess, start_xy=start_xy)
    if fit is None or keep.mean() < MIN_KEEP:
        return None
    err = np.linalg.norm(cam.project(fly(fit.p0, fit.v0, fit.k, t)) - px, axis=1)
    if (err[-TAIL:] > TAIL_PX).any():
        return None
    if np.sqrt(np.mean(err[keep] ** 2)) > RMSE_PX:
        return None
    return fit


def find_pieces(
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt | None = None,
) -> list[Piece]:
    """Grow flights along the whole track. Each piece starts where the previous one stopped
    fitting (a hit), or, after a stretch that fits nothing, at the first frame that fits."""
    frames = np.flatnonzero(vis)
    px_all = np.c_[x[frames], y[frames]]
    max_len = MAX_FLIGHT_S * fps
    skip = max(1, round(SKIP_S * fps))
    pieces: list[Piece] = []
    i = 0  # index into frames of the current start
    while i + MIN_DOTS <= len(frames):
        s = frames[i]
        j = i + MIN_DOTS  # dots [i, j) are in the flight
        xy = hitter_at(int(s), px_all[i]) if hitter_at else None
        fit = _fit(cam, frames[i:j], px_all[i:j], fps, start_xy=xy)
        if fit is None or frames[j - 1] - s > max_len:
            i = int(np.searchsorted(frames, s + skip))
            continue
        unchecked = 0  # dots accepted on the prediction since the last full fit
        while j < len(frames) and frames[j] - s <= max_len:
            t = np.array([(frames[j] - s) / fps])
            pred = cam.project(fly(fit.p0, fit.v0, fit.k, t))[0]
            if np.hypot(*(pred - px_all[j])) <= TAIL_PX and unchecked < REFIT_EVERY:
                unchecked += 1
                j += 1
                continue
            new = _fit(cam, frames[i : j + 1], px_all[i : j + 1], fps, guess=fit, start_xy=xy)
            if new is None:
                break
            fit, unchecked = new, 0
            j += 1
        # The stored fit covers every dot of the piece and starts fresh: a warm-started fit
        # can settle on a worse flight (e.g. the wrong net height), which matters downstream.
        fit = _fit(cam, frames[i:j], px_all[i:j], fps, start_xy=xy) or fit
        pieces.append(Piece(start=int(s), end=int(frames[j - 1]), fit=fit))
        i = j - 1  # the last dot that fit is where the next flight starts (the hit)
    return pieces


# ---- 2-3. shots and rallies --------------------------------------------------------------


@dataclass
class Rally:
    shots: list[Piece]  # in order; all but possibly the last (the final shot) are rally shots


def group_rallies(pieces: list[Piece], fps: float) -> list[Rally]:
    """Rally shots close in time are one rally, unless a serve-like shot comes after a pause.
    A rally needs 2+ shots, counting its final shot (the piece right after its last rally
    shot, if that piece starts on court), or MIN_SHOTS_NO_SERVE if it doesn't start like a
    serve."""
    is_shot = [p.rally_shot for p in pieces]
    runs: list[list[int]] = []
    for k, p in enumerate(pieces):
        if not is_shot[k]:
            continue
        gap = p.start - pieces[runs[-1][-1]].end if runs else None
        new_serve = gap is not None and p.serve_like and gap >= SERVE_PAUSE_S * fps
        if gap is not None and gap <= MAX_GAP_S * fps and not new_serve:
            runs[-1].append(k)
        else:
            runs.append([k])
    rallies = []
    for run in runs:
        shots = [pieces[k] for k in run]
        nxt = run[-1] + 1
        final = (
            nxt < len(pieces) and pieces[nxt].start == pieces[run[-1]].end and pieces[nxt].on_court
        )
        if final:
            shots.append(pieces[nxt])
        if len(shots) >= (2 if shots[0].serve_like else MIN_SHOTS_NO_SERVE):
            rallies.append(Rally(shots=shots))
    return rallies


def find_rallies(
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt | None = None,
) -> list[Rally]:
    return group_rallies(find_pieces(cam, x, y, vis, fps, hitter_at=hitter_at), fps)
