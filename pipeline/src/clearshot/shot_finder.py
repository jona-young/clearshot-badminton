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

Which side hit: one camera can't see depth, and a few dots after a hit fit flights on
either side of the net almost equally well. So each flight's start is pulled toward the
hitter's feet (match_build.hitter_lookup). Picking the hitter from the picture alone is
unreliable, as far players' boxes overlap near players' boxes. Inside a rally the hitter is
on the opposite side to the previous shot, so when a flight starts within ALTERNATE_GAP_S of
a rally shot's last dot, the closest player on the other side is used. A longer gap may
hide a whole missed shot, after which the side would not flip. On the bench this found 26
more of 370 labelled hits (60.5% -> 67.6%) with fewer false ones.

A shot inside a rally also ends at the next hitter's racket, across the net. So when a
flight's start used the side opposite the previous shot, and the flight stops at a dot it
can't explain (the next hit), its final fit also pulls its end toward the closest player on
the other side. Pinning both ends forces the flight across the net. Doing this for every
flight let junk between rallies (the shuttle tossed back, carried) cross the net too: fake
hits between rallies 34 -> 99. Even inside rallies, one fake shot made this way let the next
junk piece get its end pulled, and so on (a 6-shot fake rally on one clip). So a flight
doesn't get the end pull right after a piece that was a rally shot only because of its own
end pull (checked with one more fit, without the pull, for those pieces). On the bench:
hits found 67.6% -> 70.3%, fake hits between rallies 34 -> 45.

The side rule above only looks back at the previous piece, and only when it is a rally shot.
So after the rallies are found, a second pass (refit_inside_rallies) refits the pieces
between two rally shots of a rally that are not rally shots themselves: the piece right
after a shot from the side opposite that shot, the piece right before a shot from the side
opposite the shot after (a single piece between two shots only if both agree). A refit is
kept only if it makes the piece a rally shot. Pieces between rallies are never refit:
letting them become shots lets junk in. On the bench: hits found 70.3% -> 71.4%, at a cost
of a few seconds per clip.

Shots that start late: the first few dots after a hit often don't make a flight the fit
accepts (blurred near the racket, or still close to the old flight), so growing moves on
SKIP_S at a time and the shot starts 4-13 frames after the real hit (24 missed hits on the
bench, 7 of them serves). So after the second pass, each rally shot's flight is run backward
in time from its start, up to START_BACK_S (move_starts_back). Each earlier dot is compared
with the previous piece's flight and with this backward flight, and the start goes where the
two together are closest to the dots (an off dot counts as OFF_DOT_PX at most). One fit at
the new start; kept if it is still a rally shot. On the bench: hits found 71.4% -> 73.0%,
precision 82.8% -> 84.9%, about 30-50 s more per clip.

Shots cut in two: growing stops at the first dot the flight can't explain, which is usually
the next hit but sometimes isn't. Then one flight becomes two pieces with no hit between
them. If the cut is early (e.g. the first 0.13 s of a 0.68 s shot), the first piece is too
short to cross the net and the hit is lost. If it is later, the second piece is a loose
fragment of a flight. So right after the pieces are grown, each piece followed straight away
by another is fit again together with it as one flight (join_cut_pieces): the start pulled
to the hitter (the side of the first piece when it is a rally shot, else as in growing), the
end to the other side. Kept only if the joined flight is a rally shot; the joined piece may
then be joined with the next one too. Two real shots rarely fit one flight, as the shuttle
changes direction at a hit. On the bench (picker dots): hits found 73.5% -> 78.6%,
precision 84.7% -> 87.4%.

Serves whose flight is misplaced: the piece just before a rally's first shot, ending where
that shot starts, may be the serve. The first shot is then the receiver's return, so the
server is across the net from it. refit_serves fits that piece again with its start pulled
to the server's side and its end to the receiver, and keeps it if it becomes a rally shot.
Only that one piece per rally is refit, never other pieces between rallies. On the bench:
serves missed 15 -> 14 of 46, rally starts found 30 -> 31, fake rallies 31 -> 29.

Junk between rallies (the shuttle held, carried, or the track sitting on another object)
rarely fits a flight that crosses the net, so it doesn't start fake rallies.

Fake rallies in the pause: players knock the shuttle back to the server, and 2-3 of those
hits can look like a short rally. Before a real serve the players stand still; while they
pass the shuttle back they walk. So a rally of SHORT_RALLY_SHOTS shots or fewer is dropped
when the players moved more than STILL_M in the 1 s before its first shot (the middle value
over the players on court of how far each one's feet moved). Longer rallies are kept: when
a serve is missed, a real rally is found starting partway through, when everyone is already
moving. On the bench before a real serve the typical player moved ~0.12 m (42 of 46 serves
under 0.3 m), before the 11 fake rallies ~0.8 m (none under 0.3 m). Result: fake hits
between rallies 44 -> 18, fake rallies 29 -> 18, winners 31/7 -> 35/3 right/wrong, no real
hits lost. The margin is thin (the closest fake rally moved 0.35 m) and both settings were
picked on the same 8 clips.

Hits in dead time: a live/dead detector (clearshot.live_dead), trained on whole matches
labelled only with each rally's serve and end, gives every frame a chance that play is live.
A shot is dropped when that chance stays under LIVE_CUTOFF from LIVE_BEFORE_S before its hit
to LIVE_AFTER_S after it (the detector turns live ~0.5 s after a serve, once the shuttle
flies); a rally left with no shots is dropped. Trained on 8 matches, never on the bench clips.
On the bench: fake hits between rallies 18 -> 8, no real hits lost. The cutoff was picked on
the same 8 clips (at 0.5 one serve is lost and 7 fake hits are left).

Serves: a serve is hit below 1.15 m. The fitted contact comes out ~0.2 m high, so a shot
whose fit starts at most SERVE_Z_M high "looks like a serve". On the bench (8 clips), 25 of
28 found serves came after a pause of 1 s+ since the last rally shot; inside rallies the
median pause is 0.15 s. So a serve-like shot after SERVE_PAUSE_S starts a new rally. This
cuts off the shuttle passed back over the net before a serve, which used to join the rally.
A rally that doesn't start with a serve-like shot (its serve was missed, or it is junk)
needs 3+ shots. Requiring more drops real rallies whose serve was missed.

Winner (rally_winners): the last shot's landing decides: in, across the net -> the hitter's
side wins; out, or on the hitter's own side (into the net) -> the hitter's side loses. The
fitted net height is too rough to call a net fault from. The landing is trusted only when
the dots follow the shuttle to within LANDING_TRACKED_S of the floor: often the rally's real
last shot is missed, and then our "last shot" was returned and its landing means nothing.
Then the next rally's serve gives a hint: the winner serves next. Only a hint, as players
sometimes pass the shuttle to the wrong side and back. On the bench: 29 right, 7 wrong of 36.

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
ALTERNATE_GAP_S = 1.0  # a flight starting this soon after a rally shot is hit from the other side
START_BACK_S = 0.25  # how far before its first dot a shot's real hit may be
OFF_DOT_PX = 15.0  # a dot this far off a flight is off it; further costs no more
STILL_M = 0.3  # players moved at most this far in the 1 s before a real serve
SHORT_RALLY_SHOTS = 3  # rallies this short are dropped if the players were moving before them
LIVE_CUTOFF = 0.3  # a shot is kept if the live/dead detector says at least this ...
LIVE_BEFORE_S = 0.2  # ... somewhere from this long before its hit ...
LIVE_AFTER_S = 0.6  # ... to this long after it
LANDING_TRACKED_S = 0.3  # a landing is trusted when the dots end at most this long before it
HALF_LEN_M = COURT_LENGTH_M / 2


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


Side = str  # "near" (y < 0, the camera's side of the net) or "far"


def side_of(y: float) -> Side:
    return "near" if y < 0 else "far"


def other_side(side: Side) -> Side:
    return "far" if side == "near" else "near"


# frame, shuttle pixel at that frame, side of the net the hitter must be on (or None: any)
# -> where the hitter stands on the court (m), or None if nobody fits
HitterAt = Callable[[int, np.ndarray, "Side | None"], "np.ndarray | None"]
# how far a typical player's feet moved (m) in the 1 s before a frame; None if unknown
PlayersMoved = Callable[[int], "float | None"]


def _fit(
    cam: Camera,
    frames: np.ndarray,
    px: np.ndarray,
    fps: float,
    guess: FitResult | None = None,
    start_xy: np.ndarray | None = None,
    end_xy: np.ndarray | None = None,
) -> FitResult | None:
    """One flight through these dots, or None if they don't make one (well enough).
    guess: the fit of the same flight with fewer dots, to start from (faster).
    start_xy: where the hitter stands, to pull the flight's start toward.
    end_xy: where the next hitter stands, to pull the flight's last dot toward."""
    if len(frames) < MIN_DOTS:
        return None
    t = (frames - frames[0]) / fps
    fit, keep = fit_shot_robust(cam, t, px, guess=guess, start_xy=start_xy, end_xy=end_xy)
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
    made_by_pull = False  # the previous piece is a rally shot only thanks to its end pull
    i = 0  # index into frames of the current start
    while i + MIN_DOTS <= len(frames):
        s = frames[i]
        j = i + MIN_DOTS  # dots [i, j) are in the flight
        xy = None
        alternated = False  # the start was looked up opposite the previous shot
        if hitter_at is not None:
            prev = pieces[-1] if pieces else None
            if prev is not None and prev.rally_shot and s - prev.end <= ALTERNATE_GAP_S * fps:
                xy = hitter_at(int(s), px_all[i], other_side(side_of(prev.fit.p0[1])))
                alternated = xy is not None
            if xy is None:
                xy = hitter_at(int(s), px_all[i], None)
        fit = _fit(cam, frames[i:j], px_all[i:j], fps, start_xy=xy)
        if fit is None or frames[j - 1] - s > max_len:
            i = int(np.searchsorted(frames, s + skip))
            continue
        unchecked = 0  # dots accepted on the prediction since the last full fit
        stopped_at_hit = False  # a dot the flight can't explain: the next piece starts here
        while j < len(frames) and frames[j] - s <= max_len:
            t = np.array([(frames[j] - s) / fps])
            pred = cam.project(fly(fit.p0, fit.v0, fit.k, t))[0]
            if np.hypot(*(pred - px_all[j])) <= TAIL_PX and unchecked < REFIT_EVERY:
                unchecked += 1
                j += 1
                continue
            new = _fit(cam, frames[i : j + 1], px_all[i : j + 1], fps, guess=fit, start_xy=xy)
            if new is None:
                stopped_at_hit = True
                break
            fit, unchecked = new, 0
            j += 1
        end = int(frames[j - 1])
        end_xy = None
        if alternated and stopped_at_hit and not made_by_pull:
            end_xy = hitter_at(end, px_all[j - 1], other_side(side_of(xy[1])))
        # The stored fit covers every dot of the piece and starts fresh: a warm-started fit
        # can settle on a worse flight (e.g. the wrong net height), which matters downstream.
        final = _fit(cam, frames[i:j], px_all[i:j], fps, start_xy=xy, end_xy=end_xy)
        made_by_pull = False
        if end_xy is not None and final is not None and Piece(int(s), end, final).rally_shot:
            plain = _fit(cam, frames[i:j], px_all[i:j], fps, start_xy=xy)
            made_by_pull = plain is None or not Piece(int(s), end, plain).rally_shot
        pieces.append(Piece(start=int(s), end=end, fit=final or fit))
        i = j - 1  # the last dot that fit is where the next flight starts (the hit)
    return pieces


def refit_inside_rallies(
    pieces: list[Piece],
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt,
) -> list[Piece]:
    """Second pass: inside each rally, refit the pieces between two rally shots that are not
    rally shots, with the hitter on the side the shots around them give (see the top). A
    refit replaces a piece only if it makes it a rally shot."""
    frames = np.flatnonzero(vis)
    px_all = np.c_[x[frames], y[frames]]
    index = {id(p): k for k, p in enumerate(pieces)}
    out = list(pieces)
    for rally in group_rallies(pieces, fps):
        shots = [index[id(p)] for p in rally.shots if p.rally_shot]
        for a, b in zip(shots, shots[1:], strict=False):
            between = list(range(a + 1, b))
            if not between:
                continue
            after_a = other_side(side_of(pieces[a].fit.p0[1]))
            before_b = other_side(side_of(pieces[b].fit.p0[1]))
            if len(between) == 1:
                todo = [(between[0], after_a)] if after_a == before_b else []
            else:
                todo = [(between[0], after_a), (between[-1], before_b)]
            for k, side in todo:
                p = pieces[k]
                lo = int(np.searchsorted(frames, p.start))
                hi = int(np.searchsorted(frames, p.end, "right"))
                xy = hitter_at(p.start, px_all[lo], side)
                end_xy = None
                if pieces[k + 1].start == p.end:  # it ends at the next hit
                    end_xy = hitter_at(p.end, px_all[hi - 1], other_side(side))
                fit = _fit(cam, frames[lo:hi], px_all[lo:hi], fps, start_xy=xy, end_xy=end_xy)
                if fit is not None and Piece(p.start, p.end, fit).rally_shot:
                    out[k] = Piece(p.start, p.end, fit)
    return out


def _off_sq(cam: Camera, pos: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Squared pixel distance of each dot from the flight's positions, capped at OFF_DOT_PX.
    A flight run backward can blow up (a fast shuttle gains speed backward): an off dot."""
    with np.errstate(all="ignore"):
        d = np.linalg.norm(cam.project(pos) - px, axis=1)
    return np.minimum(np.nan_to_num(d, nan=OFF_DOT_PX), OFF_DOT_PX) ** 2


def move_starts_back(
    pieces: list[Piece],
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt,
) -> list[Piece]:
    """Move each rally shot's start back to the real hit, if its first dots came late (see
    the top). The previous piece is cut there if it ran past it."""
    frames = np.flatnonzero(vis)
    px_all = np.c_[x[frames], y[frames]]
    back = round(START_BACK_S * fps)
    out = list(pieces)
    for k, b in enumerate(pieces):
        if not b.rally_shot:
            continue
        a = out[k - 1] if k else None
        if a is not None and b.start - a.end > fps:
            a = None  # over a second earlier: it can't explain dots near this hit
        ib = int(np.searchsorted(frames, b.start))
        ie = int(np.searchsorted(frames, b.end, "right"))
        lo = int(np.searchsorted(frames, b.start - back))
        if a is not None:
            ia = int(np.searchsorted(frames, a.start))
            lo = max(lo, ia + MIN_DOTS - 1)  # the previous piece keeps enough dots
        if lo >= ib:
            continue
        fr, px = frames[lo:ib], px_all[lo:ib]
        # each earlier dot: how far from the previous flight, and from this flight run back
        # (running time backward = flying forward with velocity and drag reversed)
        if a is not None:
            off_a = _off_sq(cam, fly(a.fit.p0, a.fit.v0, a.fit.k, (fr - a.start) / fps), px)
        else:
            off_a = np.full(len(fr), OFF_DOT_PX**2)
        t_back = ((b.start - fr) / fps)[::-1]  # ascending
        off_b = _off_sq(cam, fly(b.fit.p0, -b.fit.v0, -b.fit.k, t_back)[::-1], px)
        # start at fr[c]: dots before it belong to the previous flight, from it on to this one
        c = int(np.argmin([off_a[:c].sum() + off_b[c:].sum() for c in range(len(fr) + 1)]))
        if c == len(fr):
            continue  # the current start is best
        cut = lo + c
        start = int(frames[cut])
        side = side_of(b.fit.p0[1])
        end_xy = None
        if k + 1 < len(pieces) and pieces[k + 1].start == b.end:  # it ends at the next hit
            end_xy = hitter_at(b.end, px_all[ie - 1], other_side(side))
        xy = hitter_at(start, px_all[cut], side)
        fit = _fit(cam, frames[cut:ie], px_all[cut:ie], fps, start_xy=xy, end_xy=end_xy)
        if fit is None or not Piece(start, b.end, fit).rally_shot:
            continue
        if a is not None and start < a.end:
            fit_a = _fit(cam, frames[ia : cut + 1], px_all[ia : cut + 1], fps, guess=a.fit)
            if fit_a is None:
                continue
            out[k - 1] = Piece(a.start, start, fit_a)
        out[k] = Piece(start, b.end, fit)
    return out


def join_cut_pieces(
    pieces: list[Piece],
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt,
) -> list[Piece]:
    """A piece followed straight away by another piece: fit both pieces' dots as one flight
    (see the top). Kept only if that flight is a rally shot; the joined piece may then be
    joined with the one after it too."""
    frames = np.flatnonzero(vis)
    px_all = np.c_[x[frames], y[frames]]
    work = list(pieces)
    k = 0
    while k < len(work):
        a = work[k]
        b = work[k + 1] if k + 1 < len(work) else None
        if b is None or b.start != a.end or b.end - a.start > MAX_FLIGHT_S * fps:
            k += 1
            continue
        lo = int(np.searchsorted(frames, a.start))
        hi = int(np.searchsorted(frames, b.end, "right"))
        prev = work[k - 1] if k else None
        if a.rally_shot:  # its hitter's side is already known
            side = side_of(a.fit.p0[1])
        elif prev is not None and prev.rally_shot and a.start - prev.end <= ALTERNATE_GAP_S * fps:
            side = other_side(side_of(prev.fit.p0[1]))
        else:
            side = None
        xy = hitter_at(a.start, px_all[lo], side)
        if xy is None and side is not None:
            xy = hitter_at(a.start, px_all[lo], None)
        end_xy = (
            None if xy is None else hitter_at(b.end, px_all[hi - 1], other_side(side_of(xy[1])))
        )
        fit = _fit(cam, frames[lo:hi], px_all[lo:hi], fps, start_xy=xy, end_xy=end_xy)
        if fit is not None and Piece(a.start, b.end, fit).rally_shot:
            work[k : k + 2] = [Piece(a.start, b.end, fit)]  # try the next piece too
        else:
            k += 1
    return work


def refit_serves(
    pieces: list[Piece],
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt,
) -> list[Piece]:
    """Refit the piece just before each rally's first shot as a serve from across the net
    (see the top). Kept only if it becomes a rally shot."""
    frames = np.flatnonzero(vis)
    px_all = np.c_[x[frames], y[frames]]
    index = {id(p): k for k, p in enumerate(pieces)}
    out = list(pieces)
    for rally in group_rallies(pieces, fps):
        k = index[id(rally.shots[0])]
        if k == 0:
            continue
        p = pieces[k - 1]
        if p.rally_shot or p.end != pieces[k].start:
            continue
        server = other_side(side_of(pieces[k].fit.p0[1]))
        lo = int(np.searchsorted(frames, p.start))
        hi = int(np.searchsorted(frames, p.end, "right"))
        xy = hitter_at(p.start, px_all[lo], server)
        end_xy = hitter_at(p.end, px_all[hi - 1], other_side(server))
        fit = _fit(cam, frames[lo:hi], px_all[lo:hi], fps, start_xy=xy, end_xy=end_xy)
        if fit is not None and Piece(p.start, p.end, fit).rally_shot:
            out[k - 1] = Piece(p.start, p.end, fit)
    return out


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


def drop_moving_starts(rallies: list[Rally], players_moved: PlayersMoved) -> list[Rally]:
    """Drop short rallies that start while the players are walking about: the shuttle
    passed back between rallies, not a serve."""
    out = []
    for rally in rallies:
        moved = players_moved(rally.shots[0].start)
        short = len(rally.shots) <= SHORT_RALLY_SHOTS
        if not (short and moved is not None and moved > STILL_M):
            out.append(rally)
    return out


def drop_dead_hits(rallies: list[Rally], live: np.ndarray, fps: float) -> list[Rally]:
    """Drop shots hit while play is dead, by the live/dead detector's chance of live per
    frame; drop rallies left with no shots."""
    before, after = round(LIVE_BEFORE_S * fps), round(LIVE_AFTER_S * fps)
    out = []
    for rally in rallies:
        kept = [
            p
            for p in rally.shots
            if live[max(0, p.start - before) : p.start + after + 1].max(initial=0.0) >= LIVE_CUTOFF
        ]
        if kept:
            out.append(Rally(shots=kept))
    return out


# ---- 4. winners --------------------------------------------------------------------------


def by_landing(rally: Rally, fps: float, half_w: float) -> tuple[Side, bool] | None:
    """Winning side from where the last shot lands, and whether that landing is trusted.
    None if the fitted flight never reaches the floor. half_w: half the court's width for
    this format (singles is narrower)."""
    last = rally.shots[-1]
    flight = last.fit.flight()
    if not flight.landed:
        return None
    hitter = side_of(last.fit.p0[1])
    other = other_side(hitter)
    x, y = flight.position(flight.t_end)[:2]
    good = side_of(y) != hitter and abs(x) <= half_w and abs(y) <= HALF_LEN_M
    tracked = flight.t_end - (last.end - last.start) / fps <= LANDING_TRACKED_S
    return (hitter if good else other), tracked


def rally_winners(rallies: list[Rally], fps: float, half_w: float) -> list[Side | None]:
    """Winning side of each rally: a trusted landing, else the side the next rally is
    served from (if its first shot looks like a serve), else the untrusted landing."""
    out: list[Side | None] = []
    for i, rally in enumerate(rallies):
        land = by_landing(rally, fps, half_w)
        nxt = rallies[i + 1].shots[0] if i + 1 < len(rallies) else None
        hint = side_of(nxt.fit.p0[1]) if nxt is not None and nxt.serve_like else None
        if land is not None and land[1]:
            out.append(land[0])
        else:
            out.append(hint or (land[0] if land else None))
    return out


def find_rallies(
    cam: Camera,
    x: np.ndarray,
    y: np.ndarray,
    vis: np.ndarray,
    fps: float,
    hitter_at: HitterAt | None = None,
    players_moved: PlayersMoved | None = None,
    live: np.ndarray | None = None,
) -> list[Rally]:
    """live: the live/dead detector's chance of live play per frame, if available."""
    pieces = find_pieces(cam, x, y, vis, fps, hitter_at=hitter_at)
    if hitter_at is not None:
        pieces = join_cut_pieces(pieces, cam, x, y, vis, fps, hitter_at)
        pieces = refit_inside_rallies(pieces, cam, x, y, vis, fps, hitter_at)
        pieces = move_starts_back(pieces, cam, x, y, vis, fps, hitter_at)
        pieces = refit_serves(pieces, cam, x, y, vis, fps, hitter_at)
    rallies = group_rallies(pieces, fps)
    if players_moved is not None:
        rallies = drop_moving_starts(rallies, players_moved)
    if live is not None:
        rallies = drop_dead_hits(rallies, live, fps)
    return rallies
