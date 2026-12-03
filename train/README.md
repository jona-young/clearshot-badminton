# Training matches

Full matches labelled to train a detector that tells live play from dead time between rallies.
They are never benchmarked: the 8 bench clips stay out of training so they can test it.

- `clips/<match>.mp4`: the videos (not in git). Name them `m01`, `m02`, ...
- `labels/wip/<match>.json`: the labeller's progress (committed).
- `labels/<match>.json`: the final labels (committed).

## Labelling one match

Only two marks per rally: the serve and the rally end. Film as in docs/FILMING.md.

1. Label: `uv run --project pipeline python bench/shuttle_label.py m01 --train`.
   Play with **p**, pause near the serve, step with **left / right**, press **1-4** for the
   server on the frame the racket hits the shuttle. Then press **e** on the frame the rally ends
   (the shuttle touches the floor, hits the net, or play stops). No other hits, no landings.

   The end is the first moment the video itself shows the rally can't go on, not the moment
   the rules decide the point: the detector learns from what it sees. Examples:
   - The shuttle hits the net and falls back: the frame it hits the net.
   - A player hits the shuttle twice (a fault), the second hit goes over, and the other team
     catches it on their racket: the frame they catch it. The second hit looks like any shot.
   - A let is called just after the serve: the frame play stops. The serve again is a new rally.
2. Build: `uv run --project pipeline python bench/build_labels.py m01 --serves-only --format doubles --gym <gym> --camera <baseline|corner>`.
   The first time, a window opens to click the court points on frame 0.
3. Commit `train/labels/m01.json` and `train/labels/wip/m01.json`.

## Labelling every hit (for the hit detector)

Adds every hit after the serve to a match that already has its serves and rally ends.
The code's own hits are shown as drafts, so most hits only need checking.

1. Pre-fill (once, ~10 min per match; already done for BR01-08):
   `uv run --project pipeline --extra cuda python bench/hit_prefill.py BR01`.
   Writes draft hits to `labels/wip/hits/BR01.json`. It never overwrites an existing file.
2. Label: `uv run --project pipeline python bench/hit_label.py BR01`.
   It opens just before the first rally you haven't finished. Press **space** to play. It pauses
   on each draft hit (orange on the timeline) and at the rally end.
   - Draft right (frame and player): **Enter**.
   - Draft a few frames off, or wrong player: step with **left / right** to the frame the racket
     meets the shuttle, then **1-4**. This replaces the draft.
   - Not a hit at all: **x**.
   - A hit the code missed: pause there, step to the contact frame, **1-4**.
   - Rally done: **c**. It goes on to the next rally.
   Players are named as in the serve labels: team A (p1, p2) starts on the near side.
3. Build: `uv run --project pipeline python bench/hit_label.py BR01 --build`.
   It refuses while drafts are left or rallies aren't finished, and lists them.
   It rewrites `labels/BR01.json` with every hit (the serves stay as they are).
4. Commit `train/labels/BR01.json` and `train/labels/wip/hits/BR01.json`.

## Labelling shot types (for the shot type model)

Per hit, one key says what kind of shot it is and one says forehand or backhand. Needs every
hit labelled (above); about 4 s per hit, ~20-25 min per match.

    uv run --project pipeline python bench/shot_label.py BR01

It loops each hit slowed down, from just before the racket meets the shuttle until the next
hit, with a red border on the hit itself. The type is the shot the player is trying to hit, not
what came before it (a drive in reply to a smash is a drive). Type keys: **c** clear, **d** drop,
**s** smash, **n** net shot, **r** drive, **l** lift, **p** push, **b** block, **k** net kill,
**u** unsure. Hand keys: **f** forehand, **h** backhand, **x** can't tell (the side of the body
the racket meets the shuttle on). Hold a key to see its name big at the top of the video; let
go to save it. The top left of the video shows the rally, hit, hitter, and the type and hand so
far (yellow until both are in); the top right shows what the previous hit got. A hit moves on
once it has both. The serve is filled in as a backhand serve and
skipped; press **f** or **x** on it only to change the hand. **,** / **.** move
between hits, **Backspace** clears a hit's type and hand. Saved to
`train/labels/shots/<match>.json`; `--count` shows how many of each type and hand. Commit that
file.

Bench clips work the same way (`bench/shot_label.py 001`) and save to
`bench/labels/shots/<clip>.json`. Never train on these: they are the test.

**Label the shot the player is trying to hit** (rule changed 2026-11-30; BR01 and BR02 were
mostly labelled this way already). Read it from the swing, the body and where they stand; where
those don't settle it, the flight decides. A mishit is the shot it was meant to be: a drive that
floats up is still a drive, a block that goes into the net is still a block.

**Borderline cases.** Where the hitter stands = the middle between their feet at the hit. Front =
between the net and the short service line (the line you can see, about 2 m from the net); the
rest of their half is the middle and the back. Standing on the short service line counts as front.

- High: racket meets the shuttle above the head after a full overhead swing = clear; at head
  height or below = lift. Where the player stands doesn't matter for these two.
- Soft, not overhead (rule 2026-11-30 evening): where the hitter stands and where the shuttle
  lands decide; the swing doesn't. "Short" = lands before the other side's short service line.
  Front + short = net shot. Front + past it = push. Middle/back + short = block. Middle/back +
  past it = drive. A soft shot after a full overhead swing that lands short = drop, from anywhere.
- Net kill (rule 2026-12-02): from the front, hit downwards from above the net with a short tap
  or punch = net kill, fast or soft, wherever it lands. A full overhead swing going down at the
  net = smash, not net kill.
- Fast and downwards from the middle or back, or after a full overhead swing from anywhere = smash. Fast drop or
  smash: by the swing; if the swing doesn't tell, one that lands
  within about a step past the service line is a drop, well into mid-court a smash.
- Drive or smash (rule changed 2026-12-01 night): hit overhead AND going down, even slightly =
  smash. Overhead but flat (not going down at all, e.g. a short player's full overhead swing)
  = drive. Anything else fast (flat, or hit at the shoulder or lower) = drive.
- Push or drive: from the middle or back, a flat shot is always a drive, however soft. From the
  front, flat and landing past the short service line: fast = drive, anything slower = push.
  From the front the shuttle decides, not the swing (rule 2026-12-01): push unless the shuttle
  is clearly fast, like a fast flat or downward drive. A hard swing alone doesn't make it a
  drive. A shot that brushes the net = the closest type, usually push.
- Lift or drive (rule 2026-12-01): the shuttle decides, not the swing. High enough that the
  receiver can get a full overhead swing on it = lift. Stays flat, at body height or lower, so
  the receiver can't swing overhead = drive, however low and upward the swing was (a smash
  defence met at the knee that goes flat and tight to mid-court is a drive). A flat, fast lift
  that goes to the back, high enough to take overhead = lift.
- Push or lift (soft, from the front): swinging up to send it high and deep = lift; a flat,
  guided push, slower than a drive = push. If the swing doesn't tell: the receiver can get under
  it and smash = lift; it has already dropped too low = push.
- Judge reach against a player of normal height, not the actual (maybe very tall) opponent.
- Only what the video shows counts: the swing, the body, where they stand, the flight. Not what
  you know about this player from other rallies.
- Hits the net tape (rule 2026-12-01 night): it carries on much as it would have (brushes over,
  goes across like a drive) = the closest type. It is stopped or turned on its way up = the shot
  they were trying to hit, read from where they stand and the swing (a low lift from the front
  that hits the tape = lift). Only if that doesn't tell = **u**.
- Can't decide in about 3 s, shuttle hidden, or a mishit where you can't tell what was meant = **u**.
  Don't guess.
- A flick serve is still a serve.

## Clicking the server (for telling players apart)

Ties a person in the picture to a name once per rally, so the code's player names can be
checked and the look model can learn what each player looks like across a match. Needs the
serves labelled and phase0 run (the boxes come from `frames.json`). Works for training matches
and bench clips; about 3 seconds per rally.

    uv run --project pipeline python bench/server_label.py BR01
    uv run --project pipeline python bench/server_label.py 001

The tool jumps to each serve and boxes everyone on court; the status line says who served
(from your serve label). Click the server's box and it moves to the next rally. **left /
right** show the frames just before and after (boxes only exist every few frames), **s**
skips a rally where no box fits the server, **b** goes back one rally. Every click is saved
to `train/labels/servers/<clip>.json`; reopening carries on where you left off.

**Every hitter (bench clips):** the same tool with `--hits` steps through every labelled hit
and you click the hitter's box; the serves are filled in from your server clicks, so it
skips them. Saved to `train/labels/hitters/<clip>.json`.
It checks which person the hit detector picks, without going through the code's player names.

    uv run --project pipeline python bench/server_label.py 001 --hits

## Labelling hard moments (for the hit detector)

Instead of every hit in a whole match: short 2 s windows of live play where today's hit
detector is likely wrong (unsure, shuttle hidden, a player's box gone, serves, plus a few sure
hits). Needs phase0 run on the match.

1. Pick the moments (~30 s for 5 matches):
   `uv run --project pipeline --extra cuda python bench/hit_moments.py BR09 BR10 BR11 BR12 BR13`.
   Writes `outputs/hit_moments/<match>.json` (~55-60 per match).
2. Label: `uv run --project pipeline python bench/moment_label.py BR10`.
   Each window plays once. Mark **every** hit in it: step to the contact frame, **n** (near
   side, the camera's side) or **f** (far side); **Enter** accepts a draft that's right, **x**
   removes one. **c** when done (also when there are no hits), **u** if you can't tell.
3. Commit `train/labels/moments/<match>.json`.
