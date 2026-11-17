# Labelling benchmark clips

One JSON file per clip: `bench/labels/<clip>.json`, in the format defined (and validated) by
`bench/labels.py`; `bench/label.example.json` is a small example. You don't write it by hand:
players and corners are labelled in CVAT, the shuttle and rally events in our own labeller,
and `build_labels.py` combines them.

## Workflow per clip

Hardest clips first. Replace `<clip>` with the clip name, e.g. `007`.

**0. Start CVAT** (once per session), then open http://localhost:8080

```bash
cd ~/cvat && CVAT_VERSION=v2.83.0 docker compose up -d
```

**1. Create the task and upload the drafts** (CVAT)

1. Project → **+** → **Create a new task**. Name it exactly `<clip>` (the build step finds it by name).
2. **Select files → My computer**: `\\wsl.localhost\<distro>\home\jarlo\code\clearshot\bench\clips\<clip>.mp4`.
3. Leave **Start frame**, **Stop frame** and **Frame step** empty. **Submit**.
4. Task page: **Actions → Upload annotations → CVAT 1.1** → `bench/outputs/prelabel/<clip>/cvat.xml`.

The drafts come from the phase0 run (`bench/prelabel_to_cvat.py`): shuttle, 4 corners on
frame 0, and one box track per player with `id` and `team` already set.

**2. Fix the players** (CVAT)

- Check the 4 corners on frame 0.
- Hide the `shuttle` track (eye icon); the shuttle is labelled in the labeller instead.
- Go through every frame in `bench/outputs/prelabel/<clip>/players_check.txt`:
  - **ID swaps** (a box starts following the partner): note the frame and the two ids and ask
    Claude to swap them in the database. Don't fix swaps by hand in CVAT.
  - **Missing or bad boxes:** fix them yourself. Turn on **Settings → Workspace → Show all
    interpolation tracks** to see hidden tracks, then **O** to show one and drag it into place.
- After Claude fixes a swap, reload the page before you carry on.
- **Ctrl+S** to save.

**3. Shuttle and events** (labeller; saves every 30 s and on close)

```bash
cd ~/code/clearshot
uv run --project pipeline python bench/shuttle_label.py <clip>
```

**4. Build the final labels**

```bash
uv run --project pipeline python bench/build_labels.py <clip> --gym <gym> --camera <baseline|corner> --tags <tag> <tag>
```

If it prints "not written", fix the frames it lists and run it again.

**5. Commit**

```bash
git add bench/labels/<clip>.json bench/labels/wip/<clip>.json
git commit -m "Bench: labels for clip <clip>"
```

## Events-only clips (quick)

Only hits, rally ends and landings: roughly 10 min per minute of video instead of about an
hour. Enough to score hits, rallies and landings; the scorecard shows the shuttle and player
columns as `–` for these clips. No CVAT and no pipeline run needed.

1. **Label the events** (labeller): `uv run --project pipeline python bench/shuttle_label.py <clip>`.
   Play with **p** (**[** / **]** for speed), pause near each hit, step with **left / right**,
   then **1–4** for the hitter, **e** for the rally end, **Shift + click** for the landing.
   Shuttle dots don't need reviewing.
2. **Build the labels**:

   ```bash
   uv run --project pipeline python bench/build_labels.py <clip> --events-only --format <singles|doubles> --gym <gym> --camera <baseline|corner>
   ```

   The first time, a window opens to click court points on frame 0 (saved as
   `bench/clips/<clip>.court.json`). The map on the right highlights the point to click
   next; press **Tab** to skip one that's cut off or hidden. Any 4+ points work: when the
   near corners are cut off, use the near service lines instead. Once 4 fit, the whole court
   is drawn over the frame; its lines should sit on the painted ones. Click carefully: on
   001 a corner 47 px off moved the landing error from ~6 cm to ~70 cm.
3. **Commit** as below.

Players are named, not boxed: team A (p1, p2) starts on the near side, team B (p3, p4) far;
in singles p1 near, p2 far.

## What to label

| Item | Where | Rule |
| --- | --- | --- |
| Court corners | CVAT, frame 0 | 4 outer doubles corners: near-left, near-right, far-right, far-left (as seen from the camera). If a corner is cut off, don't guess it: click court points in the window from step 2 of the events-only route, which works out the hidden corners. |
| Players | CVAT | One track per person, same `id` all clip. Team A starts on the near side. Doubles `p1`/`p2` = A, `p3`/`p4` = B; singles `p1`, `p2`. Box the body, not the racket. Only every 5th frame is kept, so adjust where the box clearly drifts or the motion changes, not on a schedule. |
| Shuttle | Labeller | Only inside rallies (serve to rally end), every frame: click it, or mark it not visible. Never background shuttles. Frames between rallies are ignored. |
| Hits | Labeller | Frame closest to racket contact, and who hit it. The serve is the first hit and starts the rally. |
| Rally end | Labeller | Last frame in play: the landing frame, the frame it hits the net, or when play stops. |
| Landing | Labeller | First frame on the floor, at the cork's contact point. Only when it lands during play: none for net, caught or out of frame. |
| Keypoints | – | Only if the weights decision isn't cleared (docs/PLAN.md). |

**Net:** rally end on the frame it hits the net, and no landing, even if it drops to the floor
afterwards.

Every frame inside a rally must be reviewed (green) in the labeller; yellow draft points there
make the build step refuse. Pixels are in the clip's full resolution, and frames are 0-based
indices into the clip file.

## Labeller controls

| Input | Does |
| --- | --- |
| Left click | Shuttle is here, next frame |
| Right click | Shuttle not visible, next frame |
| Space | Accept the dot shown, next frame (hold to run) |
| p | Play and accept every frame; any click pauses. `[` / `]` slower / faster |
| ← / → | Previous / next frame without changing anything (Shift: 10 frames) |
| n | Next unreviewed frame |
| j | Next suspicious frame (sudden jump, or a red x) |
| 1 2 3 4 | Hit by p1–p4 on this frame (again to remove) |
| e | Rally end on this frame (again to remove) |
| Shift + click | Landing point on this frame |
| Shift + right click | Remove the landing on this frame |
| Click the timeline | Jump there |
| Ctrl+S | Save. Esc or closing the window saves and quits |

Dots: yellow draft, orange inpainted guess, cyan cleaned or filled in by the pipeline (look
closer at these), green reviewed, red x a draft point hidden as off-court (click it to restore).
Timeline: green reviewed, grey not, white hit, red rally end, magenta landing.

## CVAT controls

| Input | Does |
| --- | --- |
| F / D | Next / previous frame |
| V / C | Forward / back 10 frames |
| N | Draw again with the last tool and label |
| O | Hide / show the selected track from this frame on |
| L | Lock the selected object |
| Esc | Cancel drawing |
| Ctrl+Z | Undo (also brings back an object deleted by accident, before you save) |
| Ctrl+S | Save |

If a box won't drag, its pushpin in the sidebar is filled in (pinned): click it to unpin.
Avoid Ctrl+Shift+R in CVAT: it rotates the image instead of reloading the page.
