# Labelling benchmark clips

One JSON file per clip: `bench/labels/<clip name>.json`. The exact format is defined in
`bench/labels.py` (validated on load), and `bench/label.example.json` is a small example.
You label in CVAT; a converter (to come) turns the CVAT export into this file.

## Conventions

- **Frames** are 0-based indices into the clip file (not the original full video).
- **Pixels** are in the clip's full resolution (e.g. 1920×1080).
- Label everything in pixels. bench.py converts to court metres using the 4 corners.

## What to label

| Item | What to mark | Notes |
| --- | --- | --- |
| Court corners | 4 outer doubles corners, once per clip | Order: near-left, near-right, far-right, far-left (as seen from the camera). The camera doesn't move, so one frame is enough. |
| Players | ID `p1`–`p4` and team | Team A starts on the near side. Keep each person's ID for the whole clip. Singles: `p1`, `p2`. |
| Shuttle | Shuttle centre on every frame it's visible | Only the shuttle in this court's match, never background shuttles. If it's hidden or out of frame, leave that frame empty. |
| Hits | Frame of racket contact, and who hit it | Pick the frame closest to contact. The first hit (serve) starts the rally. |
| Rally end | Last frame the shuttle is in play | The landing frame, the net, or when play stops. |
| Landing | First frame the shuttle touches the floor, and the cork's contact point | Skip if it never reaches the floor in view (net, caught, out of frame). |
| Player boxes | Box around each player's body | Body only, not the racket. Keyframes plus CVAT interpolation are fine; the converter keeps every 5th frame. |
| Keypoints (only if the weights aren't cleared) | 17 COCO keypoints per player, on the same frames as the boxes | Mark hidden joints as occluded with a best guess. |

## CVAT project setup

Create one project with these labels, then one task per clip:

| CVAT label | Shape | Attributes |
| --- | --- | --- |
| `corner` | points, on one frame | `name`: near-left / near-right / far-right / far-left |
| `shuttle` | points track | – |
| `player` | rectangle track | `id`: p1–p4, `team`: A / B |
| `hit` | tag | `player`: p1–p4 |
| `rally_end` | tag | – |
| `landing` | points | – |
| `pose` (only if needed) | skeleton, 17 COCO points | – |

Start from the stock TrackNet pre-labels for `shuttle` and correct them, rather than clicking
from scratch. Label the hardest clips first.
