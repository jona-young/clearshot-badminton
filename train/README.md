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
