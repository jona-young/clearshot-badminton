# pipeline

Python 3.11 package `clearshot`: video → match JSON (see `shared/match.schema.json`).

## Setup

```bash
uv sync --extra cuda      # WSL2 + RTX 4070, or the RunPod image (CUDA 13.0 wheels)
uv sync --extra cpu       # MacBook / CI
uv run clearshot env      # prints torch version and whether CUDA is visible
uv run pytest
```

`cpu` and `cuda` are mutually exclusive extras; both resolve into the one `uv.lock`.

Pass the extra on every `uv run` that needs torch (`uv run --extra cuda ...`): a bare `uv run` re-syncs to the base set and uninstalls torch.

## Phase 0: stock models on club footage

```bash
uv run --extra cuda clearshot weights          # once: downloads + sha256-checks into ../weights/
uv run --extra cuda clearshot phase0 ../data/club1.mp4 --court ../data/club1.court.json
```

- `--court`: if the file doesn't exist, a window opens on the first frame. Click the outer
  (doubles) corners in order near-left, near-right, far-right, far-left, then press Enter. The file is
  saved and reused on later runs. Without `--court`, everyone in the gym is drawn.
- `--start/--end` (seconds) process a slice; `--no-video` skips the annotated video.
- Writes `outputs/<video>/`: `annotated.mp4`, `frames.json` (per-frame shuttle, poses every
  `pose_stride` frames, court corners), `summary.txt` (detection rates, IDs, timing).
- Speed on the RTX 4070: about 1.6x realtime (10 min of video takes about 16 min), using about 1.5 GB of VRAM.

## Physics simulator

```bash
uv run --extra cuda clearshot simulate -o ../outputs/sim/s0.match.json --rallies 50 --seed 0
```

Writes a schema-valid synthetic match: rallies of shuttle flights under gravity + quadratic drag
(`a = g - k|v|v`), with the exact fake camera in `court.calibration` and the flights projected to
pixels in `shuttle_track` (`--pixel-noise` adds Gaussian noise). Each shot's true `p0_m`, `v0_mps`
and `drag_coeff` are stored, so it doubles as ground truth for the 3D fit.

## Layout

- `src/clearshot/schema/match.py`: generated Pydantic models. Regenerate with `../shared/generate.sh`, never edit by hand.
- `src/clearshot/cli.py`: `clearshot` entry point.
- `src/clearshot/physics/`: flight simulator, fake camera, synthetic match generator.
- `src/clearshot/weights.py`: weight archives (URL + sha256); `clearshot weights` fetches them.
- `src/clearshot/court.py`: court geometry, image <-> court-floor homography.
- `src/clearshot/phase0/`: Phase 0 runner (shuttle, pose, render, court picker).
- `src/clearshot/third_party/`: vendored upstream code with its licenses (see its README).
- `Dockerfile`: GPU image for local Docker testing and RunPod Serverless.
