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

## Layout

- `src/clearshot/schema/match.py`: generated Pydantic models. Regenerate with `../shared/generate.sh`, never edit by hand.
- `src/clearshot/cli.py`: `clearshot` entry point.
- `Dockerfile`: GPU image for local Docker testing and RunPod Serverless.
