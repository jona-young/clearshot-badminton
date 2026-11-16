# bench

Benchmark clips and the scorecard that every pipeline change is measured against (see docs/PLAN.md, "Benchmark").

## Layout

- `clips/`: 10 clips of 1–2 minutes from 2–3 gyms. Not in git: download from R2 (script to come).
- `labels/`: hand-labelled ground truth per clip (court corners, shuttle pixel per frame, hit frames and hitter, landing spots, player boxes). Small JSON, committed. Format and how to label: `LABELS.md`.
- `outputs/`: match JSON and annotated videos from each run. Not in git.
- `scores/`: one scorecard JSON per run, named by git commit. Committed, so runs can be compared over time.

## Run

```bash
uv run --project pipeline --extra cuda python bench/bench.py
```

Scorecard: shuttle detection rate, hit precision and recall, landing error (cm), player ID switches.
