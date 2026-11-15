# third_party

Vendored code. Each folder keeps its upstream LICENSE and has a row in docs/LICENSES.md.
Excluded from Ruff so diffs against upstream stay readable.

| Folder | Upstream | Commit | License | What is vendored |
| --- | --- | --- | --- | --- |
| `tracknetv3/` | https://github.com/qaz812345/TrackNetV3 | 6eda442 (2026-09-03) | MIT | `model.py` unmodified (TrackNet, InpaintNet) |
| `rtmlib/` | https://github.com/Tau-J/rtmlib | 5ea82df (2026-11-07) | Apache-2.0 | RTMPose pre/post-processing, modified; see header of `pose_ops.py` |

Inference loops around these models (TrackNetV3 `predict.py`, rtmlib `Body`) are not vendored;
`clearshot/phase0/` reimplements them.
