# License register

Every third-party component that ships in the pipeline image, the web app, or is used to build them.
Rule (CLAUDE.md): permissive licenses only (MIT / Apache-2.0 / BSD). No Ultralytics, no MonoTrack code.
Add a row **before** adding the dependency. Model weights get their own row, separate from the code.

## Pipeline (Python): runtime

| Component | Version | License | Use | Notes |
| --- | --- | --- | --- | --- |
| PyTorch (`torch`) | ≥2.13 (cu130 / cpu wheels) | BSD-3-Clause | Inference, training | CUDA wheels bundle NVIDIA CUDA/cuDNN libraries under NVIDIA's redistributable license terms |
| torchvision | ≥0.28 | BSD-3-Clause | Image ops, models | |
| NumPy | ≥2.1 | BSD-3-Clause | Arrays | |
| SciPy | ≥1.14 | BSD-3-Clause | `least_squares` 3D trajectory fit | |
| OpenCV (`opencv-python-headless`) | ≥4.10 | Apache-2.0 | Video I/O, `solvePnP` calibration | Wheel bundles FFmpeg (LGPL-2.1, dynamically linked); keep it as the unmodified wheel |
| Pydantic | ≥2.9 | MIT | Match JSON models | |

## Pipeline (Python): build and dev only

| Component | License | Use |
| --- | --- | --- |
| uv | MIT / Apache-2.0 | Env and lockfile |
| hatchling | MIT | Build backend |
| datamodel-code-generator | MIT | Schema → Pydantic codegen |
| pytest | MIT | Tests |
| Ruff | MIT | Lint, format |
| `python:3.11-slim-bookworm` image | PSF-2.0 + Debian packages (mixed, mostly permissive/GPL system tools) | Docker base; system packages are not linked into our code |

## Web (TypeScript): runtime

| Component | License | Use | Notes |
| --- | --- | --- | --- |
| Next.js | MIT | App framework |
| React, React DOM | MIT | UI |
| three.js | MIT | 3D rendering |
| @react-three/fiber | MIT | React renderer for three.js |
| @react-three/drei | MIT | R3F helpers (orbit controls etc.) |
| Tailwind CSS | MIT | Styling |
| Geist, Geist Mono fonts (via `next/font/google`) | SIL OFL-1.1 | Typography (self-hosted at build) | Standard open font license, allows commercial use and embedding; not MIT/Apache/BSD, so swap it if the rule is meant strictly |

## Web (TypeScript): build and dev only

| Component | License | Use |
| --- | --- | --- |
| TypeScript | Apache-2.0 | Compiler |
| ESLint, eslint-config-next | MIT | Lint |
| json-schema-to-typescript | MIT | Schema → TS codegen |
| pnpm | MIT | Package manager |

## Planned (from docs/PLAN.md): verify the license of code **and weights** before adding

| Component | Expected license | Stage | Status |
| --- | --- | --- | --- |
| TrackNetV3 | MIT | 4. Shuttle tracking | Not added. Check repo LICENSE and the pretrained weights' terms |
| RTMDet (MMDetection) | Apache-2.0 | 2. Player detection | Not added. COCO-trained weights: check annotation terms (CC BY 4.0) |
| RTMPose (MMPose) | Apache-2.0 | 3. Pose | Not added. Same weights check as RTMDet |
| ByteTrack | MIT | 2. Player tracking | Not added |
| CVAT | MIT | Labelling (self-hosted, not shipped) | Not added |

## Prohibited

| Component | License | Why |
| --- | --- | --- |
| Ultralytics (YOLOv5/v8/11 etc.) | AGPL-3.0 | Copyleft would cover the hosted service; commercial license not wanted |
| MonoTrack | Research code, no commercial license | 3D fit is a clean-room implementation; do not read or copy its code |
