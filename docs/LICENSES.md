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
| ONNX Runtime (`onnxruntime-gpu` / `onnxruntime`) | ≥1.32 | MIT | Detector + pose inference | GPU build targets CUDA 13; uses the CUDA libs from the torch wheels |
| flatbuffers | (via ONNX Runtime) | Apache-2.0 | Transitive | |
| protobuf | (via ONNX Runtime) | BSD-3-Clause | Transitive | |

## Pipeline (Python): vendored code (`pipeline/src/clearshot/third_party/`)

| Component | Upstream commit | License | Use | Notes |
| --- | --- | --- | --- | --- |
| TrackNetV3 `model.py` (TrackNet, InpaintNet) | qaz812345/TrackNetV3 @ 6eda442 | MIT (© 2024 qaz812345) | 4. Shuttle tracking | Unmodified; LICENSE kept next to it. Inference loop is our own reimplementation |
| rtmlib pose pre/post-processing | Tau-J/rtmlib @ 5ea82df | Apache-2.0 | 3. Pose | Modified (changes listed in the file header); LICENSE kept next to it |

## Model weights

Code licence and weights licence are separate questions, and so is the licence of the data the weights were trained on. "Phase 0 only" = fine for internal evaluation, **not cleared to ship** in the product.

| Weights | Source | Weights licence | Training data | Status |
| --- | --- | --- | --- | --- |
| TrackNetV3 `TrackNet_best.pt`, `InpaintNet_best.pt` | TrackNetV3 README (Google Drive), sha256 in `clearshot/weights.py` | MIT: the repo LICENSE explicitly covers "pretrained model checkpoints" | Shuttlecock Trajectory Dataset (TrackNetV2 / NYCU); dataset terms **not verified** | OK for Phase 0. Before launch: verify dataset terms (we fine-tune from these, so the question carries over) |
| YOLOX-m HumanArt person detector (`yolox_m_8xb8-300e_humanart`) | download.openmmlab.com (rtmlib default) | OpenMMLab releases checkpoints under Apache-2.0 (not stated per-file) | COCO + Human-Art; Human-Art terms **not verified** | Phase 0 only. Replace with RTMDet trained on cleared data, or verify |
| RTMPose-m body7 (`rtmpose-m_simcc-body7_pt-body7_420e-256x192`) | download.openmmlab.com (rtmlib default) | Apache-2.0 per MMPose (not stated per-file) | AI Challenger, COCO, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18. rtmlib's maintainer says they have not checked these for commercial use; some are research-only | Phase 0 only. **Open question for launch:** pose weights trained on commercially usable data (e.g. COCO-only, or our own labels) |
| RTMPose-m Halpe26 (`rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192`), 26 body points incl. toes and heels | download.openmmlab.com (rtmlib default), sha256 in `clearshot/weights.py` | Apache-2.0 per MMPose (not stated per-file) | body7 datasets + Halpe (26 points). Same caveat as body7: some research-only | Phase 0 only (shot type model reads the toes). Same open question for launch as body7 |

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
| Permanent Marker font (Font Diner; via `next/font/google`, and `docs/brand/website/fonts/`) | Apache-2.0 | Handwritten notes on the site; logo wordmark (already outlined in the logo SVGs); brand landing-page mockup | Self-hosted at build |
| Bricolage Grotesque font (via `next/font/google`, and `docs/brand/website/fonts/`) | SIL OFL-1.1 | Site text and headings (self-hosted at build); brand landing-page mockup | Standard open font licence: allows commercial use and embedding; not MIT/Apache/BSD, so swap it if the rule is meant strictly |
| Space Mono font (via `next/font/google`, and `docs/brand/website/fonts/`) | SIL OFL-1.1 | Numbers and labels on the site (self-hosted at build); brand landing-page mockup | Same note as Bricolage Grotesque |
| shadcn/ui components (copied into `src/components/ui/`) | MIT | Buttons, cards, accordion, form fields, menu sheet | Copied source, not a package; `shadcn` package also supplies `shadcn/tailwind.css` |
| Magic UI components (copied into `src/components/ui/`) | MIT | Blur fade, dot pattern, border beam, number ticker, shiny text | Copied source from magicui.design |
| @base-ui/react | MIT | Accessible primitives under the shadcn components | |
| class-variance-authority | Apache-2.0 | Component style variants | |
| cn | MIT | Class-name merging (`cn()`) | From the shadcn-ui org |
| tw-animate-css | MIT | Tailwind animation classes | |
| motion | MIT | Animations used by Magic UI | |
| lucide-react | ISC | Icons | ISC is MIT-equivalent in practice (same permissions, shorter text); not literally MIT/Apache/BSD, so swap it if the rule is meant strictly |
| react-markdown, remark-gfm | MIT | Show docs/FILMING.md on the filming guide page | |

## Web (TypeScript): build and dev only

| Component | License | Use |
| --- | --- | --- |
| TypeScript | Apache-2.0 | Compiler |
| ESLint, eslint-config-next | MIT | Lint |
| json-schema-to-typescript | MIT | Schema → TS codegen |
| Vitest | MIT | Unit tests |
| Playwright (`@playwright/test`) and its Chromium download | Apache-2.0 (Chromium: BSD-3-Clause and others) | Browser tests | Browser lives in `~/.cache/ms-playwright`, not in git or the shipped site |
| pnpm | MIT | Package manager |

## Planned (from docs/PLAN.md): verify the license of code **and weights** before adding

| Component | Expected license | Stage | Status |
| --- | --- | --- | --- |
| RTMDet (MMDetection) | Apache-2.0 | 2. Player detection | Not added. Phase 0 uses YOLOX-m (see Model weights). COCO-trained weights: check annotation terms (CC BY 4.0) |
| ByteTrack | MIT | 2. Player tracking | Not added |
| CVAT | MIT | Labelling (self-hosted, not shipped) | Not added |

## Prohibited

| Component | License | Why |
| --- | --- | --- |
| Ultralytics (YOLOv5/v8/11 etc.) | AGPL-3.0 | Copyleft would cover the hosted service; commercial license not wanted |
| MonoTrack | Research code, no commercial license | 3D fit is a clean-room implementation; do not read or copy its code |
