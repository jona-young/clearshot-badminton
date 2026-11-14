# Clearshot

Badminton match video → 3D rally replay, heatmaps, opponent patterns.
Full plan: docs/PLAN.md

## Structure
- pipeline/  Python 3.11, PyTorch (CUDA), ML + physics fit, Docker → RunPod
- web/       Next.js + TypeScript + React Three Fiber, Vercel
- shared/    match JSON schema (source of truth for both sides)
- bench/     benchmark clips + bench.py
- docs/      plan, license register, filming guide

## Rules
- Only permissive licenses (MIT/Apache/BSD). No Ultralytics, no MonoTrack code.
- Log every third-party component in docs/LICENSES.md.
- GPU work runs in WSL2 on the Windows desktop (RTX 4070).
- Raw video and model weights never go in git.