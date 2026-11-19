# Clearshot

Badminton match video → 3D rally replay, heatmaps, opponent patterns.
Full plan: docs/PLAN.md

## Structure
- pipeline/  Python 3.11, PyTorch (CUDA), ML + physics fit, Docker → RunPod
- web/       Next.js + TypeScript + React Three Fiber, Vercel
- shared/    match JSON schema (source of truth for both sides)
- bench/     benchmark clips + bench.py
- docs/      plan, license register, filming guide, glossary

## Rules
- Only permissive licenses (MIT/Apache/BSD). No Ultralytics, no MonoTrack code.
- Log every third-party component in docs/LICENSES.md.
- GPU work runs in WSL2 on the Windows desktop (RTX 4070).
- Raw video and model weights never go in git.

## Working style
- One branch per scoped piece of work (e.g. `phase0`, `web-viewer`); never commit to main directly.
- Commits are small and single-purpose; don't mix unrelated changes in one commit.
- Answer questions only within their scope; no unrequested extras.
- Explain in plain words, as if to someone new to the topic: short sentences, one idea each.
- Use a concrete example or number when explaining a measurement or concept.
- Define any technical term the first time it's used, or don't use it.
- If a request makes an action conditional ("once confirmed", "then", "after X")
  or it's unclear whether to act or just answer: answer only, then ask before
  any code change, branch, commit or push.
- Use the terms in docs/GLOSSARY.md, with its meanings; read it before explaining.
- Don't coin shorthand labels for mechanisms (e.g. "the pull"); say what the
  code does each time.