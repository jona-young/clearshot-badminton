# Clearshot

Turns a phone video of an amateur badminton match into per-player stats: every hit, who hit it, the shot type, and where the shuttle landed. Each stat links back to its moment in the video.

Built solo between November and December 2026. **Status: parked.** The pipeline runs from start to finish, but the accuracy gains I could still find were too small to justify more work. The numbers and the dead ends are below.

## What it does

One phone on a tripod films a doubles match from a corner of the court. The pipeline then runs these steps:

1. **Court:** the user clicks the four court corners once. That gives the camera position, so pixels can be turned into court metres.
2. **Players:** a person detector (YOLOX) and a pose model (RTMPose) find the four players and their joints, ignoring people on other courts.
3. **Shuttle:** TrackNetV3 marks candidate shuttle spots in every frame. My own picker model chooses the real one when there are several.
4. **Rallies:** a live/dead detector splits the match into rallies and pauses.
5. **Hits:** my own hit detector, a 1-D convolutional network over about 70 numbers per frame (shuttle path, wrists, feet, and so on), marks each hit and its side of the net.
6. **Who hit it:** each hit goes to one of the four players, using position, appearance (clothing colours) and serve order.
7. **Shot type:** a model names each shot (clear, drop, smash, drive, lift, net shot and so on).
8. **3D flight:** each shuttle flight is fitted to a physics model (gravity plus air drag) to estimate height and landing spot.

The output is one match JSON file, whose format is defined in `shared/`. The web app reads it.

## Results

All scores are measured on 4 full matches (1,173 hand-labelled hits) that no model was trained on.

| Measure | Result |
| --- | --- |
| Hits found and given to the right player (false hits count against it) | **81.9%** |
| Hit detector errors (missed plus false hits) | 133, about 11% |
| Shot type correct on an unseen match | **81.8%** (target was 80%) |
| Processing time on an RTX 4070 | about 3.3 times the video length |

The target for a public beta was about 90–95% right on hits. Below that, too many hits get credited to the wrong player in their stats.

## What didn't work

These attempts are kept in the history because they shaped the final design:

- **Fine-tuning the shuttle tracker** (TrackNetV3) on my own footage. It got worse, twice.
- **A video model that watches the whole picture** (X3D, the design of a 2023 badminton challenge winner), alone and combined with the existing hit detector. On unseen matches it made about twice as many errors. It memorised the 8 training matches instead of learning from them.
- **More hit labels.** Training on 8 matches instead of 5 gave no gain.
- **Perfect shuttle positions.** A test with hand-clicked shuttle positions cut hit errors only from 41 to 34. So the tracker was not the main limit.

My conclusion: the next real gain needs much more labelled footage from many more gyms, not a better model on the same data.

## Repository layout

| Folder | Contents |
| --- | --- |
| `pipeline/` | Python 3.11 + PyTorch: the video-to-match-JSON pipeline, CLI `clearshot` (see `pipeline/README.md`) |
| `web/` | Next.js + TypeScript: results page, 3D rally replay (React Three Fiber), marketing site |
| `shared/` | Match JSON schema, the source of truth for both sides |
| `bench/` | Benchmark, labelling tools, training and scoring scripts for each model |
| `train/labels/` | Hand labels: hits, hitters, servers, shot types, shuttle clicks |
| `docs/` | Product plan, filming guide, glossary, licence register |

Videos and model weights are not in the repository. The footage shows real club players.

## Tech

PyTorch, ONNX Runtime, OpenCV, SciPy (flight fitting), Pydantic. Next.js, React Three Fiber, Tailwind. Training ran on a local RTX 4070 and on rented RunPod GPUs.

Only permissively licensed third-party code and models (MIT, Apache-2.0, BSD) were used. Each one is listed in `docs/LICENSES.md`.
