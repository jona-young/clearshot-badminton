# Clearshot — Technical Plan

Nov 14, 2026 · @Jonathan

## Current to-do (updated Nov 15, 2026)

Steps 5–7 are the owner's (manual); steps 8–9 are built by Claude Code and can start before the data is ready.

**This week**
1. ~~Gate 0: show coaches the annotated video and 3D replay~~ (passed: coaches interested).
2. Book the lawyer: consent form, plus whether the RTMPose/YOLOX weights can ship.
3. Sign up 3–5 partner clubs.
4. ~~Filming guide v0~~ (done: docs/FILMING.md).

**Data (owner)**
5. Film and pick 10 benchmark clips from 2–3 gyms (singles and doubles, behind the baseline and corner, hard lighting).
6. Self-host CVAT and pre-label with stock TrackNet.
7. Hand-label the clips (plus 17 keypoints on players if the weights aren't cleared).

**Build (Claude Code), in parallel with labelling**
8. Benchmark harness (`bench/bench.py`): define the label format now; real scores once 2–3 clips are labelled.
9. Crude end-to-end pipeline, built in this order:
   - a. 3D trajectory fit, tested against `clearshot simulate` data
   - b. calibration (any 4+ court points → full camera model)
   - c. track cleaning and hit detection
   - d. stats and match JSON output
10. One Docker image running locally and on RunPod.
11. Thin web shell: login, upload to R2, job status, the viewer.

**Ongoing**
12. Send a replay to 2–3 coaches every 2 weeks.

## Overview

v1 turns one fixed-camera video of a badminton match into an interactive 3D court replay with shuttle height, speed, landing spots and footwork heatmaps. It serves two customers: clubs and coaches, who pay the most, and individual players, who bring volume and word of mouth.

- **Clubs and coaches:** clubs and academies, priced per club by video hours with unlimited coach seats, at about $80–595 per month.
- **Individual players:** recreational and competitive players who want to see their own game, with no fixed commitment: free to start, then pay per match or a low monthly plan.
- **Input:** a phone on a tripod, 3–4 m high, behind one baseline, filming a busy multi-court gym.
- **v1 output:** a shareable link to a 3D rally replay, per-shot height, speed and landing spot, plus player footwork trails and heatmaps.
- **Edge over existing apps:** a true 3D replay (most competitors show 2D), robust in crowded club gyms, and doubles support.

**Not in v1:** shot-type classification (clear, drop, smash), live or real-time analysis, multi-camera setups, and native mobile apps.

### Pricing strategy

A ladder from free to club plans lets casual players start without commitment while clubs carry most of the revenue. Prices aim for a 60% gross margin (the share of each sale left after the cost of running the service), the norm for GPU-heavy products. A 20-minute match costs about $0.49 to process and store for 30 days; see Cost estimates.

Plans are sized in video hours, because processing cost scales with video length. Match counts assume 12-minute matches.

| Tier | Price (USD) | For | Video hours/month | Matches/month (12 min) | Includes |
| --- | --- | --- | --- | --- | --- |
| Free | $0 | Curious players | \~0.4 | 2 | 7-day video, watermarked share links |
| Pay per match | \~$1.90/match, or 5 for \~$6.25 | Occasional players | Per match, up to 15 min each | Per match | Full replay, 30-day video, credits never expire |
| Player | \~$16/month or $160/year | Regular players, 1–2 sessions a week | 4 | \~20 | Full stats, progress over time |
| Heavy Player | \~$40/month or $400/year | Players who film most sessions, 3+ a week | 10 | \~50 | Full stats, progress over time |
| Club Small | \~$80/month | Small clubs | 20 | \~100 | Unlimited coaches |
| Club Medium | \~$240/month | Mid-size clubs | 60 | \~300 | Unlimited coaches |
| Club Large | \~$595/month | Academies, large clubs | 150 | \~750 | Unlimited coaches |

- **Clubs pay by video hours, not coaches:** processing cost scales with video length, so coach seats are unlimited. Over the limit, charge about $4 per extra hour or prompt an upgrade; never block uploads mid-season.
- **Sell matches in packs:** Stripe takes 2.9% + $0.30 per payment, which is 19% of a single $1.90 match but under 8% in a 5-pack.
- **One upload, four players:** in doubles, one person pays and all four get the replay, which is the main growth loop.
- **Club perk:** members of a paying club get Player access free or discounted.
- **Sell on the web, not through iOS in-app purchases:** Apple's 15–30% cut would erase the Player tier's margin.
- **Retention:** raw video is deleted after 30 days on base plans (longer archives on higher tiers). With consent in the terms, a curated set of hard-case clips is kept for training, and match JSON (trajectories, pose) is kept forever.
- **Positioning:** competitors charge $4–8/month for 2D stats; pay-per-match undercuts them for casual players, and the 3D replay has to justify $16 for regulars, more than twice what 2D apps charge.

**Rewards and carryover (rough ideas to work through):** the goal is that customers never lose time they paid for and are rewarded for staying and bringing friends. Rewards are paid in video hours: an hour is worth about $4 to the customer but costs about $1.47 to process, and nothing until it is used.

- [ ] **Carryover hours:** unused hours roll over for one month, up to one month's worth. Example: a Player who uses 1 of 4 hours in March has 7 hours in April. The cap stops someone saving 40 hours and using them all at once.
- [ ] **Referral credits:** the referrer earns hours worth a share of what the referred friend pays, for as long as the friend stays. Example: at 10%, a friend on Player ($16) earns the referrer about 0.4 hours a month, about 2 matches.
- [ ] **Points on every bill:** each bill gives points back as hours, like Public Mobile's rewards. Example: at 5%, a Heavy Player ($40) gets about 0.5 hours a month, about 2–3 matches. Rewards loyal customers but doesn't bring in new ones.

## System architecture

The browser uploads video straight to storage, a queued GPU job finds the players, poses and shuttle, a CPU-only job then finds the hits and fits the 3D flights, and only a small JSON file comes back for the 3D viewer.

&#91;embedded content: system architecture · upload to replay\]

The GPU worker is the most expensive part, so it runs only for the GPU work and hands off to the cheaper CPU worker.

## ML pipeline

Every stage uses a permissively licensed model or your own code, so the whole pipeline can be sold without AGPL or research-license limits.

| Stage | Approach | License | Output |
| --- | --- | --- | --- |
| 1. Court calibration | User taps 4+ points where court lines cross (corners or service lines); OpenCV `solvePnP` | Apache 2.0 (OpenCV) | Camera position and angle; 3D-to-pixel projection |
| 2. Player detection | RTMDet + ByteTrack, filtered by feet inside court bounds + 1–2 m | Apache 2.0 / MIT | Stable IDs for 2–4 on-court players |
| 3. Pose | RTMPose at 10–15 fps | Apache 2.0 | 17 keypoints per player per frame |
| 4. Shuttle tracking | TrackNetV3, fine-tuned on your gym footage | MIT | 2D shuttle pixel per frame + confidence |
| 5. Track cleaning | Continuity, jump rejection, size and speed filters | Your code | Background-court shuttles removed |
| 6. Hit detection | Shuttle direction changes near a player's racket wrist | Your code | Shot start and end frames, hitter ID |
| 7. 3D trajectory fit | Gravity + drag simulation, SciPy `least_squares` on 6 unknowns per shot | Your code (clean-room, not MonoTrack's) | 3D path, peak height, speed, landing spot |
| 8. Stats | Court-plane projection of feet and landings | Your code | Heatmaps, footwork trails, rally summaries |

All outputs merge into one match JSON file, typically a few MB, which the Three.js viewer loads.

**v2:** a shot-type classifier (BST-style transformer on pose + trajectory), trained on user-corrected labels.

## Infrastructure and stack

The stack is serverless wherever possible, so you pay almost nothing while traffic is small.

| Layer | Choice | Why |
| --- | --- | --- |
| Frontend | Next.js + React Three Fiber (Three.js) | One codebase for the marketing site, dashboard and 3D viewer |
| Hosting | Vercel | Free to start, zero ops |
| Auth + database | Supabase (Postgres) | Auth, row-level security, clubs/players/matches tables |
| Video storage | Cloudflare R2 | No egress fees; direct browser uploads via presigned URLs |
| Job queue | Supabase queue or Inngest | Upload triggers a processing job, with retries and status |
| GPU processing | RunPod Serverless or Modal, Docker image of the pipeline | Per-second billing, scales to zero |
| CPU processing | RunPod Serverless CPU worker, same Docker image | Hits and 3D fit at CPU prices instead of GPU prices |
| Results | Match JSON in R2, metadata in Postgres | Small, cacheable, shareable by link |
| Payments | Stripe Billing | Club subscriptions, seats, usage caps |
| Monitoring | Sentry + pipeline logs per job | See which videos fail and why |
| Labeling | CVAT or Label Studio, self-hosted | Pre-label with TrackNet, then correct |
| Training | Local RTX 4070, occasional cloud A100 | Free iteration; rent for big runs |

## Build phases and milestones

v1 takes about 6 months part-time, with a go/no-go gate after each phase so you stop early if the idea isn't working.

&#91;embedded content: build phases · 5 phases, 4 gates\]

Phase 0 costs a weekend and decides whether the next five months are worth it.

## Data and labeling plan

Your own gym footage is the moat. It fixes accuracy on amateur video and avoids training a commercial model on broadcast footage you don't own.

1. **Film:** 20–30 sessions across 3–5 gyms, with different lighting, wall colours, camera heights, singles and doubles. Get written consent from every player filmed.
2. **Pre-label:** run stock TrackNetV3 over the footage to get draft shuttle positions.
3. **Correct:** fix draft labels in CVAT. Target about 5,000–10,000 corrected frames for v1, weighted toward failure cases such as background shuttles, white walls and motion blur.
4. **Hold out a test set:** keep 3–5 full sessions from gyms never seen in training. That is your honest accuracy number.
5. **Loop:** after launch, user corrections in the viewer feed back into training data, with consent in the terms of service.

For the 3D fit, also build a synthetic set: simulate thousands of shots, project them through a fake camera, and confirm the optimizer recovers the true 3D path.

## Cost estimates

Measured on the RTX 4070 (BR10, BR11, 2026-11-25), the pipeline takes 3.3× the video's length: a 20-minute video takes about 66 minutes. About 20 minutes of that is GPU work (finding players, poses and the shuttle). The other 45 minutes is the hits and 3D fit step, which uses only the CPU. So each match runs on two machines: a GPU worker for the GPU work, then a CPU-only worker for the hits and 3D fit. Figures below assume 500 videos a month, a 16 GB serverless GPU at $0.58/hr (RunPod A4000/A4500/RTX 4000/RTX 2000 tier, [pricing](https://www.runpod.io/pricing) read 2026-11-26; the pipeline fits in the 4070's 12 GB, and RunPod may hand out a card slower than the 4070, so benchmark one match on the 16 GB and 24 GB tiers) and a CPU worker at about $0.13/hr; confirm both prices before launch.

| Item | Estimate (USD) | Notes |
| --- | --- | --- |
| GPU, 20-min match | \~$0.19 | 20 min at $0.58/hr; \~$0.15 for a 15-min match |
| CPU, 20-min match | \~$0.10 | 45 min of hits and 3D fit at \~$0.13/hr; \~$0.07 for a 15-min match |
| Video storage | \~$0.04/match | \~2.6 GB per 20 min at 1080p 60 fps; R2 at $0.015/GB-month, no download fees |
| Vercel Pro | $20/month | Hosting |
| Supabase Pro | $25/month | Auth + database |
| Sentry | \~$26/month | Error logging |
| Domain, email | \~$10/month |  |
| Stripe | 2.9% + $0.30 per payment |  |
| Labeling tools | $0 | Self-hosted CVAT |
| Training | $0–100/month | Local GPU; occasional cloud runs |

**Cost per match and per video hour**

| | Cost | Price at 60% margin |
| --- | --- | --- |
| 15-min match | $0.41 | \~$1.25 in a 5-pack, \~$1.90 alone |
| 20-min match | $0.49 | \~$1.50 in a 5-pack, \~$2.15 alone |
| Video hour | \~$1.47 | \~$4.00 |

- **Why two machines:** running everything on one GPU machine (as on the local desktop) means paying GPU prices for 45 minutes of CPU-only work. That would raise a 20-minute match to \~$0.84 and a video hour to \~$2.51.
- **Break-even:** fixed bills are about $80/month. Each 20-minute match sold in a 5-pack leaves about $1.07 after its own costs, so about 75 paid matches a month cover the bills. Each free player using both free matches costs about $0.66/month.

At 100 clubs on Club Small with about 30 twenty-minute matches each (10 video hours), revenue is about $8,000/month against roughly $1,350 in costs.

## First 30 days after validation

The first month sets up the two things that are painful to add later, a benchmark and consent, plus a crude end-to-end pipeline.

**Foundations**

- [ ] Register the business and domain; one GitHub repo with `pipeline/` and `web/` folders.
- [ ] Write the license register: TrackNet (MIT), RTMDet and RTMPose (Apache 2.0); no Ultralytics or MonoTrack code.

**Benchmark**

- [ ] Pick 10 clips of 1–2 minutes from 2–3 gyms, covering singles, doubles, both camera positions and hard lighting.
- [ ] Hand-label ground truth: court corners, shuttle pixel per frame, hit frames and hitter, landing spots, player boxes.
- [ ] Write `bench.py`: runs the pipeline on every clip and prints shuttle detection rate, hit precision and recall, landing error in cm, and player ID switches.
- [ ] Save each run's scores with the git commit, so every change is compared against the last.

**Consent and footage**

- [ ] Consent form reviewed by a lawyer, signed by everyone filmed (parent or guardian for under-18s).
- [ ] Sign up 3–5 partner clubs; agree on filming nights.
- [ ] Filming guide v0: tripod 3–4 m, 1080p at 60 fps, behind the baseline or in the corner gap, at least the 2 far corners and both ends of the near long service line visible (all 4 corners is best).

**Pipeline and infrastructure**

- [ ] Crude end-to-end pipeline: calibration, detection, pose, TrackNet, hits, 3D fit, match JSON.
- [ ] Self-host CVAT; pre-label with stock TrackNet; fix the hardest clips first.
- [ ] One Docker image that runs locally and on RunPod Serverless with a test video.
- [ ] Thin web shell: login, upload to R2, job status, Three.js viewer loading match JSON.
- [ ] Send a replay to 2–3 coaches every 2 weeks and record their reactions.

## Dev environment and handoff to Claude Code

GPU and pipeline work runs in WSL2 on the Windows desktop (RTX 4070); web work runs on either machine; GitHub keeps both in sync. Setup takes about an afternoon.

**1. Windows desktop (GPU machine)**

- [ ] Install or update the NVIDIA Windows driver (no separate driver inside Linux).
- [ ] Run `wsl --install` in an admin PowerShell (installs Ubuntu), then restart.
- [ ] Inside Ubuntu: `sudo apt update && sudo apt install -y build-essential git ffmpeg`; install `uv` (Python), `nvm` + Node LTS, and the GitHub CLI `gh`.
- [ ] Confirm the GPU: `nvidia-smi`, then CUDA PyTorch reports `torch.cuda.is_available() == True`.
- [ ] Docker Desktop with the WSL2 backend and GPU support, for testing the RunPod image locally.
- [ ] Install Claude Code inside WSL2.
- [ ] Tailscale, so the MacBook can reach the desktop over SSH from anywhere.

**2. MacBook (web work and remote access)**

- [ ] Node LTS, `uv`, `gh`, Claude Code, Tailscale.
- [ ] VS Code or Cursor with Remote-SSH into the desktop's WSL2 for GPU sessions.

**3. Repo and plan handoff**

- [ ] Create a private GitHub repo `clearshot`; clone into `~/code/clearshot` inside WSL2 (not under `/mnt/c`).
- [ ] Export this doc (doc name → Export → Markdown) and save it as `docs/PLAN.md`.
- [ ] Add `CLAUDE.md` at the repo root (below); Claude Code reads it every session.
- [ ] On day one add `.gitattributes` (`* text=auto eol=lf`), `.gitignore` (`.venv/`, `node_modules/`, `.env`, `*.pt`, `*.pth`, videos, bench outputs) and `.env.example`.
- [ ] Commit lockfiles (`uv.lock`, `pnpm-lock.yaml`); keep weights and clips in R2 with a download script.

```markdown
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
```

**4. First Claude Code sessions, in order**

1. **Scaffold:** “Read CLAUDE.md and docs/PLAN.md. Scaffold pipeline/ (uv project with a CUDA extra), web/ (Next.js + TypeScript), shared/ (draft match JSON schema with generated Python and TypeScript types), bench/, docs/LICENSES.md, .gitattributes, .gitignore and .env.example.”
2. **Phase 0 script:** “Run stock TrackNetV3 and RTMPose on a video from data/; output an annotated video and a JSON of shuttle and pose per frame.” Film 5–10 minutes at your club first.
3. **Physics simulator:** “Simulate shuttle flights with gravity and quadratic drag; export trajectories in the match JSON schema.”
4. **3D viewer:** “In web/, build a React Three Fiber badminton court (13.4 × 6.1 m) that loads match JSON and replays shots with orbit controls and per-shot height and speed.”
5. **Benchmark harness:** “Build bench/bench.py that runs the pipeline on labeled clips and prints the scorecard, saved per git commit.”

After session 2, check Gate 0 in the build phases: if stock tracking is usable on your footage and coaches want a demo, continue.

**Gate 0 passed (Nov 15, 2026):** on the first club video (001-AL, doubles), stock TrackNetV3 found the on-court shuttle roughly 70–78% of the time by eye, and coaches who saw the annotated video and 3D replay are interested. Sessions 1–4 are done; next are the benchmark clips and labels, `bench.py`, and the crude end-to-end pipeline.

## Cool features (later, not core)

Nice to have, not needed for launch. Most need a model that can tell shot types apart (clear, drop, smash, net shot, drive, lift, serve) and record what the player chose to do in each spot.

- [ ] **Shot quality rating.** Score each shot on things we can measure, for example: speed, how steep it comes down, how close it lands to the lines, and how high it crosses the net (lower is usually better for attacking shots). Example: a smash at 250 km/h that lands 30 cm inside the sideline scores higher than one at 180 km/h landing mid-court.
- [ ] **Player rating, like chess Elo.** Elo is a number that goes up when you beat someone and down when you lose, more if the opponent was rated higher than you. Here it could be based on rallies won plus shot quality, so players can compare across clubs and track progress over a season.
- [ ] **Player type and profile.** From many shots, describe how someone plays: attacking or defensive, likes the net or the back, which shots they choose under pressure. List strengths (for example "wins 70% of rallies where they get to smash") and weaknesses (for example "backhand clears from the back corner land short 60% of the time").

## What's missing from planning

The biggest gaps aren't technical. They're customer validation, consent and privacy, and a defined accuracy bar.

**Validation**

- [x] Interview 10 coaches and club owners before building: what they'd pay for and what they use today.
- [x] Run your own footage through 4–5 competitor apps and record where each fails.
- [x] Decide the pricing model: per club, per coach seat, or per match processed.

**Legal and privacy**

- [ ] Consent flow for everyone on camera, including minors in junior programs (parental consent). Canada's PIPEDA applies, plus GDPR if you sell in Europe.
- [ ] Terms of service granting permission to use uploaded video for model training.
- [ ] Data retention policy and a delete-my-data path.
- [ ] Check the licenses of every model and the weights you ship, and keep a credits page.

**Product and technical definitions**

- [ ] Accuracy targets that make v1 shippable, for example: shuttle detected in 90%+ of in-play frames, landing spot within 30 cm.
- [ ] Filming guide for users: camera height, position, resolution, frame rate (60 fps recommended for the shuttle).
- [ ] Failure UX: what users see when a video can't be processed, and a manual correction tool.
- [ ] Processing time promise, for example results within 30 minutes of upload.
- [ ] Large-upload handling: resumable uploads for 2–5 GB phone videos on gym Wi-Fi.
- [ ] Trim on upload: the user marks the first serve and the end of the last point, and only that stretch is processed. It cuts fake hits from warm-ups, the camera being aimed elsewhere, and post-match handshakes. Tested on 5 training matches: it removes 15 of 142 fake hits. One match whose camera was aimed at another court for the first 1:53 would have had 43 more without a cut.
- [ ] Doubles handling: when 4 players overlap, how player IDs stay stable.
- [ ] Camera moved during the video: the court points are clicked once and assumed to hold for the whole video. If the camera is still being adjusted at the start (seen in a training match: set only ~30 s in) or gets bumped later, every position worked out from them is wrong for that stretch. Options: the user marks when the camera is set, or the code notices the picture shifting and skips or re-asks for court points.

**Business operations**

- [ ] Distribution plan: club partnerships, Badminton Canada and provincial associations, coach referrals.
- [ ] Support and onboarding: who helps a club set up its first camera.
- [ ] Analytics on which features coaches actually open.

## Open decisions

| Decision | Options | Leaning |
| --- | --- | --- |
| First customer | Coaches and clubs vs individual players | Clubs: higher price, less competition |
| Singles or doubles first | Singles is easier; doubles is where club players play | Singles for the prototype, doubles before launch |
| Upload source | Web upload only vs a native recording app | Web upload; phones already record well |
| GPU provider | RunPod Serverless vs Modal | Benchmark both with one real match |
| Ultralytics license | Pay vs avoid | Avoid; RTMDet + RTMPose cover it |
| Market | Canada first vs global | Start local (Toronto clubs) to film and sell in person |
| Pose and detector weights for launch | Ship current RTMPose/YOLOX weights (trained partly on research-only datasets) vs COCO-only weights vs retrain on own labelled footage from a clean backbone | Phase 0 uses current weights. Ask the lawyer now, with the consent-form review. Decide before bulk labelling: if not cleared, label 17 keypoints on players while labelling the benchmark and training clips, so the same work trains our own pose model. Hard deadline: before launch (see docs/LICENSES.md) |
