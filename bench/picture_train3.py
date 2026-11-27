"""Train the picture model v3 on the racket-arm close-ups of bench/picture_cut3.py, then score
it on the bench clips (never trained on).

    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_train3.py            # train + score
    PYTHONPATH=pipeline/src pipeline/.venv/bin/python bench/picture_train3.py --load     # score only

Input per moment: for each of the 2 players on that side, 19 close-ups of their racket arm
(-0.3..+0.3 s, 30 a second). Each frame goes in with its two neighbours (9 colour channels), so
the model sees movement. A ResNet-18 (ImageNet start, BSD-3; its first layer widened to 9
channels) per frame, then a small network over time, gives per player per frame the chance
that THIS player's racket touches the shuttle in that frame.

What it should say:
  - per player: a soft bump (peak 1, ~1 frame either side) at each labelled hit by that player
    (hitter from the clicks); moments with a hit of unknown hitter teach only the next line
  - per moment: whether any hit is in it (the highest score over players and frames)

Scored on the bench (real flagged moments only):
  - hit moments kept against no-hit moments kept, against the hit detector's score
  - contact frame: highest frame vs labelled frame
  - which partner: the player with the higher score at the hit vs the clicked hitter
  - labelled hits found within 0.1 s at a cutoff, picture vs detector (>= 0.4), and of the
    hits the detector misses, how many the picture finds
Saves weights/picture3.pt.
"""

from __future__ import annotations

import argparse
import pickle
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
PICS = ROOT / "train" / "outputs" / "pictures3"
BENCH_CLIPS = ["001", "002", "003", "004", "006", "007", "008", "009"]
SIDE = 160
MEAN = torch.tensor([0.485, 0.456, 0.406] * 3).view(1, 9, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225] * 3).view(1, 9, 1, 1)


def bump(frames: list[int], hits: list[int], fps: float) -> np.ndarray:
    fr = np.array(frames, float)
    y = np.zeros(len(fr), np.float32)
    step = max(fr[1] - fr[0], 1.0)
    for h in hits:
        y = np.maximum(y, np.exp(-0.5 * ((fr - h) / step) ** 2))
    return y


def load(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        p = PICS / f"{n}.pkl"
        if not p.exists():
            print(f"  {n}: no pictures, skipped", flush=True)
            continue
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        fps = d["info"]["fps"]
        for m in d["moments"]:
            if m["unsure_hits"]:
                continue
            m["match"], m["fps"] = n, fps
            m["y_any"] = bump(m["frames"], m["hits"], fps)
            known = all(w is not None for w in m["hitter"])
            m["y_pl"] = np.stack([bump(m["frames"], [h for h, w in zip(m["hits"], m["hitter"]) if w == s], fps)
                                  for s in range(2)])  # fmt: skip
            m["pl_known"] = known
            m["present"] = np.array([any(n_ for _, n_ in pl) for pl in m["jpg_at"]] + [False] * (2 - len(m["jpg_at"])))
            out.append(m)
    return out


class Moments(torch.utils.data.Dataset):
    def __init__(self, ms: list[dict], train: bool):
        self.ms, self.train, self.bins = ms, train, {}

    def __len__(self) -> int:
        return len(self.ms)

    def frames(self, m: dict) -> np.ndarray:
        b = self.bins.get(m["match"])
        if b is None:
            b = self.bins[m["match"]] = np.memmap(PICS / f"{m['match']}.bin", np.uint8, "r")
        T = len(m["frames"])
        out = np.zeros((2, T, SIDE, SIDE, 3), np.uint8)
        for s, pl in enumerate(m["jpg_at"][:2]):
            for t, (o, n) in enumerate(pl):
                if n:
                    out[s, t] = cv2.imdecode(np.frombuffer(bytes(b[o : o + n]), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        return out

    def __getitem__(self, i: int):
        m = self.ms[i]
        x = self.frames(m)
        y_pl, y_any = m["y_pl"].copy(), m["y_any"].copy()
        present = m["present"].copy()
        if self.train:
            if random.random() < 0.5:
                x = x[:, :, :, ::-1]
            if random.random() < 0.5:  # players in either order
                x, y_pl, present = x[::-1], y_pl[::-1], present[::-1]
            x = np.clip(x.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-15, 15), 0, 255).astype(np.uint8)
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y_pl)),
                torch.from_numpy(y_any), torch.tensor(m["pl_known"]), torch.from_numpy(np.ascontiguousarray(present)))  # fmt: skip


class PictureNet3(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        import torchvision

        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        c = r.conv1
        r.conv1 = nn.Conv2d(9, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            r.conv1.weight.copy_(c.weight.repeat(1, 3, 1, 1) / 3)  # 3 frames, ImageNet start
        r.fc = nn.Identity()
        self.frame = r
        self.time = nn.Sequential(
            nn.Conv1d(512, 128, 3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 1, 3, padding=1),
        )  # fmt: skip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x 2 x T x H x W x 3 uint8 -> B x 2 x T logits (per player, per frame)."""
        b, p, t = x.shape[:3]
        z = x.permute(0, 1, 2, 5, 3, 4).float().div(255)  # B 2 T 3 H W
        prev = torch.cat([z[:, :, :1], z[:, :, :-1]], 2)
        nxt = torch.cat([z[:, :, 1:], z[:, :, -1:]], 2)
        z = torch.cat([prev, z, nxt], 3).flatten(0, 2)  # (B 2 T) 9 H W
        z = (z - MEAN.to(z.device)) / STD.to(z.device)
        f = self.frame(z).view(b * p, t, -1).transpose(1, 2)
        return self.time(f).view(b, p, t)


def losses(logit, y_pl, y_any, known, present):
    neg = torch.finfo(logit.dtype).min / 2
    lg = torch.where(present[:, :, None], logit, torch.full_like(logit, neg))
    w = (known[:, None, None] & present[:, :, None]).float()
    pl = F.binary_cross_entropy_with_logits(logit, y_pl, weight=w * (1 + 9 * y_pl), reduction="sum") / w.sum().clamp(min=1)
    has = (y_any.max(1).values > 0.5).float()
    top = lg.flatten(1).max(1).values
    mom = F.binary_cross_entropy_with_logits(top, has)
    return pl + mom


def predict(net, ms: list[dict], device: str, bs: int = 8) -> list[np.ndarray]:
    net.eval()
    dl = torch.utils.data.DataLoader(Moments(ms, False), bs, shuffle=False, num_workers=6)
    out = []
    with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
        for x, _, _, _, present in dl:
            p = torch.sigmoid(net(x.to(device)).float()).cpu().numpy()
            p[~present.numpy()] = 0
            out += list(p)
    return out


def score(ms: list[dict], probs: list[np.ndarray]) -> None:
    real = [(m, p) for m, p in zip(ms, probs) if m["source"] in ("flag", "label")]
    pos = [(m, p) for m, p in real if m["hits"]]
    neg = [(m, p) for m, p in real if not m["hits"]]
    print(f"\nbench: {len(real)} real moments ({len(pos)} with a hit, {len(neg)} without)")
    pic = lambda p: float(p.max())
    for k in (5, 10, 20):
        for name, f in (("picture", lambda m, p: pic(p)), ("detector", lambda m, p: m["score"])):
            cut = sorted((f(m, p) for m, p in neg), reverse=True)[k - 1] if len(neg) >= k else 0
            kept = sum(f(m, p) > cut for m, p in pos)
            print(f"  keeping {k} no-hit moments: {name} keeps {kept} of {len(pos)} hit moments")
    near = within1 = 0
    for m, p in pos:
        t = int(np.unravel_index(p.argmax(), p.shape)[1])
        d = min(abs(m["frames"][t] - h) for h in m["hits"])
        near += d <= round(0.1 * m["fps"])
        within1 += d <= max(1, round(m["fps"] / 30))
    print(f"  contact frame (highest frame vs label): within 1 frame-step {within1}/{len(pos)}, within 0.1 s {near}/{len(pos)}")
    right = n = 0
    for m, p in pos:
        if len(m["hits"]) != 1 or m["hitter"][0] is None or not m["present"].all():
            continue
        t = int(np.argmin(np.abs(np.array(m["frames"]) - m["hits"][0])))
        a, b = max(0, t - 2), t + 3
        pick = int(p[1, a:b].max() > p[0, a:b].max())
        right += pick == m["hitter"][0]
        n += 1
    print(f"  which partner (higher score at the hit = the clicked hitter): {right}/{n}")
    # labelled hits found within 0.1 s
    by_clip: dict[str, list] = {}
    for m, p in real:
        by_clip.setdefault(m["match"], []).append((m, p))
    hits = {(m["match"], h, m["fps"]) for m, p in real for h in m["hits"]}
    for cut in (0.3, 0.5, 0.7):
        got_p = got_d = only_p = 0
        for clip, h, fps in hits:
            tol = round(0.1 * fps)
            dp = dd = False
            for m, p in by_clip[clip]:
                if p.max() >= cut:
                    t = int(np.unravel_index(p.argmax(), p.shape)[1])
                    dp |= abs(m["frames"][t] - h) <= tol
                dd |= m["source"] == "flag" and m["score"] >= 0.4 and abs(m["frame"] - h) <= tol
            got_p += dp
            got_d += dd
            only_p += dp and not dd
        fake = sum(p.max() >= cut for m, p in neg)
        print(f"  cutoff {cut}: labelled hits found within 0.1 s: picture {got_p}, detector {got_d} of {len(hits)}; "
              f"found by the picture but missed by the detector {only_p}; no-hit moments kept {fake}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--save", type=Path, default=ROOT / "weights" / "picture3.pt")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0)
    torch.manual_seed(0)
    net = PictureNet3(not args.load).to(device)
    if args.load:
        net.load_state_dict(torch.load(args.save, map_location=device))
    else:
        train = load([f"BR{i:02d}" for i in range(1, 14)])
        print(f"train: {len(train)} moments, {sum(bool(m['hits']) for m in train)} with a hit", flush=True)
        dl = torch.utils.data.DataLoader(Moments(train, True), args.bs, shuffle=True, num_workers=8,
                                         drop_last=True, persistent_workers=True)  # fmt: skip
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps)
        scaler = torch.amp.GradScaler(enabled=device == "cuda")
        step, t0 = 0, time.time()
        net.train()
        while step < args.steps:
            for x, y_pl, y_any, known, present in dl:
                with torch.autocast(device, enabled=device == "cuda"):
                    logit = net(x.to(device))
                loss = losses(logit.float(), y_pl.to(device), y_any.to(device), known.to(device), present.to(device))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                step += 1
                if step % 200 == 0:
                    print(f"step {step} loss {loss.item():.4f} ({time.time() - t0:.0f} s)", flush=True)
                if step >= args.steps:
                    break
        args.save.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), args.save)
        print(f"saved {args.save}", flush=True)
    bench = load(BENCH_CLIPS)
    score(bench, predict(net, bench, device))


if __name__ == "__main__":
    main()
