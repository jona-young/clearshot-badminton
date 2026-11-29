"""The look model: turns a picture of a player into a fingerprint (FP_DIM numbers).

Pictures of the same person give fingerprints that point the same way; different people's
point apart. Trained on our own videos without labels (bench/look_model.py): inside a rally
the players are followed by position, so two pictures of one number in one rally are the same
person, and pictures of two numbers in one rally are different people.

A small network built from scratch (no outside weights): 4 blocks of convolutions, each
halving the picture, then an average over the picture.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

FP_DIM = 64
MARGIN = 0.3  # a picture must be this much closer to its own player than to any other
PER_PLAYER = 8  # pictures of each player per group in a training step


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class LookNet(nn.Module):
    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.width = width
        self.body = nn.Sequential(
            _block(3, width), _block(width, 2 * width), _block(2 * width, 4 * width),
            _block(4 * width, 4 * width),
        )  # fmt: skip
        self.head = nn.Linear(4 * width, FP_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: batch x 3 x H x W, values 0..1 -> batch x FP_DIM, length 1."""
        f = self.body(x).mean(dim=(2, 3))
        return nn.functional.normalize(self.head(f), dim=1)

    @torch.no_grad()
    def fingerprints(self, crops_bgr: np.ndarray, device: str = "cpu", batch: int = 512):
        """N x H x W x 3 uint8 (BGR) -> N x FP_DIM."""
        self.eval()
        out = []
        for s in range(0, len(crops_bgr), batch):
            x = to_tensor(crops_bgr[s : s + batch], device)
            out.append(self(x).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, FP_DIM), np.float32)

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"width": self.width, "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> LookNet:
        ck = torch.load(path, map_location=device, weights_only=True)
        net = cls(ck["width"])
        net.load_state_dict(ck["state"])
        return net.to(device)


def to_tensor(crops_bgr: np.ndarray, device: str) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(crops_bgr[..., ::-1])).to(device)
    return x.permute(0, 3, 1, 2).float() / 255.0


def augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Mirror half the pictures, change brightness a little, shift by a few pixels."""
    n = len(x)
    flip = torch.from_numpy(rng.random(n) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = x * torch.from_numpy(rng.uniform(0.8, 1.2, (n, 1, 1, 1))).float().to(x.device)
    pad = 4
    xp = nn.functional.pad(x, (pad, pad, pad, pad), mode="replicate")
    dy, dx = rng.integers(0, 2 * pad + 1, 2)
    return xp[:, :, dy : dy + x.shape[2], dx : dx + x.shape[3]].clamp(0, 1)


FAR_SHARE = 0.5  # share of training pictures made to look far away (far_look)
FAR_SCALE = (0.3, 0.6)  # shrunk to this share of their size, then blown back up
FAR_CONTRAST = (0.7, 1.0)  # colours pulled this far towards the picture's average


def far_look(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Make FAR_SHARE of the pictures look far away: shrink and blow back up (blurry), duller
    colours. The camera sees near players' backs and far players' fronts, and small details
    such as a print on a shirt's back differ between the two; a model trained on blurred copies
    leans on what both ends show (shirt colour, shorts or skirt, legs, hair). Example: BR12,
    game-2 pictures matched to their own player's game-1 pictures 20% -> 54-60%."""
    n, _, h, w = x.shape
    pick = torch.from_numpy(rng.random(n) < FAR_SHARE).to(x.device)
    s = float(rng.uniform(*FAR_SCALE))
    small = nn.functional.interpolate(x, size=(max(8, int(h * s)), max(4, int(w * s))), mode="area")
    y = nn.functional.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    m = y.mean((1, 2, 3), keepdim=True)
    y = m + (y - m) * float(rng.uniform(*FAR_CONTRAST))
    return torch.where(pick[:, None, None, None], y.clamp(0, 1), x)


def train_step(
    net: LookNet, opt, crops: np.ndarray, picks: list, rng, device: str, far: bool = False
) -> float:
    """One step on some groups. A group is a list with one array of picture indices per
    player; inside a group they are different people (e.g. the 4 numbers of one rally, or the
    named players of one match). Each picture's fingerprint is pulled towards the furthest
    picture of its own player and away from the nearest picture of another player in its
    group, by at least MARGIN. far: also make some pictures look far away (far_look)."""
    idx, grp, num = [], [], []
    for gi, g in enumerate(picks):
        for k, ix in enumerate(g):
            idx += list(rng.choice(ix, PER_PLAYER, replace=len(ix) < PER_PLAYER))
            grp += [gi] * PER_PLAYER
            num += [k] * PER_PLAYER
    net.train()
    x = augment(to_tensor(crops[np.array(idx)], device), rng)
    f = net(far_look(x, rng) if far else x)
    grp_t = torch.tensor(grp, device=device)
    num_t = torch.tensor(num, device=device)
    d = torch.cdist(f, f)
    same_group = grp_t[:, None] == grp_t[None]
    same = same_group & (num_t[:, None] == num_t[None])
    other = same_group & ~same
    pos = torch.where(same, d, torch.zeros_like(d)).max(1).values
    neg = torch.where(other, d, torch.full_like(d, 9.0)).min(1).values
    loss = torch.relu(MARGIN + pos - neg).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.item())


# ---- learning one match's players -------------------------------------------------------


def rally_fingerprints(fp: np.ndarray, meta: np.ndarray, n_rallies: int) -> list[dict]:
    """Per rally: each player number's average fingerprint (length 1), or None if no pictures.
    meta rows: rally index, player number, frame (bench/look_crops.py)."""
    out = []
    for r in range(n_rallies):
        d = {}
        for k in range(1, 5):
            m = (meta[:, 0] == r) & (meta[:, 1] == k)
            v = fp[m].mean(0) if m.any() else None
            d[k] = None if v is None else v / max(float(np.linalg.norm(v)), 1e-6)
        out.append(d)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """0 = fingerprints point the same way, up to 2 = opposite."""
    return float(1.0 - np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9))


def rally_margins(per_rally: list[dict], pairings: list[dict]) -> np.ndarray:
    """How sure each rally's pairing is: for its least sure player, how much closer their
    look is to the name they got than to the next closest name (names' looks are averaged over
    the whole match). The first rally gives the names, so it counts as sure."""
    acc: dict[int, list] = {}
    for looks, pair in zip(per_rally, pairings, strict=True):
        for k, v in looks.items():
            if v is not None:
                acc.setdefault(pair.get(k, k), []).append(v)
    names = {
        g: np.mean(v, axis=0) / max(np.linalg.norm(np.mean(v, axis=0)), 1e-6)
        for g, v in acc.items()
    }
    out = np.full(len(per_rally), np.inf)
    for r, (looks, pair) in enumerate(zip(per_rally, pairings, strict=True)):
        if r == 0:
            continue
        m = np.inf
        for k, v in looks.items():
            if v is None or pair.get(k, k) not in names:
                continue
            own = cosine(v, names[pair.get(k, k)])
            others = [cosine(v, u) for g, u in names.items() if g != pair.get(k, k)]
            if others:
                m = min(m, min(others) - own)
        out[r] = m
    return out


def learn_match(
    net: LookNet,
    crops: np.ndarray,
    meta: np.ndarray,
    n_rallies: int,
    device: str = "cpu",
    sides: list[dict] | None = None,
    keep: tuple[float, ...] = (0.5, 0.75, 1.0),
    steps: int = 300,
    lr: float = 3e-4,
    seed: int = 0,
) -> tuple[LookNet, list[dict]]:
    """Learn this match's players, starting from a trained look model, with no labels.

    Each round: link the rallies by fingerprint (clearshot.follow.link_rallies), keep the
    share `keep[round]` of rallies whose pairing is surest, and train on them: one player's
    pictures across those rallies are one person, and the 4 numbers inside any rally are 4
    people. Later rounds trust more of the match. Returns the model that learned the match
    and the final pairing per rally ({number: name}, as link_rallies). sides (per rally, each
    number on the near side or not) lets the linking keep partners together."""
    import copy

    from clearshot.follow import link_rallies

    net = copy.deepcopy(net)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rally_groups = []
    for r in range(n_rallies):
        g = [np.flatnonzero((meta[:, 0] == r) & (meta[:, 1] == k)) for k in range(1, 5)]
        g = [ix for ix in g if len(ix) >= 4]
        if len(g) >= 2:
            rally_groups.append(g)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
    for share in keep:
        per_rally = rally_fingerprints(net.fingerprints(crops, device), meta, n_rallies)
        pairings = link_rallies(per_rally, cosine, sides)
        margins = rally_margins(per_rally, pairings)
        cut = (
            np.quantile(margins[np.isfinite(margins)], 1 - share)
            if np.isfinite(margins).any()
            else 0
        )
        sure = {r for r in range(n_rallies) if margins[r] >= cut}
        players: dict[int, list[int]] = {}
        for c, (r, k, _) in enumerate(meta):
            if r in sure:
                players.setdefault(pairings[r].get(k, k), []).append(c)
        named = [np.array(v) for v in players.values() if len(v) >= 4]
        for _ in range(steps):
            picks = []
            if rally_groups:
                picks += [
                    rally_groups[g]
                    for g in rng.choice(len(rally_groups), min(4, len(rally_groups)), replace=False)
                ]
            if len(named) >= 2:
                picks.append(named)
            if picks:
                train_step(net, opt, crops, picks, rng, device)
    per_rally = rally_fingerprints(net.fingerprints(crops, device), meta, n_rallies)
    return net, link_rallies(per_rally, cosine, sides)
