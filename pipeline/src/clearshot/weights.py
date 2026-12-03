"""Model weights: download, verify, unpack into the weights dir (gitignored).

Weights never go in git. Today they come from the upstream hosts below; later they move to the
R2 weights bucket and only `url` changes. Every entry has a row in docs/LICENSES.md.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class WeightArchive:
    name: str
    url: str
    sha256: str
    # archive member suffix -> file name inside weights/<name>/
    members: dict[str, str]


ARCHIVES: dict[str, WeightArchive] = {
    a.name: a
    for a in [
        WeightArchive(
            name="tracknetv3",
            # Google Drive link from the TrackNetV3 README (MIT, covers the checkpoints).
            url="https://drive.usercontent.google.com/download?id=1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA&export=download&confirm=t",
            sha256="8de68d34ea2457e368e22947f1309143d60a6a7f9ddccd31cd526d4c4571bcc4",
            members={
                "ckpts/TrackNet_best.pt": "TrackNet_best.pt",
                "ckpts/InpaintNet_best.pt": "InpaintNet_best.pt",
            },
        ),
        WeightArchive(
            name="yolox_m_humanart",
            url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
            sha256="a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde",
            members={"end2end.onnx": "model.onnx"},
        ),
        WeightArchive(
            name="rtmpose_m_body7",
            url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
            sha256="f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741",
            members={"end2end.onnx": "model.onnx"},
        ),
        WeightArchive(
            # 26 body points (body7 + toes, heels): the shot type model reads the toes.
            name="rtmpose_m_halpe26",
            url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip",
            sha256="55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
            members={"end2end.onnx": "model.onnx"},
        ),
    ]
}


def weights_dir() -> Path:
    env = os.environ.get("CLEARSHOT_WEIGHTS_DIR")
    if env:
        p = Path(env)
        return p if p.is_absolute() else REPO_ROOT / p
    return REPO_ROOT / "weights"


def weight_path(archive: str, file: str) -> Path:
    path = weights_dir() / archive / file
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `clearshot weights`")
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(names: list[str] | None = None, force: bool = False) -> None:
    root = weights_dir()
    dl = root / "_dl"
    dl.mkdir(parents=True, exist_ok=True)
    for name in names or list(ARCHIVES):
        a = ARCHIVES[name]
        out = root / a.name
        if not force and all((out / f).exists() for f in a.members.values()):
            print(f"{a.name}: present")
            continue
        zpath = dl / f"{a.name}.zip"
        if force or not zpath.exists() or _sha256(zpath) != a.sha256:
            print(f"{a.name}: downloading {a.url}")
            tmp = zpath.with_suffix(".part")
            with urllib.request.urlopen(a.url) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(zpath)
        digest = _sha256(zpath)
        if digest != a.sha256:
            raise RuntimeError(f"{a.name}: sha256 mismatch ({digest}), refusing to unpack")
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            for suffix, target in a.members.items():
                matches = [n for n in zf.namelist() if n.endswith(suffix)]
                if len(matches) != 1:
                    raise RuntimeError(f"{a.name}: expected one member ending {suffix}")
                (out / target).write_bytes(zf.read(matches[0]))
        print(f"{a.name}: ok -> {out}")
