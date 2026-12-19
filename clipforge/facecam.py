"""NO_FACECAM flag: is the facecam box really showing the camera?

One frame every 2 s of the facecam crop is compared with a reference crop
(assets/facecam_ref.png) over the top third, the static room behind the head.
Title screens, text and flat colour don't correlate with it.
Measured on 16 clips: camera frames >= 0.63, non-camera screens <= 0.06.
Re-make the reference after moving the facecam box or if the room changes.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .util import ROOT, ffmpeg_path, load_config

MIN_MATCH = 0.35     # per-frame correlation below this = not the camera
FLAG_SHARE = 0.10    # flag the clip when at least this share of frames fails


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom else 0.0


def missing_share(frames: np.ndarray, ref: np.ndarray) -> float:
    """Share of grayscale frames (n, h, w) whose top third doesn't match ref."""
    top = ref.shape[0] // 3
    bad = [_correlation(f[:top], ref[:top]) < MIN_MATCH for f in frames.astype(np.float32)]
    return sum(bad) / len(bad) if bad else 0.0


def check_no_facecam(vod_path: Path, start: float, end: float, cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    preset = cfg["layout"]["presets"][cfg["layout"].get("preset", "default")]
    ref_file = ROOT / preset.get("facecam_ref", "assets/facecam_ref.png")
    if not ref_file.exists():
        print(f"[facecam] no reference image {ref_file}; NO_FACECAM not checked")
        return False
    ref = np.asarray(Image.open(ref_file).convert("L"), dtype=np.float32)
    h, w = ref.shape
    box = preset["facecam"]
    r = subprocess.run(
        [ffmpeg_path(cfg), "-v", "error", "-ss", str(start), "-t", str(end - start),
         "-i", str(vod_path),
         "-vf", f"fps=0.5,crop={box['w']}:{box['h']}:{box['x']}:{box['y']},scale={w}:{h},format=gray",
         "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    )
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w)
    return missing_share(frames, ref) >= FLAG_SHARE
