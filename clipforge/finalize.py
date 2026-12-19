"""Final audio step: normalize each delivered clip to -14 LUFS with true peak <= -1 dBTP.

Runs on the finished clip_XX.mp4 files. The untouched render is kept in
output/<vod_id>/raw/ so finalizing is repeatable (always starts from raw).
Video is stream-copied; only audio is re-encoded.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .hookfit import ffmpeg_bin
from .util import ROOT

TARGET_I = -14.0
TOL_I = 1.0
MAX_TP = -1.0
AUDIO_ARGS = ["-c:a", "aac", "-b:a", "256k", "-ar", "48000"]


def measure(path: Path) -> tuple[float, float]:
    """Integrated loudness (LUFS) and true peak (dBTP) of a file's audio."""
    r = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-nostats", "-i", str(path),
         "-af", "loudnorm=I=-14:TP=-1:print_format=json", "-f", "null", "-"],
        capture_output=True, text=True, timeout=300,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
    if not m:
        raise RuntimeError(f"could not measure loudness of {path.name}: {r.stderr[-300:]}")
    d = json.loads(m.group(0))
    return float(d["input_i"]), float(d["input_tp"])


def _apply(raw: Path, out: Path, gain_db: float, limit_db: float) -> None:
    # 4x oversampling around the limiter catches inter-sample peaks (true peak).
    limit = 10 ** (limit_db / 20)
    af = (f"volume={gain_db:.2f}dB,aresample=192000,"
          f"alimiter=limit={limit:.4f}:attack=2:release=50:level=disabled,aresample=48000")
    r = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(raw),
         "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-af", af, *AUDIO_ARGS,
         "-movflags", "+faststart", "-y", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    if r.returncode != 0:
        raise RuntimeError(f"finalize failed for {raw.name}: {r.stderr[-300:]}")


def _replace(src: Path, dst: Path, tries: int = 20) -> None:
    """Swap in the new file; a video player or scanner may hold dst briefly."""
    for n in range(tries):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if n == tries - 1:
                raise PermissionError(f"{dst} is open in another program; close it and run again")
            time.sleep(3)


def finalize_clip(clip: Path) -> tuple[float, float]:
    """Normalize one clip in place (raw copy kept). Returns final (I, TP)."""
    raw_dir = clip.parent / "raw"
    raw_dir.mkdir(exist_ok=True)
    raw = raw_dir / clip.name
    stamp = raw_dir / f"{clip.stem}.finalized.json"
    sig = lambda p: [p.stat().st_size, int(p.stat().st_mtime)]
    already_final = stamp.exists() and json.loads(stamp.read_text()) == sig(clip)
    if not (raw.exists() and already_final):
        shutil.copy2(clip, raw)          # fresh render -> becomes the raw source

    raw_i, _ = measure(raw)
    gain = TARGET_I - raw_i
    limit_db = -2.0
    tmp = clip.with_suffix(".tmp.mp4")
    for _ in range(12):  # very quiet sources need more than 6 passes
        _apply(raw, tmp, gain, limit_db)
        i, tp = measure(tmp)
        if abs(i - TARGET_I) <= TOL_I and tp <= MAX_TP:
            break
        if tp > MAX_TP:
            limit_db -= 0.5              # more peak headroom
        if i < TARGET_I - TOL_I:
            gain += (TARGET_I - i)       # limiting ate loudness: push gain back up
        elif i > TARGET_I + TOL_I:
            gain -= (i - TARGET_I)
    _replace(tmp, clip)
    stamp.write_text(json.dumps(sig(clip)))  # lets re-runs tell "finalized" from "new render"
    return i, tp


def run(vod_id: str) -> int:
    outdir = ROOT / "output" / vod_id
    clips = sorted(outdir.glob("clip_[0-9][0-9].mp4"))
    if not clips:
        print(f"[finalize] no clips in {outdir}")
        return 1
    ok = True
    print(f"{'clip':<10}{'I (LUFS)':>10}{'TP (dBTP)':>11}  status")
    for c in clips:
        i, tp = finalize_clip(c)
        good = abs(i - TARGET_I) <= TOL_I and tp <= MAX_TP
        ok &= good
        print(f"{c.stem:<10}{i:>10.2f}{tp:>11.2f}  {'PASS' if good else 'FAIL'}")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge finalize")
    p.add_argument("vod_id")
    return run(p.parse_args(argv).vod_id)


if __name__ == "__main__":
    sys.exit(main())
