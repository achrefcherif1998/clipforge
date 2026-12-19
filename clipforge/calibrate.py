"""M1 calibration: extract 3 frames (start/middle/end) from vod.mp4 as PNGs
with a labeled 100-px grid overlay, saved into data/<vod_id>/calib/.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .util import load_config, setup_logging, ROOT, ffprobe_path, ffmpeg_path


def _duration(vod_path: Path, cfg: dict) -> float:
    ffprobe = ffprobe_path(cfg)
    r = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(vod_path),
        ],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()}")
    return float(r.stdout.strip())


def _extract_raw_frame(vod_path: Path, tmp_png: Path, at_s: float, cfg: dict) -> None:
    ffmpeg = ffmpeg_path(cfg)
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", str(at_s),
        "-i", str(vod_path),
        "-frames:v", "1",
        "-y", str(tmp_png),
    ]
    subprocess.run(cmd, check=True)


def _add_grid_and_label(tmp_png: Path, out_png: Path, at_s: float) -> None:
    img = Image.open(tmp_png).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    grid_color = (255, 255, 255, 160)  # semi-transparent white

    # vertical lines every 100 px
    for x in range(0, w, 100):
        draw.line([(x, 0), (x, h)], fill=grid_color, width=2)
    # horizontal lines every 100 px
    for y in range(0, h, 100):
        draw.line([(0, y), (w, y)], fill=grid_color, width=2)

    # axis labels every 100 px (top and left)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    label = f"{out_png.stem} t={at_s:.1f}s   {w}x{h}"
    # label background
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.rectangle([4, 4, 8 + tw, 8 + th], fill=(0, 0, 0, 180))
    draw.text((8, 6), label, font=font, fill=(255, 255, 0))

    img.save(out_png, "PNG")


def run(vod_id: str) -> int:
    cfg = load_config()
    logger = setup_logging("calibrate")

    vdir = ROOT / "data" / vod_id
    vod_path = vdir / "vod.mp4"
    if not vod_path.exists():
        print(f"[calibrate] ERROR: {vod_path} not found. Run fetch first.")
        return 1

    calib_dir = vdir / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    dur = _duration(vod_path, cfg)
    times = [0.0, dur / 2, max(0.0, dur - 1.0)]
    labels = ["start", "middle", "end"]

    print(f"[calibrate] vod duration {dur:.1f}s; writing 3 frames to {calib_dir}")
    logger.info("vod duration %.1fs", dur)

    import tempfile
    for t, label in zip(times, labels):
        tmp_png = Path(tempfile.mktemp(suffix=".png"))
        try:
            _extract_raw_frame(vod_path, tmp_png, t, cfg)
            out_png = calib_dir / f"{label}.png"
            _add_grid_and_label(tmp_png, out_png, t)
            print(
                f"[calibrate]   {label}.png @ {t:.1f}s -> {out_png} "
                f"({out_png.stat().st_size / 1e3:.0f} KB)"
            )
            logger.info("%s frame @ %.1fs -> %s", label, t, out_png)
        finally:
            tmp_png.unlink(missing_ok=True)

    print("[calibrate] done. Review the PNGs and set facecam/gameplay boxes in config.yaml.")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="clipforge calibrate", description="M1 calibration frames")
    p.add_argument("vod_id", help="VOD id to calibrate")
    args = p.parse_args(argv)
    return run(args.vod_id)
