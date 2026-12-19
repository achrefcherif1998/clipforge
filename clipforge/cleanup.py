"""`clipforge cleanup <id> [--yes]`: list the large source files of a VOD and,
only with --yes, move them to trash/<id>/. Nothing is deleted; empty trash/ by
hand to free the space. Never run by the pipeline.
"""
from __future__ import annotations

import argparse
import sys

from .util import ROOT

NAMES = ("vod.mp4", "audio16k.wav")


def cleanup(vod_id: str, yes: bool = False) -> int:
    vdir = ROOT / "data" / vod_id
    if not vod_id.isdigit() or not vdir.is_dir():
        print(f"[cleanup] no data for VOD {vod_id!r}")
        return 1
    files = [vdir / n for n in NAMES if (vdir / n).is_file()]
    if not files:
        print(f"[cleanup] nothing to remove in {vdir}")
        return 0
    for f in files:
        print(f"  {f}  {f.stat().st_size / 1e9:.2f} GB")
    total = sum(f.stat().st_size for f in files) / 1e9
    if not yes:
        print(f"[cleanup] {total:.2f} GB. Nothing moved; add --yes to move these to trash\\{vod_id}\\")
        return 0
    dest = ROOT / "trash" / vod_id
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        target, n = dest / f.name, 1
        while target.exists():
            n += 1
            target = dest / f"{f.stem}_{n}{f.suffix}"
        f.rename(target)
        print(f"  moved -> {target}")
    print(f"[cleanup] moved {total:.2f} GB to {dest}. The space is freed once you delete that folder.")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge cleanup")
    p.add_argument("vod_id")
    p.add_argument("--yes", action="store_true", help="actually move the files")
    a = p.parse_args(argv)
    return cleanup(a.vod_id, a.yes)


if __name__ == "__main__":
    sys.exit(main())
