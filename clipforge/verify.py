"""Verify the delivered clips. Exits non-zero if anything fails.

Checks, per output/<vod_id>/clip_XX.mp4:
  1. Loudness of the final file: I = -14 ±1 LUFS, true peak <= -1 dBTP.
  2. Hook fit: the clip's .ass file is rendered with libass onto a green canvas at
     t = 1.0 s; the bbox of non-green pixels in the hook band (y < 560, above the
     captions) must stay >= 40 px from both edges.
  4. Captions: no line longer than 3 s; each starts within 0.2 s of its first word.
  3. Freshness: the render (raw/ copy, before finalize) must be newer than its .ass.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

from .captions import load_clip_words
from .finalize import MAX_TP, TARGET_I, TOL_I, measure
from .hookfit import EDGE_MARGIN, OUT_W, non_green_bbox, render_ass_frame
from .review import find_clips
from .util import ROOT

HOOK_BAND_Y1 = 560


def check_hook(ass_file: Path) -> tuple[bool, str]:
    if not ass_file.exists():
        return False, "no .ass"
    tmp = Path(tempfile.mkdtemp(prefix="verify_"))
    try:
        png = tmp / "f.png"
        if not render_ass_frame(ass_file, 1.0, png):
            return False, "libass render error"
        bb = non_green_bbox(png, 0, HOOK_BAND_Y1)
        if bb is None:
            return False, "no hook drawn"
        x, _, w, _ = bb
        ok = x >= EDGE_MARGIN and x + w <= OUT_W - EDGE_MARGIN
        return ok, f"x={x}..{x + w} (w={w})"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


MAX_CAPTION_S = 3.0
MAX_CAPTION_LAG_S = 0.2


def _ass_seconds(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def check_captions(ass_file: Path, words: list[dict]) -> tuple[bool, str]:
    """Every caption line is short and starts with the word it first shows."""
    if not ass_file.exists():
        return False, "no .ass"
    n = 0
    for row in ass_file.read_text(encoding="utf-8").splitlines():
        if not row.startswith("Dialogue:"):
            continue
        f = row.split(",", 9)
        if f[3] != "Caption":
            continue
        n += 1
        start, end = _ass_seconds(f[1]), _ass_seconds(f[2])
        shown = re.sub(r"\{[^}]*\}", "", f[9]).split()
        if "{\\\\" in f[9] or not shown:
            return False, f"bad tags at {start:.2f}s"
        if end - start > MAX_CAPTION_S + 1e-6:
            return False, f"{end - start:.1f}s line at {start:.2f}s"
        if not any(w["word"].upper() == shown[0].upper()
                   and abs(w["start"] - start) <= MAX_CAPTION_LAG_S for w in words):
            return False, f"'{shown[0]}' off at {start:.2f}s"
    return True, f"{n} lines"


def run(vod_id: str) -> int:
    outdir = ROOT / "output" / vod_id
    datadir = ROOT / "data" / vod_id
    clips = find_clips(outdir)
    if not clips:
        print(f"[verify] no clips in {outdir}")
        return 1
    selected = json.loads((datadir / "selected.json").read_text(encoding="utf-8"))["selected"]
    print(f"{'clip':<9}{'I':>8}{'TP':>8}  {'loud':<5} {'hook bbox':<24}{'hook':<5} {'fresh':<6} {'captions':<10} result")
    all_ok = True
    results = {}
    for c in clips:
        i, tp = measure(c)
        loud_ok = abs(i - TARGET_I) <= TOL_I and tp <= MAX_TP
        ass = datadir / f"{c.stem}.ass"
        hook_ok, desc = check_hook(ass)
        rendered = outdir / "raw" / c.name   # finalize keeps the render's own mtime here
        rendered = rendered if rendered.exists() else c
        fresh = ass.exists() and rendered.stat().st_mtime >= ass.stat().st_mtime
        sc = selected[int(c.stem.split("_")[1]) - 1]
        caps_ok, caps = check_captions(ass, load_clip_words(datadir, sc["start"], sc["end"]))
        ok = loud_ok and hook_ok and fresh and caps_ok
        all_ok &= ok
        results[c.name] = {"lufs": i, "tp": tp, "ok": bool(ok)}
        print(f"{c.stem:<9}{i:>8.2f}{tp:>8.2f}  {'PASS' if loud_ok else 'FAIL':<5} "
              f"{desc:<24}{'PASS' if hook_ok else 'FAIL':<5} {'yes' if fresh else 'NO':<6} "
              f"{caps if caps_ok else 'FAIL ' + caps:<10} "
              f"{'PASS' if ok else 'FAIL'}")
    (outdir / "verify.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=== ALL CHECKS PASSED ===" if all_ok else "=== SOME CHECKS FAILED ===")
    return 0 if all_ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge verify")
    p.add_argument("vod_id")
    return run(p.parse_args(argv).vod_id)


if __name__ == "__main__":
    sys.exit(main())
