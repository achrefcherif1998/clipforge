"""M8: review page, per-clip upload text, approve/reject.

output/<vod_id>/review.html   grid of the delivered clips with their metadata
output/<vod_id>/clip_XX.txt   title + description + hashtags (never overwritten,
                              so hand edits survive re-runs)
approve / reject move clip_XX.mp4 (+ .txt) into approved/ or rejected/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from jinja2 import Environment

from .util import ROOT, load_config

FOLDERS = {"": "to review", "approved": "approved", "rejected": "rejected"}


def find_clips(outdir: Path) -> list[Path]:
    """Delivered clips wherever they are (main folder, approved/, rejected/)."""
    found = [c for f in FOLDERS for c in (outdir / f).glob("clip_[0-9][0-9].mp4")]
    return sorted(found, key=lambda p: p.name)


def clip_text(clip: dict, cfg: dict) -> str:
    pub = cfg["publish"]
    name = pub.get("streamer_name", "")
    title = (clip.get("title") or "").strip()
    hook = (clip.get("hook") or "").strip()
    if name and name.lower() not in title.lower():
        # a title without the streamer's name can't be found by search
        title = hook if name.lower() in hook.lower() else f"{name}: {title or hook}"
    desc = pub["description"].format(title=title, login=cfg["streamer"]["login"]).rstrip()
    tags = " ".join(pub["hashtags"])
    return f"TITLE:\n{title}\n\nDESCRIPTION:\n{desc}\n\n{tags}\n"


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Review {{ vod_id }}</title>
<style>
body{background:#14141a;color:#eee;font:14px/1.45 system-ui,sans-serif;margin:24px}
h1{font-size:20px;margin:0 0 4px}.sub{color:#999;margin-bottom:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:20px}
.card{background:#1f1f28;border-radius:10px;padding:14px}
.card.approved{outline:2px solid #3c9d5b}.card.rejected{opacity:.5}
video{width:100%;aspect-ratio:9/16;background:#000;border-radius:6px}
h2{font-size:16px;margin:10px 0 2px}
.flag{display:inline-block;background:#e8a317;color:#000;font-weight:700;border-radius:4px;padding:1px 7px;margin:6px 6px 0 0}
.flag.bad{background:#e0433f;color:#fff}
dl{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin:10px 0}dt{color:#999}dd{margin:0}
button{background:#33333f;color:#eee;border:0;border-radius:6px;padding:6px 10px;margin-right:6px;cursor:pointer}
pre{white-space:pre-wrap;background:#14141a;padding:8px;border-radius:6px}
</style></head><body>
<h1>{{ vod_title }}</h1>
<div class="sub">VOD {{ vod_id }} &middot; {{ clips|length }} clips &middot; verify: {{ verify_summary }}<br>
Approve/reject: a button copies a command. Paste it into a terminal opened in {{ root }}, then reload this page.</div>
<div class="grid">
{% for c in clips %}
<div class="card {{ c.folder }}">
  <video controls preload="metadata" src="{{ c.src }}"{% if c.poster %} poster="{{ c.poster }}"{% endif %}></video>
  <h2>{{ c.num }}. {{ c.hook }}</h2>
  <div>{{ c.title }}</div>
  <div>{% for f in c.flags %}<span class="flag {{ 'bad' if f in bad_flags }}">{{ f }}</span>{% endfor %}</div>
  <dl>
    <dt>Status</dt><dd>{{ c.status }}</dd>
    <dt>Reason</dt><dd>{{ c.reason }}</dd>
    <dt>Score</dt><dd>{{ c.score }}</dd>
    <dt>Quality</dt><dd>{{ c.quality }}/10</dd>
    <dt>Length</dt><dd>{{ c.length }} s (at {{ c.at }} in VOD)</dd>
    <dt>Zooms</dt><dd>{{ c.zooms }}</dd>
    <dt>SFX</dt><dd>{{ c.sfx }}</dd>
    <dt>Audio</dt><dd>{{ c.audio }}</dd>
  </dl>
  <button data-cmd="{{ c.approve }}">Copy approve</button><button data-cmd="{{ c.reject }}">Copy reject</button>
  <details><summary>Upload text</summary><pre>{{ c.text }}</pre></details>
</div>
{% endfor %}
</div>
<script>
for (const b of document.querySelectorAll("button[data-cmd]")) b.onclick = () => {
  navigator.clipboard.writeText(b.dataset.cmd).then(() => b.textContent = "Copied", () => prompt("Command:", b.dataset.cmd));
};
</script>
</body></html>
"""


def _hms(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def build(vod_id: str) -> Path:
    cfg = load_config()
    outdir = ROOT / "output" / vod_id
    datadir = ROOT / "data" / vod_id
    sel = json.loads((datadir / "selected.json").read_text(encoding="utf-8"))
    manifest = json.loads((datadir / "manifest.json").read_text(encoding="utf-8"))
    vpath = outdir / "verify.json"
    checks = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}

    clips = []
    for path in find_clips(outdir):
        num = int(path.stem.split("_")[1])
        c = sel["selected"][num - 1]
        txt = path.with_suffix(".txt")
        if not txt.exists():
            txt.write_text(clip_text(c, cfg), encoding="utf-8")
        folder = "" if path.parent == outdir else path.parent.name
        poster = f"stills/{path.stem}_still1.png"
        v = checks.get(path.name)
        flags = [name for name, on in (
            ("NEEDS_HOOK", c.get("hook") == "NEEDS_HOOK"),
            ("NEEDS_TITLE", c.get("title") == "NEEDS_TITLE"),
            ("VERIFY_FAIL", bool(v) and not v["ok"]),
            ("PAUSE_MENU", c.get("pause_menu")),
            ("DARK", c.get("dark")),
            ("NO_FACECAM", c.get("no_facecam")),
        ) if on]
        cmd = rf".venv\Scripts\python.exe -m clipforge {{}} {vod_id} {num}"
        clips.append({
            "num": num,
            "folder": folder,
            "status": FOLDERS[folder],
            "src": path.relative_to(outdir).as_posix(),
            "poster": poster if (outdir / poster).exists() else "",
            "hook": c.get("hook", ""),
            "title": c.get("title", ""),
            "reason": c.get("reason", ""),
            "score": f"{c.get('candidate_score', 0):.2f}",
            "quality": c.get("clip_quality", "?"),
            "length": f"{c['end'] - c['start']:.1f}",
            "at": _hms(sel.get("section_start", 0) + c["start"]),
            "flags": flags,
            "zooms": ", ".join(f"{e['time']:.1f}s" for e in c.get("zoom_events", [])) or "none",
            "sfx": ", ".join(f"{e['trigger']} @{e['time']:.1f}s" for e in c.get("sfx_events", [])) or "none",
            "audio": f"{v['lufs']:.2f} LUFS, TP {v['tp']:.2f} dBTP" if v else "not verified",
            "approve": cmd.format("approve"),
            "reject": cmd.format("reject"),
            "text": txt.read_text(encoding="utf-8"),
        })

    if not clips:
        raise RuntimeError(f"no clips in {outdir}")
    passed = sum(1 for c in clips if checks.get(f"clip_{c['num']:02d}.mp4", {}).get("ok"))
    html = Environment(autoescape=True).from_string(PAGE).render(
        vod_id=vod_id, vod_title=manifest.get("title", vod_id), clips=clips, root=ROOT,
        verify_summary=f"{passed}/{len(clips)} passed" if checks else "not run",
        bad_flags=("NEEDS_HOOK", "NEEDS_TITLE", "VERIFY_FAIL", "NO_FACECAM"),
    )
    page = outdir / "review.html"
    page.write_text(html, encoding="utf-8")
    return page


def move(vod_id: str, numbers: list[int], folder: str) -> int:
    outdir = ROOT / "output" / vod_id
    by_num = {int(p.stem.split("_")[1]): p for p in find_clips(outdir)}
    missing = [n for n in numbers if n not in by_num]
    if missing:
        print(f"[{folder}] no such clip(s): {missing}; nothing moved")
        return 1
    dest = outdir / folder
    dest.mkdir(exist_ok=True)
    for n in numbers:
        src = by_num[n]
        if src.parent == dest:
            print(f"[{folder}] {src.name} is already there")
            continue
        src.rename(dest / src.name)          # rename never overwrites on Windows
        txt = src.with_suffix(".txt")
        if txt.exists():
            txt.rename(dest / txt.name)
        print(f"[{folder}] {src.name} -> {dest}")
    build(vod_id)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge review")
    p.add_argument("vod_id")
    print(f"[review] {build(p.parse_args(argv).vod_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
