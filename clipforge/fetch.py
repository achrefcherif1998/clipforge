"""M1 fetch stage: get VOD, viewer clips, download a clip-dense section + chat."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
import yaml

from .twitch_api import TwitchAPI, VOD, Clip, enrich_clips_with_vod_offset
from .util import load_config, setup_logging, ROOT

DATA_DIR = ROOT / "data"
TOOLS_DIR = ROOT / "tools"


def _safe(text: object) -> str:
    """Make a string safe for the Windows console (cp1252)."""
    return str(text).encode("cp1252", errors="replace").decode("cp1252")


def _load_env() -> tuple[str, str]:
    cid = os.environ.get("TWITCH_CLIENT_ID")
    secret = os.environ.get("TWITCH_CLIENT_SECRET")
    if not cid or not secret:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
        cid = os.environ.get("TWITCH_CLIENT_ID")
        secret = os.environ.get("TWITCH_CLIENT_SECRET")
    if not cid or not secret:
        print("ERROR: TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET not set in .env")
        sys.exit(1)
    return cid, secret


def _vod_dir(vod_id: str) -> Path:
    d = DATA_DIR / vod_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _intersects_muted(offset: float, muted: list[dict]) -> bool:
    for seg in muted:
        if seg["offset"] <= offset < seg["offset"] + seg["duration"]:
            return True
    return False


def _muted_overlap(start: float, end: float, muted: list[dict]) -> float:
    """Total seconds of [start, end) covered by muted segments."""
    overlap = 0.0
    for seg in muted:
        s = max(start, seg["offset"])
        e = min(end, seg["offset"] + seg["duration"])
        if e > s:
            overlap += e - s
    return overlap


def _find_best_section(
    clips: list[Clip],
    muted: list[dict],
    vod_duration: float,
    window_s: float = 1200.0,
) -> tuple[float, float]:
    """Return (start, end) of the window_s-second section with the highest
    SUM of view_count of clips, excluding sections that overlap muted ranges."""
    if not clips:
        return 0.0, min(window_s, vod_duration)

    candidate_starts = sorted({max(0.0, c.vod_offset or 0.0) for c in clips})
    best_start, best_sum = 0.0, -1.0

    for s in candidate_starts:
        e = min(s + window_s, vod_duration)
        if e - s < window_s * 0.5:
            continue
        if _muted_overlap(s, e, muted) > window_s * 0.1:
            continue
        total = sum(
            c.view_count
            for c in clips
            if (c.vod_offset or 0.0) >= s and (c.vod_offset or 0.0) < e
        )
        if total > best_sum:
            best_sum = total
            best_start = s

    best_end = min(best_start + window_s, vod_duration)
    return best_start, best_end


def _download_vod_section(
    vod_url: str, start_s: float, end_s: float, out_path: Path, cfg: dict
) -> None:
    """Download [start_s, end_s) of the VOD at 1080p via yt-dlp --download-sections."""
    ffmpeg = cfg["paths"]["ffmpeg"]
    sections = f"*{start_s}-{end_s}"
    # download under a temporary name so vod.mp4 only ever exists complete
    tmp = out_path.with_name("vod.part_section.mp4")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--ffmpeg-location", ffmpeg,
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "--download-sections", sections,
        "--force-keyframes-at-cuts",
        "--no-part",
        "--force-overwrites",
        "--newline", "--progress-delta", "30",
        "-o", str(tmp),
        "--", vod_url,
    ]
    print(f"[fetch] yt-dlp section {start_s:.0f}s-{end_s:.0f}s -> {out_path.name}")
    subprocess.run(cmd, check=True)
    tmp.replace(out_path)


def _download_full_vod(vod_url: str, out_path: Path, cfg: dict) -> None:
    """Download the whole VOD at 1080p; an interrupted download resumes."""
    tmp = out_path.with_name("vod.download.mp4")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--ffmpeg-location", cfg["paths"]["ffmpeg"],
        "-f", "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
        "-N", "8",
        "--newline", "--progress-delta", "30",
        "-o", str(tmp),
        "--", vod_url,
    ]
    print(f"[fetch] yt-dlp full VOD -> {out_path.name}", flush=True)
    subprocess.run(cmd, check=True)
    tmp.replace(out_path)


def _download_chat(
    vod_id: str, start_s: float, end_s: float, out_path: Path
) -> None:
    """Download chat JSON for [start_s, end_s) with TwitchDownloaderCLI."""
    cli = TOOLS_DIR / "TwitchDownloaderCLI.exe"
    if not cli.exists():
        raise FileNotFoundError(
            f"TwitchDownloaderCLI.exe not found at {cli}. Place it in tools/ (M0 setup)."
        )
    tmp = out_path.with_name("chat.part.json")
    cmd = [
        str(cli), "chatdownload",
        "-u", vod_id,
        "-b", f"{int(start_s)}s",
        "-e", f"{int(end_s)}s",
        "-o", str(tmp),
        "--collision", "Overwrite",
    ]
    print(f"[fetch] TwitchDownloaderCLI chat {start_s:.0f}s-{end_s:.0f}s -> {out_path.name}")
    subprocess.run(cmd, check=True)
    tmp.replace(out_path)


def run(vod_id: str | None = None, full: bool | None = None) -> int:
    cfg = load_config()
    logger = setup_logging("fetch")
    login = cfg["streamer"]["login"]

    cid, secret = _load_env()
    api = TwitchAPI(cid, secret)

    if vod_id is None:
        user_id = api.user_id_by_login(login)
        vod = api.latest_finished_vod(user_id)
        vod_id = vod.id
        print(f"[fetch] user {login} -> {user_id}; latest VOD {vod_id}: {_safe(vod.title)}")
        logger.info("user %s -> %s; latest VOD %s: %s", login, user_id, vod.id, vod.title)
    else:
        r = requests.get(
            "https://api.twitch.tv/helix/videos",
            params={"id": vod_id},
            headers=api._headers(),
            timeout=30,
        )
        if r.status_code != 200:
            raise RuntimeError(f"vod lookup failed (HTTP {r.status_code}): {r.text.strip()}")
        items = r.json().get("data", [])
        if not items:
            raise RuntimeError(f"VOD {vod_id} not found")
        v = items[0]
        vod = VOD(
            id=v["id"],
            title=v["title"],
            url=v["url"],
            duration=api._parse_duration(v.get("duration", "0s")),
            published_at=v["published_at"],
            viewer_count=v.get("view_count", 0),
            muted_segments=v.get("muted_segments", []),
        )
        print(f"[fetch] VOD {vod_id}: {_safe(vod.title)} ({vod.duration:.0f}s)")

    vdir = _vod_dir(vod_id)

    clips = api.viewer_clips_for_vod(api.user_id_by_login(login), vod)
    vod_start = datetime.fromisoformat(vod.published_at.replace("Z", "+00:00"))
    enrich_clips_with_vod_offset(clips, vod_start)
    print(f"[fetch] {len(clips)} viewer clips found for VOD {vod_id}")
    muted = vod.muted_segments or []
    print(f"[fetch] {len(muted)} muted segments reported by Helix")

    window_s = float(cfg.get("scoring", {}).get("window_s", 30)) * 40.0
    if full is None:
        full = cfg.get("fetch", {}).get("mode", "section") == "full"
    section_file = vdir / "section.json"
    if full:
        section_start, section_end = 0.0, vod.duration
    elif (vdir / "vod.mp4").exists() and section_file.exists():
        section_start, section_end = json.loads(section_file.read_text())
    else:
        section_start, section_end = _find_best_section(clips, muted, vod.duration, window_s)
    section_file.write_text(json.dumps([section_start, section_end]))
    muted_seconds = _muted_overlap(section_start, section_end, muted)
    print(f"[fetch] best section: {section_start:.0f}s - {section_end:.0f}s "
          f"(muted in section: {muted_seconds:.0f}s)")
    logger.info(
        "best section %.0fs-%.0fs muted=%.0fs", section_start, section_end, muted_seconds
    )

    vod_path = vdir / "vod.mp4"
    if not vod_path.exists() and full:
        _download_full_vod(vod.url, vod_path, cfg)
    elif not vod_path.exists():
        _download_vod_section(vod.url, section_start, section_end, vod_path, cfg)
    else:
        print(f"[fetch] vod.mp4 already exists, skipping download")

    chat_path = vdir / "chat.json"
    if not chat_path.exists():
        _download_chat(vod_id, section_start, section_end, chat_path)
    else:
        print(f"[fetch] chat.json already exists, skipping download")

    clips_path = vdir / "viewer_clips.json"
    clips_data = [
        {
            "id": c.id,
            "title": c.title,
            "url": c.url,
            "broadcaster_id": c.broadcaster_id,
            "broadcaster_name": c.broadcaster_name,
            "created_at": c.created_at,
            "view_count": c.view_count,
            "duration": c.duration,
            "vod_offset": c.vod_offset,
        }
        for c in clips
    ]
    clips_path.write_text(json.dumps(clips_data, indent=2), encoding="utf-8")

    manifest = {
        "vod_id": vod_id,
        "title": vod.title,
        "url": vod.url,
        "duration": vod.duration,
        "published_at": vod.published_at,
        "viewer_count": vod.viewer_count,
        "muted_segments": muted,
        "section_start": section_start,
        "section_end": section_end,
        "section_duration": section_end - section_start,
        "section_muted_seconds": muted_seconds,
        "n_viewer_clips": len(clips),
        "files": {
            "vod": str(vod_path),
            "chat": str(chat_path),
            "viewer_clips": str(clips_path),
        },
    }
    (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"[fetch] done -> {vdir}")
    print(f"[fetch]   vod.mp4      {vod_path.stat().st_size / 1e6:.1f} MB")
    print(f"[fetch]   chat.json    {chat_path.stat().st_size / 1e6:.1f} MB")
    print(f"[fetch]   viewer_clips.json {clips_path.stat().st_size / 1e3:.1f} KB")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="clipforge fetch", description="M1 fetch stage")
    p.add_argument("vod_id", nargs="?", help="VOD id (default: latest archive for streamer)")
    p.add_argument("--full", action="store_true", default=None, help="download the whole VOD")
    args = p.parse_args(argv)
    return run(args.vod_id, full=args.full)
