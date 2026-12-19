"""Shared helpers: config loading, logging, paths."""
from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
ENV_PATH = ROOT / ".env"

# Load .env so TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET / LLM_API_KEY are available.
load_dotenv(ENV_PATH)


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ffmpeg_path(cfg: dict | None = None) -> str:
    if cfg is None:
        cfg = load_config()
    return cfg["paths"]["ffmpeg"]


def ffprobe_path(cfg: dict | None = None) -> str:
    if cfg is None:
        cfg = load_config()
    return cfg["paths"]["ffprobe"]


def unload_ollama() -> None:
    """Free the VRAM held by any loaded Ollama model (best effort)."""
    base = "http://127.0.0.1:11434/api"
    try:
        for m in requests.get(f"{base}/ps", timeout=10).json().get("models", []):
            requests.post(f"{base}/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30)
        for _ in range(30):
            if not requests.get(f"{base}/ps", timeout=10).json().get("models"):
                return
            time.sleep(1)
    except (requests.RequestException, ValueError):
        pass


_CONTRACTION = re.compile(r"^['\u2019](s|t|re|ve|ll|d|m|all)\b", re.I)


def merge_apostrophes(words: list[dict]) -> list[dict]:
    """Glue contraction tokens onto the word before them ("Y" "'all" -> "Y'all")."""
    out: list[dict] = []
    for w in words:
        if out and _CONTRACTION.match(w["word"].strip()) and w["start"] - out[-1]["end"] < 0.3:
            out[-1] = {**out[-1], "word": out[-1]["word"].rstrip() + w["word"].strip(), "end": w["end"]}
        else:
            out.append(dict(w))
    return out


def setup_logging(vod_id: str, log_dir: str | Path | None = None) -> logging.Logger:
    if log_dir is None:
        log_dir = ROOT / "logs"
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{vod_id}.log"
    logger = logging.getLogger(f"clipforge.{vod_id}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.INFO)
        sh = logging.StreamHandler()
        sh.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        fh.setFormatter(fmt)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def logs_dir() -> Path:
    """Return the logs directory, creating it if needed."""
    d = ROOT / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d
