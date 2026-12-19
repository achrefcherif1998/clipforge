"""clipforge doctor — environment and GPU check.

Prints: Python version, ffmpeg version, whether ffmpeg lists h264_nvenc,
whether CUDA is visible to CTranslate2, whether Ollama is reachable and
which models it has, and whether the Twitch credentials work.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import requests

from .util import CONFIG_PATH, ENV_PATH, ROOT, ffmpeg_path, load_config

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"


def ok(msg: str) -> str:
    return f"{GREEN}[ OK ]{RESET} {msg}"


def bad(msg: str) -> str:
    return f"{RED}[FAIL]{RESET} {msg}"


def warn(msg: str) -> str:
    return f"{YELLOW}[WARN]{RESET} {msg}"


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def python_info() -> str:
    return ok(f"Python {sys.version.split()[0]} ({sys.executable})")


def ffmpeg_info() -> list[str]:
    out: list[str] = []
    ffmpeg = ffmpeg_path()
    p = run([ffmpeg, "-version"])
    if p.returncode != 0:
        out.append(bad(f"ffmpeg not runnable at {ffmpeg}: {p.stderr.strip()}"))
        return out
    version_line = p.stdout.splitlines()[0]
    out.append(ok(f"ffmpeg: {version_line}"))
    enc = run([ffmpeg, "-hide_banner", "-encoders"])
    if "h264_nvenc" in enc.stdout:
        out.append(ok("ffmpeg lists h264_nvenc (NVENC H.264 encoder)"))
    else:
        out.append(bad("ffmpeg does NOT list h264_nvenc"))
    return out


def cuda_info() -> str:
    try:
        import ctranslate2  # type: ignore

        n = ctranslate2.get_cuda_device_count()
        if n > 0:
            return ok(f"CUDA visible to CTranslate2 ({n} device(s))")
        return bad("CUDA NOT visible to CTranslate2 (0 devices)")
    except Exception as exc:  # noqa: BLE001
        return bad(f"could not check CUDA via CTranslate2: {exc}")


def ollama_info() -> list[str]:
    out: list[str] = []
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=10)
        r.raise_for_status()
        data = r.json()
        models = [m["name"] for m in data.get("models", [])]
        if models:
            out.append(ok(f"Ollama reachable; models: {', '.join(models)}"))
        else:
            out.append(warn("Ollama reachable but no models installed"))
    except Exception as exc:  # noqa: BLE001
        out.append(bad(f"Ollama not reachable at http://127.0.0.1:11434: {exc}"))
    return out


def twitch_info() -> str:
    cid = os_getenv("TWITCH_CLIENT_ID")
    secret = os_getenv("TWITCH_CLIENT_SECRET")
    if not cid or not secret:
        return warn(
            "Twitch credentials not set in .env "
            "(TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET) — "
            "cannot verify app token"
        )
    try:
        import requests  # noqa: F401

        r = requests.post(
            "https://id.twitch.tv/oauth2/token",
            params={
                "client_id": cid,
                "client_secret": secret,
                "grant_type": "client_credentials",
            },
            timeout=15,
        )
        if r.status_code == 200:
            return ok("Twitch app token obtained OK")
        return bad(f"Twitch credentials rejected (HTTP {r.status_code}): {r.text.strip()}")
    except Exception as exc:  # noqa: BLE001
        return bad(f"could not verify Twitch credentials: {exc}")


def deep_check() -> list[str]:
    """Transcribe real speech with faster-whisper on CUDA float16.

    Loads the model before timing, then times only transcribe(). Tests
    small and large-v3 and reports load time, transcribe time, text and
    GPU memory used.
    """
    out: list[str] = []
    import soundfile as sf
    import subprocess

    def gpu_mem() -> str:
        try:
            p = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True,
            )
            if p.returncode == 0:
                used, total = p.stdout.strip().split(",")
                return f"{used} MiB / {total} MiB"
        except Exception:
            pass
        return "n/a"

    speech = ROOT / "test_speech.wav"
    if not speech.exists():
        return [bad(f"speech sample not found: {speech} (run the SAPI generation first)")]

    audio, sr = sf.read(speech, always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype("float32")
    dur = len(audio) / sr

    results: list[str] = []
    for model_name, dtype in (("small", "float16"), ("large-v3", "float16")):
        try:
            from faster_whisper import WhisperModel
            import time

            t0 = time.perf_counter()
            model = WhisperModel(model_name, device="cuda", compute_type=dtype)
            load_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            segments, info = model.transcribe(
                audio, word_timestamps=True, vad_filter=False, language="en"
            )
            # force actual transcription by consuming the generator
            segment_list = list(segments)
            transcribe_s = time.perf_counter() - t0

            text = " ".join(seg.text.strip() for seg in segment_list)
            words = [(w.word, round(w.start, 2), round(w.end, 2))
                     for seg in segment_list for w in (seg.words or [])]
            results.append(
                f"{model_name} ({dtype}): load {load_s:.1f}s, "
                f"transcribe {transcribe_s:.1f}s for {dur:.1f}s audio | "
                f"GPU mem {gpu_mem()} | text: {text[:120]}"
            )
        except Exception as exc:  # noqa: BLE001
            results.append(bad(f"{model_name} ({dtype}) failed: {exc}"))

    if not results:
        return [bad("no transcription model succeeded")]
    return [ok(r) for r in results]


def os_getenv(name: str) -> str | None:
    if ENV_PATH.exists():
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(ENV_PATH, override=False)
    return os.environ.get(name)


def main() -> int:
    cfg = load_config()
    lines: list[str] = ["== clipforge doctor ==", ""]
    lines.append(python_info())
    lines.extend(ffmpeg_info())
    lines.append(cuda_info())
    lines.extend(ollama_info())
    lines.append(twitch_info())
    lines.append("")
    lines.append("Summary:")
    all_ok = True
    for line in lines[1:-2]:
        if line.startswith(bad("[FAIL")):
            all_ok = False
    if all_ok:
        lines.append(ok("All checks passed."))
    else:
        lines.append(bad("Some checks failed — see above."))
    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
