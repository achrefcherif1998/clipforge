"""M8: `clipforge all [<id>]` - fetch -> score -> transcribe -> select -> render
-> verify -> review, safe to re-run.

Each stage runs as its own process (so GPU memory is released between stages) and
is recorded in data/state.json. A stage is skipped when its outputs are complete
and it was not left "running"/"failed". Once a stage re-runs, everything after it
re-runs too; earlier results are renamed aside, never deleted.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

from .util import ROOT, load_config, logs_dir

STATE = ROOT / "data" / "state.json"
STAGES = ["fetch", "score", "transcribe", "select", "render"]


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(state: dict) -> None:
    STATE.parent.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE)


def mark(vod_id: str, stage: str, status: str, seconds: float | None = None) -> None:
    state = load_state()
    entry = {"status": status, "at": datetime.now().isoformat(timespec="seconds")}
    if seconds is not None:
        entry["seconds"] = round(seconds, 1)
    state.setdefault(vod_id, {})[stage] = entry
    save_state(state)


def outputs_complete(vod_id: str, stage: str) -> bool:
    d = ROOT / "data" / vod_id
    out = ROOT / "output" / vod_id
    try:
        if stage == "fetch":
            return all((d / n).exists() for n in
                       ("manifest.json", "vod.mp4", "chat.json", "viewer_clips.json"))
        if stage == "score":
            return (d / "candidates.json").exists()
        if stage == "transcribe":
            from .transcribe import _merge_windows
            manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            cands = json.loads((d / "candidates.json").read_text(encoding="utf-8"))["candidates"]
            n = len(_merge_windows(cands, pad_s=45.0, duration=manifest["section_duration"]))
            return n > 0 and all((d / f"transcript_{i}.json").exists() for i in range(1, n + 1))
        if stage == "select":
            return (d / "selected.json").exists()
        if stage == "render":
            from .review import find_clips
            n = len(json.loads((d / "selected.json").read_text(encoding="utf-8"))["selected"])
            names = {f"clip_{i:02d}" for i in range(1, n + 1)}
            return (n > 0 and names <= {c.stem for c in find_clips(out)}
                    and all((out / "raw" / f"{s}.finalized.json").exists() for s in names))
    except (OSError, ValueError, KeyError):
        return False
    return False


def _free_name(path: Path) -> Path:
    n, cand = 1, path
    while cand.exists():
        n += 1
        cand = path.with_name(f"{path.name}_{n}")
    return cand


def set_aside(vod_id: str, stage: str) -> None:
    """Rename earlier results of a stage that is about to run again."""
    d = ROOT / "data" / vod_id
    out = ROOT / "output" / vod_id
    if stage == "render":
        from .review import find_clips
        if find_clips(out):
            dest = _free_name(out.with_name(f"{vod_id}_old"))
            out.rename(dest)
            print(f"[all] earlier clips kept in {dest}")
        return
    patterns = {"score": ["audio16k.wav", "candidates.json", "signals.csv"],
                "transcribe": ["transcript_*.json"],
                "select": ["selected.json", "selected.md"]}.get(stage, [])
    files = [f for p in patterns for f in d.glob(p)]
    if files:
        dest = _free_name(d / f"old_{stage}")
        dest.mkdir()
        for f in files:
            f.rename(dest / f.name)


def check_ollama() -> str | None:
    """Error text if the selection model is not available, else None."""
    model = load_config()["selection"]["ollama_model"]
    try:
        r = requests.get("http://127.0.0.1:11434/api/tags", timeout=10)
        names = [m["name"] for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError):
        return "Ollama is not running. Start Ollama, then run this again."
    return None if model in names else f"Ollama has no model {model!r} (ollama pull {model})."


def run_child(args: list[str]) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "clipforge", *args], cwd=ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def newest_vod_id() -> str:
    from .fetch import _load_env
    from .twitch_api import TwitchAPI
    api = TwitchAPI(*_load_env())
    return api.latest_finished_vod(api.user_id_by_login(load_config()["streamer"]["login"])).id


def pipeline(vod_id: str | None, full: bool, redo: str | None = None) -> int:
    if vod_id is None:
        vod_id = newest_vod_id()
        print(f"[all] newest finished VOD: {vod_id}")

    manifest = ROOT / "data" / vod_id / "manifest.json"
    if full and manifest.exists():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        if m["section_duration"] < m["duration"] - 1:
            # --full on a VOD processed as a section: keep that run, start over.
            for base in (ROOT / "data", ROOT / "output"):
                if (base / vod_id).exists():
                    (base / vod_id).rename(_free_name(base / f"{vod_id}_section"))
            state = load_state()
            state.pop(vod_id, None)
            save_state(state)

    if redo:
        mark(vod_id, redo, "redo")
    state = load_state().get(vod_id, {})
    # A finished VOD stays finished even if vod.mp4 was deleted to save space.
    render_done = (all(state.get(s, {}).get("status") in (None, "done") for s in STAGES)
                   and outputs_complete(vod_id, "render"))
    rerun = False
    times: dict[str, float] = {}
    for stage in STAGES:
        status = state.get(stage, {}).get("status")
        if render_done or (not rerun and status in (None, "done")
                           and outputs_complete(vod_id, stage)):
            print(f"[all] {stage}: already done, skipping")
            if status is None:
                mark(vod_id, stage, "done")
            continue
        if stage == "select" and (err := check_ollama()):
            print(f"[all] ERROR: {err}")
            return 1
        print(f"\n[all] === {stage} ===")
        set_aside(vod_id, stage)
        rerun = True
        mark(vod_id, stage, "running")
        args = [stage, vod_id] + (["--full"] if full and stage == "fetch" else [])
        t0 = time.time()
        code = run_child(args)
        times[stage] = time.time() - t0
        if code != 0 or not outputs_complete(vod_id, stage):
            mark(vod_id, stage, "failed", times[stage])
            print(f"[all] ERROR: {stage} failed (exit {code}). Run again to resume from here.")
            return 1
        mark(vod_id, stage, "done", times[stage])
        print(f"[all] {stage} took {times[stage]:.0f}s")

    print("\n[all] === verify ===")
    t0 = time.time()
    verify_code = run_child(["verify", vod_id])
    times["verify"] = time.time() - t0
    mark(vod_id, "verify", "done" if verify_code == 0 else "failed", times["verify"])

    print("\n[all] === review ===")
    if run_child(["review", vod_id]) != 0:
        return 1
    mark(vod_id, "review", "done")

    print("\n[all] stage runtimes: " + ", ".join(f"{k} {v:.0f}s" for k, v in times.items()))
    for label, base in (("data", ROOT / "data"), ("output", ROOT / "output")):
        size = sum(f.stat().st_size for f in (base / vod_id).rglob("*") if f.is_file())
        print(f"[all] disk use {label}/{vod_id}: {size / 1e9:.2f} GB")
    print(f"[all] review page: {ROOT / 'output' / vod_id / 'review.html'}")
    if verify_code != 0:
        print("[all] verify FAILED - see the table above; failing clips are flagged on the page.")
    return verify_code


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="clipforge all")
    p.add_argument("vod_id", nargs="?", help="default: newest finished VOD")
    p.add_argument("--full", action="store_true", help="process the whole VOD")
    p.add_argument("--open", action="store_true", help="open review.html when done")
    p.add_argument("--redo", choices=STAGES, help="run this stage and everything after it again")
    a = p.parse_args(argv)

    import msvcrt
    lock = open(logs_dir() / "all.lock", "w")
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        print("[all] another run is already in progress")
        return 1

    started = time.time()
    log_file = logs_dir() / f"all_{datetime.now():%Y%m%d_%H%M%S}.log"
    sys.stdout.reconfigure(errors="replace")
    console = sys.stdout
    with open(log_file, "w", encoding="utf-8") as log:
        sys.stdout = _Tee(console, log)
        try:
            code = pipeline(a.vod_id, a.full, a.redo)
        except Exception as exc:  # noqa: BLE001 - must end up in the log
            import traceback
            traceback.print_exc(file=sys.stdout)
            print(f"[all] ERROR: {exc}")
            code = 1
        finally:
            sys.stdout = console
    print(f"[all] log: {log_file}")
    if a.open:
        # Opened even when verify failed: failing clips are flagged on the page.
        pages = sorted((ROOT / "output").glob("*/review.html"), key=lambda f: f.stat().st_mtime)
        if pages and pages[-1].stat().st_mtime >= started:
            os.startfile(pages[-1])
    return code


if __name__ == "__main__":
    sys.exit(main())
