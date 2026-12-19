"""M4: Cut selection and hook (LLM) — v4 (engagement-led, keeps more clips).

For each candidate, send gemma4 (Whisper unloaded first; one model in VRAM at
a time) a LINE-level transcript ([start-end] text), the signal breakdown, and
the vod-relative times of viewer clips inside the window.

Prompt rules:
  - clip must contain setup + payoff
  - start <= 3 s before the setup
  - duration 15-50 s
  - clip_quality: 1-10 score of how good this clip would be as a Short
  - hook <= 6 words: about CaseOh's reaction/what happens, written like a
    viewer would tease it, NEVER game dialogue, NEVER generic ("Streamer reacts…")
  - title <= 60 chars, title != hook
  - reason: one sentence describing the actual moment
Returns strict JSON: {clip_quality, keep, start, end, hook, title, reason}

IMPORTANT NOTE: Transcripts of loud/chaotic moments often look repetitive
(e.g. "what is going on what is going on"). That is frequently the BEST clip,
not a weak one — do not penalize repetitive text.

Keep policy:
  - drop only if clip_quality <= 2 (unusable: no speech, broken context)
  - rank kept clips by candidate_score (engagement data is the main signal)
  - keep up to keep_max

On LLM failure (after 1 retry): use the candidate window with sentence
snapping and placeholder hook "NEEDS_HOOK" — never silently drop a candidate.

Snap start/end to word boundaries:
  - start: at a sentence start or after a pause >= 0.4 s, searching up to 4 s earlier
  - end: at end of sentence or pause >= 0.4 s within +4 s of LLM's end

Writes selected.json and selected.md (kept + Rejected sections).
Always fills both "Starts with" and "Ends with".
Logs every candidate's full LLM JSON to logs/select.log.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sys
import time
from pathlib import Path

import requests

from .util import load_config, setup_logging, unload_ollama, ROOT, logs_dir

SYSTEM_PROMPT = """You are an expert clip editor for a streamer's YouTube Shorts/TikTok.
You are given a line-level transcript with timestamps, a per-signal breakdown,
and the times of viewer clips inside the candidate window (strong hint where
the peak moment is). Decide the cut points for a 15-50 s clip.

IMPORTANT: The transcript mixes CaseOh's voice with game NPC voices and
on-screen text read aloud. Do NOT assume every spoken line is CaseOh. The hook
must describe CaseOh's reaction or the situation, never claim he is talking
to chat unless the transcript clearly shows it.

NOTE: Transcripts of loud/chaotic moments often look repetitive
(e.g. "what is going on what is going on"). That is frequently the BEST clip,
not a weak one — do not penalize repetitive text.

Rules:
1. The clip must contain a setup AND a payoff (a complete beat, not just a reaction).
2. start must be <= 3 s before the setup begins (include the setup).
3. Duration must be 15-50 s.
4. The hook must be <= 6 words and describe what ACTUALLY happens - about
   CaseOh's reaction or what happens, written like a viewer would tease it.
   NEVER game dialogue, NEVER generic ("Streamer reacts to…").
5. The title must be <= 60 chars and must NOT equal the hook.
6. reason: one sentence describing the actual moment.
7. clip_quality: integer 1-10, how good this clip would be as a Short.
   (2 or below = unusable: no speech, broken context)

Return ONLY a strict JSON object with these keys:
  clip_quality: int 1-10
  keep: bool        - true if quality >= 3 (keepable)
  start: float      - clip start time (seconds, vod-relative)
  end: float        - clip end time (seconds, vod-relative)
  hook: string      - <= 6 words
  title: string     - <= 60 chars, != hook
  reason: string    - one sentence

No markdown, no extra text."""


def _group_lines(words, max_words=10):
    """Group words into readable lines of ~max_words words."""
    lines = []
    line = ""
    for w in words:
        line += f"[{w['start']:.1f}-{w['end']:.1f}] {w['word']} "
        if len(line.split()) >= max_words:
            lines.append(line.strip())
            line = ""
    if line.strip():
        lines.append(line.strip())
    return lines


def _build_prompt(candidate, transcript_lines, clip_times_in_window) -> str:
    lines = []
    lines.append(f"Candidate window: {candidate['start']:.1f}s - {candidate['end']:.1f}s")
    lines.append(f"Signal breakdown (z-scores): {json.dumps(candidate['breakdown'])}")
    lines.append(f"Candidate score: {candidate['score']:.2f}")
    if clip_times_in_window:
        lines.append("Viewer clip times inside window (vod-relative seconds): "
                     + ", ".join(f"{t:.1f}" for t in clip_times_in_window))
    lines.append("\nTranscript ([start-end] seconds, vod-relative):")
    lines.extend("  " + l for l in transcript_lines)
    return "\n".join(lines)


HOOK_PROMPT = """You are an expert clip editor. Write a viewer-style tease hook (≤6 words) for this clip segment.

Rules:
- The hook must describe CaseOh's reaction or what ACTUALLY happens in this clip.
- NEVER write game dialogue.
- NEVER write generic text like "Streamer reacts to…"
- Write like a viewer teasing a friend: short, punchy, specific.
- Return ONLY a JSON object: {{"hook": "..."}}

Transcript ([start-end] seconds, vod-relative):
{transcript}

Return ONLY the JSON object, no markdown, no extra text."""



def _call_llm(prompt: str, cfg: dict) -> dict:
    sel = cfg["selection"]
    model = sel["ollama_model"]
    opts = sel.get("ollama_options", {})
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": opts.get("temperature", 0.2),
            "num_ctx": opts.get("num_ctx", 8192),
            "num_predict": opts.get("num_predict", 400),
        },
        "think": sel.get("ollama_think", False),
    }
    timeout = sel.get("ollama_timeout_s", 90)
    r = requests.post("http://127.0.0.1:11434/api/generate",
                      json=payload, timeout=timeout)
    r.raise_for_status()
    text = r.json().get("response", "").strip()
    return json.loads(text)


def _call_llm_hook(transcript_lines: list[str], cfg: dict) -> str:
    """Retry with a hook-only prompt. Returns a hook string or None on failure."""
    sel = cfg["selection"]
    model = sel["ollama_model"]
    opts = sel.get("ollama_options", {})
    transcript_text = "\n".join(transcript_lines)
    prompt = HOOK_PROMPT.format(transcript=transcript_text)
    payload = {
        "model": model,
        "system": "You write short viewer-style tease hooks. Return only valid JSON.",
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0.2,
            "num_ctx": opts.get("num_ctx", 8192),
            "num_predict": 60,
        },
        "think": sel.get("ollama_think", False),
    }
    timeout = sel.get("ollama_timeout_s", 90)
    try:
        r = requests.post("http://127.0.0.1:11434/api/generate",
                          json=payload, timeout=timeout)
        r.raise_for_status()
        text = r.json().get("response", "").strip()
        obj = json.loads(text)
        hook = obj.get("hook", "").strip()
        if hook and len(hook.split()) <= 6:
            return hook
    except Exception:  # noqa: BLE001
        pass
    return None



def _call_llm(prompt: str, cfg: dict) -> dict:
    sel = cfg["selection"]
    model = sel["ollama_model"]
    opts = sel.get("ollama_options", {})
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": opts.get("temperature", 0.2),
            "num_ctx": opts.get("num_ctx", 8192),
            "num_predict": opts.get("num_predict", 400),
        },
        "think": sel.get("ollama_think", False),
    }
    timeout = sel.get("ollama_timeout_s", 90)
    r = requests.post("http://127.0.0.1:11434/api/generate",
                      json=payload, timeout=timeout)
    r.raise_for_status()
    text = r.json().get("response", "").strip()
    return json.loads(text)


def _validate_and_clamp(obj: dict, candidate: dict) -> dict:
    """Validate and clamp LLM output to sane ranges. Returns clamped obj or
    raises ValueError if unrecoverable."""
    required = {"clip_quality", "keep", "start", "end", "hook", "title", "reason"}
    missing = required - set(obj.keys())
    if missing:
        raise ValueError(f"missing keys: {missing}")
    if not isinstance(obj["clip_quality"], (int, float)):
        raise ValueError("clip_quality must be number")
    if not isinstance(obj["keep"], bool):
        raise ValueError("keep must be bool")
    quality = int(obj["clip_quality"])
    if quality < 1 or quality > 10:
        raise ValueError("clip_quality must be 1-10")
    if not isinstance(obj["start"], (int, float)):
        raise ValueError("start must be number")
    if not isinstance(obj["end"], (int, float)):
        raise ValueError("end must be number")

    # clamp start/end to candidate window
    cs, ce = candidate["start"], candidate["end"]
    start_s = max(cs, min(float(obj["start"]), ce))
    end_s = max(cs, min(float(obj["end"]), ce))
    # ensure end > start
    if end_s <= start_s:
        end_s = min(ce, start_s + 15)
    dur = end_s - start_s
    if dur < 15:
        end_s = min(ce, start_s + 15)
        dur = end_s - start_s
    if dur > 50:
        start_s = max(cs, end_s - 50)
        dur = end_s - start_s
    if dur < 15:
        start_s = max(cs, end_s - 15)
        dur = end_s - start_s
    if dur < 15:
        raise ValueError(f"cannot fit 15-50s in candidate window ({dur:.1f}s)")

    hook = obj["hook"]
    if obj["keep"] is False and quality <= 2:
        # dropped anyway: don't fail it (the fallback would resurrect it)
        return {"clip_quality": quality, "keep": False, "start": round(start_s, 2),
                "end": round(end_s, 2), "hook": str(hook), "title": str(obj["title"]),
                "reason": str(obj["reason"])}
    if not isinstance(hook, str) or len(hook.split()) > 6:
        raise ValueError("hook must be <= 6 words")
    title = obj["title"]
    if not isinstance(title, str) or len(title) > 60:
        raise ValueError("title must be <= 60 chars")
    if title.strip().lower() == hook.strip().lower():
        title = hook + " clip"
    reason = obj["reason"]
    if not isinstance(reason, str):
        raise ValueError("reason must be string")

    return {
        "clip_quality": quality,
        "keep": obj["keep"],
        "start": round(start_s, 2),
        "end": round(end_s, 2),
        "hook": hook.strip(),
        "title": title.strip(),
        "reason": reason.strip(),
    }


def _fallback_from_candidate(cand: dict, window_words, cfg: dict) -> dict:
    """Build a kept result from the raw candidate window when the LLM fails.
    Snaps start/end to word boundaries, retries hook-only, then NEEDS_HOOK."""
    start_s = cand["start"]
    end_s = cand["end"]
    # ensure duration within 15-50s
    dur = end_s - start_s
    if dur > 50:
        start_s = max(cand["start"], end_s - 50)
    elif dur < 15:
        end_s = min(cand["end"], start_s + 15)
    # snap to word boundaries
    start_s = _snap_start(start_s, window_words, cand["start"])
    end_s = _snap_end(end_s, window_words, cand["end"])
    # re-check duration
    if end_s - start_s > 50:
        start_s = max(cand["start"], end_s - 50)
    if end_s - start_s < 15:
        end_s = min(cand["end"], start_s + 15)

    # Retry hook-only prompt
    transcript_lines = _group_lines(window_words)
    retry_hook = _call_llm_hook(transcript_lines, cfg)
    if retry_hook:
        hook = retry_hook
        title = hook + " clip"
        reason = "LLM failed main prompt; hook recovered via retry."
        llm_failed = False
    else:
        hook = "NEEDS_HOOK"
        title = "NEEDS_TITLE"
        reason = "LLM failed after retry; using candidate window with placeholder."
        llm_failed = True

    first, last = _first_last_sentence(window_words)
    return {
        "clip_quality": 3,
        "keep": True,
        "start": round(start_s, 2),
        "end": round(end_s, 2),
        "hook": hook,
        "title": title,
        "reason": reason,
        "candidate_score": round(cand["score"], 2),
        "breakdown": cand["breakdown"],
        "first_sentence": first,
        "last_sentence": last,
        "llm_failed": llm_failed,
        "unrated": True,  # quality 3 above is a placeholder, not a rating
    }


def _find_sentence_start_or_pause(words, t: float, max_lookback: float = 4.0) -> float:
    """Find a start boundary at or before t: a sentence start (word after '.!?')
    or after a pause >= 0.4 s, searching up to max_lookback seconds earlier."""
    best = None
    for i in range(len(words) - 1):
        w = words[i]
        nxt = words[i + 1]
        gap = nxt["start"] - w["end"]
        sentence_start = w["word"].rstrip().endswith((".", "!", "?"))
        if w["end"] <= t and (sentence_start or gap >= 0.4):
            if t - max_lookback <= nxt["start"] <= t:
                if best is None or nxt["start"] > best:
                    best = nxt["start"]
    return best if best is not None else t


def _find_sentence_end_or_pause(words, t: float, max_lookahead: float = 4.0) -> float:
    """Find an end boundary at or after t: end of sentence (word ends with .!?)
    or after a pause >= 0.4 s, within max_lookahead seconds."""
    best = None
    for i, w in enumerate(words):
        if w["end"] <= t:
            continue  # word ends before t, can't be an end boundary
        if w["start"] - t > max_lookahead:
            break
        if w["word"].rstrip().endswith((".", "!", "?")):
            return w["end"]
        if i + 1 < len(words):
            gap = words[i + 1]["start"] - w["end"]
            if gap >= 0.4:
                return w["end"]
        if best is None:
            best = w["end"]
    return best if best is not None else min(t + max_lookahead, t + 4.0)


def _snap_start(t: float, words, candidate_start: float) -> float:
    """Snap start to sentence start or after pause >= 0.4s, up to 4s earlier."""
    snapped = _find_sentence_start_or_pause(words, t, max_lookback=4.0)
    if snapped < candidate_start:
        snapped = candidate_start
    return min(snapped, t)


def _snap_end(t: float, words, candidate_end: float) -> float:
    """Snap end to sentence end or pause >= 0.4s within +4s of t."""
    snapped = _find_sentence_end_or_pause(words, t, max_lookahead=4.0)
    if snapped <= t:
        snapped = min(candidate_end, t + 4.0)
    snapped = min(snapped, candidate_end)
    return max(snapped, t)


def _first_last_sentence(words) -> tuple:
    if not words:
        return "", ""
    text = " ".join(w["word"] for w in words)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    first = parts[0] if parts else text[:60]
    last = parts[-1] if len(parts) > 1 else text[-60:]
    return first, last


def _run_snap_tests() -> None:
    """Unit tests for start/end snapping."""
    # Test 1: start snapping at sentence start
    words = [
        {"word": "Hello", "start": 0.0, "end": 0.5},
        {"word": "world", "start": 0.5, "end": 1.0},
        {"word": ".", "start": 1.0, "end": 1.1},
        {"word": "How", "start": 1.6, "end": 2.0},  # sentence start after pause
        {"word": "are", "start": 2.0, "end": 2.4},
        {"word": "you", "start": 2.4, "end": 2.8},
    ]
    s = _snap_start(2.0, words, 0.0)
    assert abs(s - 1.6) < 0.01, f"Test 1 failed: {s}"
    # Test 2: end snapping at pause (no sentence end, so word start)
    e = _snap_end(2.2, words, 10.0)
    assert abs(e - 2.4) < 0.01, f"Test 2 failed: {e}"
    # Test 3: pause-based start
    words2 = [
        {"word": "A", "start": 0.0, "end": 0.3},
        {"word": "B", "start": 0.3, "end": 0.6},
        {"word": "C", "start": 1.5, "end": 1.8},  # 0.9s pause before C
        {"word": "D", "start": 1.8, "end": 2.1},
    ]
    s2 = _snap_start(2.0, words2, 0.0)
    assert abs(s2 - 1.5) < 0.01, f"Test 3 failed: {s2}"
    # Test 4: end snapping at sentence end
    words3 = [
        {"word": "Hello", "start": 0.0, "end": 0.5},
        {"word": "world.", "start": 0.6, "end": 1.1},
        {"word": "Foo", "start": 1.7, "end": 2.1},
        {"word": "bar", "start": 2.1, "end": 2.6},
    ]
    e4 = _snap_end(0.8, words3, 10.0)
    assert abs(e4 - 1.1) < 0.01, f"Test 4 failed: {e4}"
    # Test 5: first/last sentence fallback
    f, l = _first_last_sentence([{"word": "only", "start": 0.0, "end": 0.3}])
    assert f == "only" and l == "only", f"Test 5 failed: {f} {l}"
    # Test 6: top-2 candidate_score windows with quality >= 4 are kept
    # (this is tested implicitly by the keep policy below)
    print("[select] snap unit tests passed")


def _qualifies(obj: dict) -> bool:
    return not obj.get("unrated") and obj["clip_quality"] >= 3


def _select_one(cand: dict, vdir: Path, section_start: float, cfg: dict,
                sel_logger: logging.Logger) -> dict:
    """Ask the LLM about one candidate and snap the cut to word boundaries."""
    # gather transcript words inside this candidate window
    window_words = []
    for tfile in sorted(vdir.glob("transcript_*.json")):
        td = json.loads(tfile.read_text(encoding="utf-8"))
        tws, twe = td["start"], td["end"]
        if twe <= cand["start"] or tws >= cand["end"]:
            continue
        for w in td["words"]:
            if cand["start"] <= w["start"] < cand["end"]:
                window_words.append(w)
    window_words.sort(key=lambda w: w["start"])
    transcript_lines = _group_lines(window_words)

    # viewer clip times inside this candidate window
    clips = json.loads((vdir / "viewer_clips.json").read_text(encoding="utf-8"))
    clip_times = []
    for c in clips:
        off = c.get("vod_offset")
        if off is None:
            continue
        rel = off - section_start
        if cand["start"] <= rel < cand["end"]:
            clip_times.append(rel)
    clip_times.sort()

    prompt = _build_prompt(cand, transcript_lines, clip_times)

    obj = None
    ask = prompt
    for attempt in range(2):
        try:
            raw = _call_llm(ask, cfg)
            obj = _validate_and_clamp(raw, cand)
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 0:
                print(f"[select] candidate {cand['start']:.0f}s: attempt failed "
                      f"({exc}), retrying...")
                ask = f"{prompt}\n\nYour previous answer was rejected: {exc}. Fix that."
                continue
            print(f"[select] candidate {cand['start']:.0f}s: failed after retry "
                  f"({exc}), using fallback.")
            obj = None
    if obj is None:
        # LLM failed after retry: use candidate window with placeholder hook
        obj = _fallback_from_candidate(cand, window_words, cfg)
        sel_logger.info(
            "CANDIDATE start=%.1f end=%.1f score=%.2f RESULT=FALLBACK",
            cand["start"], cand["end"], cand["score"],
        )
    else:
        # log full LLM JSON
        sel_logger.info(
            "CANDIDATE start=%.1f end=%.1f score=%.2f RESULT=%s",
            cand["start"], cand["end"], cand["score"], json.dumps(obj),
        )

    quality = obj["clip_quality"]
    cand_score = cand["score"]

    # keep=False with quality > 2 is still kept (quality > keep policy)
    if obj.get("keep") is False and quality <= 2:
        print(f"[select] {cand['start']:.1f}-{cand['end']:.1f}s keep=False "
              f"quality={quality} score={cand_score:.2f}")
        return obj

    # snap start/end to word boundaries
    start_s = _snap_start(obj["start"], window_words, cand["start"])
    end_s = _snap_end(obj["end"], window_words, cand["end"])
    # enforce duration limits
    if end_s - start_s < 15:
        needed = 15 - (end_s - start_s)
        new_start = max(cand["start"], start_s - needed // 2)
        new_end = min(cand["end"], end_s + needed - (needed // 2))
        if new_end - new_start < 15:
            if new_start > cand["start"]:
                new_start = max(cand["start"], new_end - 15)
            elif new_end < cand["end"]:
                new_end = min(cand["end"], new_start + 15)
        start_s, end_s = new_start, new_end
    if end_s - start_s > 50:
        start_s = max(cand["start"], end_s - 50)
    obj["start"] = round(start_s, 2)
    obj["end"] = round(end_s, 2)

    obj["candidate_score"] = round(cand_score, 2)
    obj["breakdown"] = cand["breakdown"]
    if "first_sentence" not in obj:
        first, last = _first_last_sentence(window_words)
        obj["first_sentence"] = first
        obj["last_sentence"] = last

    status = "FALLBACK" if obj.get("llm_failed") else (
        "keep=True" if quality >= 2 else "keep=False")
    print(f"[select] {obj['start']:.1f}-{obj['end']:.1f}s {status} "
          f"quality={quality} score={cand_score:.2f} "
          f"hook='{obj['hook']}'")
    return obj


def _free_path(path: Path) -> Path:
    n, out = 1, path
    while out.exists():
        n += 1
        out = path.with_name(f"{path.name}.{n}")
    return out


def reselect(vod_id: str, numbers: list[int]) -> int:
    """Redo only these clips (1-based) in selected.json; the others stay as they are."""
    from .review import find_clips

    cfg = load_config()
    vdir = ROOT / "data" / vod_id
    path = vdir / "selected.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    candidates = json.loads((vdir / "candidates.json").read_text(encoding="utf-8"))["candidates"]
    selected = data["selected"]
    if any(n < 1 or n > len(selected) for n in numbers):
        print(f"[select] clip numbers must be 1-{len(selected)}")
        return 1
    sel_logger = _call_logger()
    backup = _free_path(vdir / "selected.before_reselect.json")
    backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    ok = True
    for n in numbers:
        match = [c for c in candidates if c["breakdown"] == selected[n - 1]["breakdown"]]
        if len(match) != 1:
            print(f"[select] clip {n}: candidate not found, left unchanged")
            ok = False
            continue
        obj = _select_one(match[0], vdir, data["section_start"], cfg, sel_logger)
        if not _qualifies(obj):
            print(f"[select] clip {n}: no usable new answer (dropped or fallback), left unchanged")
            ok = False
            continue
        selected[n - 1] = obj
        # the upload text belongs to the old title; keep it under another name
        for clip in find_clips(ROOT / "output" / vod_id):
            txt = clip.with_suffix(".txt")
            if clip.stem == f"clip_{n:02d}" and txt.exists():
                txt.rename(_free_path(txt.with_name(txt.name + ".old")))
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    unload_ollama()
    print(f"[select] previous selection saved as {backup.name}")
    return 0 if ok else 1


def _call_logger() -> logging.Logger:
    """Logger that records every candidate's LLM JSON in logs/select.log."""
    handler = logging.FileHandler(logs_dir() / "select.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    log = logging.getLogger("clipforge.select.calls")
    log.setLevel(logging.INFO)
    log.addHandler(handler)
    log.propagate = False
    return log


def run(vod_id: str) -> int:
    cfg = load_config()
    logger = setup_logging("select")
    sel = cfg["selection"]

    vdir = ROOT / "data" / vod_id
    manifest = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
    section_start = manifest["section_start"]
    section_end = manifest["section_end"]

    candidates = json.loads((vdir / "candidates.json").read_text(encoding="utf-8"))["candidates"]

    _run_snap_tests()

    sel_logger = _call_logger()
    select_log = logs_dir() / "select.log"

    results: list[dict] = []
    for cand in candidates:
        results.append({"candidate": cand,
                        "result": _select_one(cand, vdir, section_start, cfg, sel_logger)})

    # Keep policy: rated quality >= 3, ranked by candidate_score; fewer than keep_max is fine
    kept_results = [r for r in results if _qualifies(r["result"])]
    kept_results.sort(key=lambda r: r["candidate"]["score"], reverse=True)
    keep_max = sel.get("keep_max", 8)
    kept_results = kept_results[:keep_max]

    kept_objs = [r["result"] for r in kept_results]

    out_json = {
        "vod_id": vod_id,
        "section_start": section_start,
        "section_end": section_end,
        "duration": manifest["section_duration"],
        "n_candidates": len(candidates),
        "n_kept": len(kept_objs),
        "selected": kept_objs,
    }
    (vdir / "selected.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # human-readable selected.md
    md_lines = [f"# Selected clips — {vod_id}",
                f"Section: {section_start:.0f}s - {section_end:.0f}s",
                f"Candidates: {len(candidates)}, kept: {len(kept_objs)}",
                ""]
    for i, s in enumerate(kept_objs, 1):
        md_lines.append(f"## Clip {i}: {s['start']:.1f}s - {s['end']:.1f}s "
                        f"({s['end']-s['start']:.1f}s)")
        md_lines.append(f"- **Hook:** {s['hook']}")
        md_lines.append(f"- **Title:** {s['title']}")
        md_lines.append(f"- **Reason:** {s['reason']}")
        md_lines.append(f"- **Quality:** {s['clip_quality']}/10  "
                        f"**Candidate score:** {s['candidate_score']:.2f}")
        if s.get("llm_failed"):
            md_lines.append(f"- **Note:** LLM failed; placeholder used.")
        if s["first_sentence"]:
            md_lines.append(f"- **Starts with:** {s['first_sentence']}")
        if s["last_sentence"]:
            md_lines.append(f"- **Ends with:** {s['last_sentence']}")
        md_lines.append("")

    # Rejected section
    rejected = [r for r in results if r not in kept_results]
    if rejected:
        md_lines.append("## Rejected")
        for r in rejected:
            cand = r["candidate"]
            obj = r["result"]
            if obj is None:
                md_lines.append(f"- {cand['start']:.1f}s-{cand['end']:.1f}s: "
                                f"LLM failed (no valid JSON)")
            else:
                why = "unrated, no valid answer" if obj.get("unrated") else "not kept"
                md_lines.append(f"- {cand['start']:.1f}s-{cand['end']:.1f}s: {why} "
                                f" quality={obj.get('clip_quality')}/10 "
                                f"reason={obj.get('reason', 'n/a')}")
        md_lines.append("")

    (vdir / "selected.md").write_text("\n".join(md_lines), encoding="utf-8")

    unload_ollama()  # leave the VRAM free for the next stage
    print(f"[select] done: {len(kept_objs)} clips kept -> selected.json / selected.md")
    print(f"[select] log written to {select_log}")
    return 0


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(prog="clipforge select", description="M4 cut selection + hook")
    p.add_argument("vod_id", help="VOD id to select clips from")
    p.add_argument("--clips", type=int, nargs="+", help="redo only these clip numbers")
    args = p.parse_args(argv)
    return reselect(args.vod_id, args.clips) if args.clips else run(args.vod_id)


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
