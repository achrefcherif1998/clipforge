# ClipForge — Handover (status at end of M8, 2026-12-18)

Read this file and `PLAN.md` before doing anything. `PLAN.md` is the original spec;
this file records what was actually built, the decisions taken, and what is left.

## 1. What the project does
Turns a CaseOh (`caseoh_`) Twitch VOD into ready-to-upload YouTube Shorts:
facecam on top, gameplay below, hook text, word-by-word karaoke captions, zooms,
sound effects, and loudness normalization. A human reviews the clips, then uploads them.

Machine: Windows, RTX 5060 (8 GB VRAM), Python 3.14 venv at `C:\ClipForge\.venv`,
ffmpeg 9.1 essentials build at `C:\ffmpeg\bin` (has NVENC, libass, loudnorm, alimiter).

## 2. Pipeline and commands (all done unless marked)
Run with `.venv\Scripts\python.exe -m clipforge <command> <vod_id>`:

| Stage | Command | Module | Output |
|---|---|---|---|
| M0 env check | `doctor [--deep]` | doctor.py | console |
| M1 fetch | `fetch [vod_id]`, `calibrate <id>` | fetch.py, twitch_api.py, calibrate.py | `data/<id>/vod.mp4, chat.json, viewer_clips.json, manifest.json` |
| M2 score | `score <id> [--shift 8] [--plot]` | score.py | `signals.csv, candidates.json, signals.png` |
| M3 transcribe | `transcribe <id>` | transcribe.py | `transcript_<n>.json` |
| M4 select | `select <id>` | select.py | `selected.json, selected.md` |
| M5–M7 render | `render <id>` | render.py, captions.py, hookfit.py, finalize.py | `output/<id>/clip_XX.mp4`, `raw/`, `stills/`, `data/<id>/clip_XX.ass` |
| finalize audio | `finalize <id>` (render calls it automatically) | finalize.py | updates `clip_XX.mp4` in place |
| check | `verify <id>` → exit 0 only if all pass | verify.py | PASS/FAIL table |
| M8 review | `review <id>`, `approve <id> 1 3`, `reject <id> 2` | review.py | `output/<id>/review.html`, `clip_XX.txt`, `approved/`, `rejected/` |
| cleanup | `cleanup <id> [--yes]` | cleanup.py | lists `vod.mp4`, `audio16k.wav`; `--yes` moves them to `trash/` |
| redo picks | `select <id> --clips 2 6` | select.py | replaces only those entries (backup kept) |
| M8 one-click | `all [<id>] [--full] [--open]`, or `run.bat` | pipeline.py | `data/state.json`, `logs/all_*.log` |

Test VOD used so far: **2960051141**, section 12999–14199 s (20 min), 8 clips. Its last
`verify` run: **ALL CHECKS PASSED** (−14.6 to −14.9 LUFS, TP ≈ −1.95 dBTP, all hooks fit).

## 3. Key decisions (don't undo these without a reason)
- **Layout** (`config.yaml` → `layout.presets.default`): facecam crop `{x:0,y:160,w:400,h:267}` → 1080×720 top band;
  gameplay crop `{x:474,y:0,w:972,h:1080}` → 1080×1200. Light `eq` + `unsharp` on facecam. The center crop cuts the game HUD (accepted).
- **Scoring**: 4 signals (chat rate, emotes, audio, viewer clips weighted by log views), robust z-score clamped to [−3, +5],
  `min_score 0.5`, `min_gap_s 60`, chat shifted 8 s earlier. Twitch **muted segments** and digital silence → audio=0, windows unusable.
  Validation: top-5 most-viewed viewer clips 4/5 hit vs 20 % baseline. Without viewer clips: 2/5 (40 %), so the system leans on viewer clips.
- **Transcription**: faster-whisper `large-v3`, cuda/float16, VAD threshold 0.3 / min silence 1000 ms (lower thresholds recover shouting).
  Only candidate windows ±45 s are transcribed. **Only one model in VRAM at a time** (unload Ollama before whisper and vice versa).
- **Selection (LLM)**: local Ollama `gemma4:12b-it-q4_K_M`, num_ctx 8192, think off, line-level transcript, ~4 s per call.
  Ranking is by **candidate_score** (engagement data); the LLM only picks cut points, hook and title. Drop only if clip_quality ≤ 2.
  Start/end are snapped to sentence boundaries or pauses ≥ 0.4 s. If no hook comes back, retry once with a hook-only prompt, else `NEEDS_HOOK`.
  Ollama cloud models (`gpt-oss:*-cloud`) return HTTP 402 (paid), so they're unused.
- **Captions** (`captions.py`): ASS with PlayRes 1080×1920, UPPERCASE, 2–3 words/line, karaoke `\kf` (yellow = spoken, white = upcoming),
  at `\an5\pos(540,768)` (the seam). Font **Montserrat ExtraBold**; the ASS Fontname must be the font *name*, via `hookfit.ass_font_name()`.
- **Hook**: top of the frame `\an8\pos(540,153)`, opaque box (BorderStyle 3), pop-in animation, 1 or 2 lines.
  Size is fitted by **rendering with libass on a green canvas** and measuring the bbox (`hookfit.fit_hook`, target ≤ 960 px), then written as `\fs<size>`.
- **Effects** (render.py): zooms on audio peaks ≥ 6 dB above the clip's median, ≥ 4 s apart, max 3, gameplay layer only.
  SFX in `assets/sfx` (licenses in `assets/sfx/LICENSES.md`): whoosh at start, hit at the loudest peak, keyword ding (max 2). amix `normalize=0`.
- **Loudness** (`finalize.py`): runs on the delivered file. Measure → `volume` → 4× oversampled `alimiter` (level disabled) → re-measure, iterating.
  Target −14 ±1 LUFS, TP ≤ −1 dBTP. The untouched render is kept in `output/<id>/raw/`, plus a `.finalized.json` stamp, so it can be re-run.
- **Flags** (review aids only): `PAUSE_MENU` (template match, `pause_menu_template.png`, threshold 0.998, likely overfit) and `DARK` (gameplay luma < 35 in the first 2 s).

## 4. Rules for whoever continues (learned the hard way)
1. **Ground truth is the final files.** Never report "done" from log lines or intermediate values. Run `clipforge verify` and paste its raw output.
2. **Never edit content** (hooks, titles, selections) to make a test pass.
3. **Never delete user data.** Rename or move instead (e.g. `output/<id>` → `output/<id>_old`). Commit to git after every passing step.
4. Look at rendered stills yourself (Read the PNG) before claiming visual fixes work.
5. Keep reports short and accurate: what changed, the measured result, what's still failing.

## 5. M8 notes
Acceptance run on VOD **2961812377** (full, 4 h 4 m): `run.bat` produced 8 clips; after one fix (below) `verify` passes 8/8.
- Runtimes: fetch 687 s, score 44 s, transcribe 173 s, select 256 s, render 190 s, verify 15 s (about 23 min).
- Disk: `data/<id>` 13.6 GB (vod.mp4 13 GB), `output/<id>` 0.6 GB. Nothing is cleaned up automatically.
- `fetch.mode: full` in config.yaml is the default; `section` restores the best-20-minutes mode.
- `all` runs each stage in its own process, resumes from `data/state.json`, and renames earlier results aside before re-running a stage.
  A finished VOD is only re-verified, even if its vod.mp4 has been deleted.
- Fix: `finalize.py` allowed 6 loudness passes; a very quiet clip (-24.5 LUFS) needs 7. Now 12.
- The first run.bat pass therefore ended with verify FAILED on clip_01; it was re-finalized by hand, then run.bat re-run.
  A second brand-new VOD has not been run since the fix.
- Captions (2026-12-18): a new line at a pause > 0.6 s, at 3 words or at 2.5 s; line ends <= 0.3 s after its last word and
  never overlaps the next; a word > 1.5 s is cut to its last 0.8 s. `verify` fails lines > 3 s or starting > 0.2 s off.
  `.ass` files rendered before this (VOD 2960051141) fail the new check until re-rendered.
- NO_FACECAM (facecam.py): flags a clip when >= 10 % of frames (one per 2 s) don't match `assets/facecam_ref.png`.
  Re-make that image if the facecam box or the room changes.
- Tests: `.venv\Scripts\python.exe -m unittest discover tests`.
- `output/2961812377_before_fixes` holds the clips from before the caption fix.
- M7 debug leftovers are in `scratch/`. `output/2960051141_prehousekeeping` is a backup of the M7 clips.

## 6. What's left

### Transcription and selection (changed 2026-12-18)
- VAD is off (`vad_filter: false`, `condition_on_previous_text: false`): under loud game audio VAD kept 3 words in a
  2-minute range that has ~50. Segments with no_speech > 0.6 AND logprob < -0.7 are dropped (tuned on one invented
  "Thanks for watching!", so watch for others). This replaces the VAD settings in section 3.
- Only clips the LLM actually rated >= 3 are kept; fallback placeholders are "unrated" and excluded. Fewer than 8 is fine.
- `all <id> --redo <stage>` re-runs a stage and everything after it.
- VOD 2960051141 still uses its old VAD transcripts (only re-rendered).

### Open points
- NO_FACECAM only flags; the layout does not switch for full-screen scenes (clips 2 and 3 of 2961812377).
- render.py rewrites selected.md: its "Candidates" count is wrong and the Rejected list is lost.

### M9 — Upload (later)
YouTube Data API `videos.insert` (OAuth) from `approved/`, 2–3 per day, staggered. Unaudited API projects can only upload
**private** videos, so apply for the audit early or publish by hand first.

### Backlog / known weak spots
- Hook quality is mediocre ("CaseOh loses it at the chaos"); improve the prompt or model later, using retention data.
- Scoring depends heavily on viewer clips (fine for CaseOh); improve the other signals later.
- PAUSE_MENU threshold 0.998 is probably overfit to clip_04.
- Layout presets per game, since the HUD gets cut; re-run `calibrate` when his overlay changes.
- After the first ~20 uploads: keep `feedback.csv` (views, % viewed) and retune scoring weights and hook prompts.
- Compliance before posting: check CaseOh's clipping policy or join a paid campaign (Whop/Vyro), credit him in every description,
  and avoid segments with copyrighted music. YouTube's Oct-2026 Shorts update downranks barely edited reposts.
