# ClipForge — Automated Streamer Clipping Pipeline

**Goal:** Turn a CaseOh Twitch VOD into ready-to-upload 9:16 Shorts automatically: facecam on top, gameplay below, a hook, word-by-word captions, zooms and sound effects. A human only reviews the clips and uploads them.

**Target machine:** Windows, NVIDIA RTX 5060 (Blackwell: needs CUDA 12.8+ builds), project root `C:\ClipForge`.
**Build tool:** Claude Code, one milestone at a time. After each milestone, stop and get it reviewed against its **Acceptance** checklist before moving on.

---

## 0. Ground rules for the build

- Python 3.11, a virtual env at `C:\ClipForge\.venv`.
- Each stage is a separate CLI command that reads the previous stage's output files from disk. If a stage fails, re-running it must not redo earlier stages.
- Every setting lives in `config.yaml`. Nothing is hard-coded per streamer.
- Log to `logs/<vod_id>.log`. `data/state.json` records which VODs and stages are done.
- No secrets in code. Keep them in `.env` (`TWITCH_CLIENT_ID`, `TWITCH_CLIENT_SECRET`, optional `LLM_API_KEY`) and add `.env` to `.gitignore`.
- Windows paths: use `pathlib` everywhere, and point to ffmpeg through `config.yaml`.

## Folder layout

```
C:\ClipForge
├─ PLAN.md
├─ config.yaml
├─ .env                  (not committed)
├─ setup.bat             (creates venv, installs deps, checks GPU)
├─ run.bat               (full pipeline for latest VOD)
├─ clipforge\
│  ├─ __main__.py        (CLI: fetch | score | transcribe | select | render | review | all)
│  ├─ fetch.py  score.py  transcribe.py  select.py  render.py  review.py
│  ├─ captions.py  effects.py  twitch_api.py  llm.py  util.py
├─ assets\
│  ├─ sfx\               (whoosh.wav, hit.wav, boom.wav, ding.wav … ~10 files)
│  └─ fonts\             (bold caption font, e.g. Montserrat ExtraBold / Komika)
├─ data\<vod_id>\
│  ├─ vod.mp4  audio16k.wav  chat.json  viewer_clips.json
│  ├─ signals.csv  candidates.json  transcript_<n>.json  selected.json
├─ output\<vod_id>\      (final clips + .txt with title/description/hook)
│  └─ approved\  rejected\
└─ logs\
```

## config.yaml (initial shape)

```yaml
streamer:
  login: caseoh_
  platform: twitch
paths:
  ffmpeg: C:/ffmpeg/bin/ffmpeg.exe
  ffprobe: C:/ffmpeg/bin/ffprobe.exe
layout:                     # source is 1920x1080; boxes in source pixels
  facecam: {x: 0, y: 0, w: 480, h: 270}      # CALIBRATE in M1
  gameplay: {x: 240, y: 0, w: 1440, h: 1080} # region to keep from the game
  output: {w: 1080, h: 1920, fps: 30}
  facecam_height: 640       # top band height in output; gameplay fills the rest
scoring:
  window_s: 30
  step_s: 5
  weights: {chat_rate: 0.3, emotes: 0.2, audio: 0.2, viewer_clips: 0.3}
  emotes: [KEKW, LUL, OMEGALUL, LMAO, Pog, PogChamp, ICANT, Clap, "😂"]   # extend with his channel emotes
  min_gap_s: 90             # minimum spacing between candidates
  top_n: 15
selection:
  llm: ollama               # ollama | api
  ollama_model: qwen3:14b   # whatever is installed; must return valid JSON
  clip_min_s: 15
  clip_max_s: 50
  keep_max: 8               # final clips per VOD
render:
  encoder: h264_nvenc
  bitrate: 12M
  loudness_lufs: -14
  hook_seconds: 2.5
  zoom: {max: 1.18, ease_s: 0.25, trigger: audio_peak}
captions:
  words_per_line: 3
  font: assets/fonts/Montserrat-ExtraBold.ttf
  size: 78
  highlight_color: "&H0000FFFF"   # ASS BGR, yellow
  y_position: 0.62                # fraction of output height (just below the seam)
sfx:
  rules:
    - {on: clip_start, file: whoosh.wav, gain_db: -6}
    - {on: loudest_peak, file: hit.wav, gain_db: -4}
    - {on: keyword, words: ["what", "no way", "bro"], file: ding.wav, gain_db: -8, max_per_clip: 2}
```

---

## Milestones

### M0: Environment and GPU check
- `setup.bat` creates the venv and installs: `yt-dlp`, `requests`, `pyyaml`, `python-dotenv`, `numpy`, `pandas`, `faster-whisper`, `soundfile`, `scipy`, `jinja2`.
- Install a recent ffmpeg build with NVENC (gyan.dev "full" build). Also install TwitchDownloaderCLI.exe into `tools\`.
- Write `clipforge doctor`, which prints: the Python version, ffmpeg version, whether ffmpeg lists `h264_nvenc`, whether CUDA is visible to CTranslate2, whether Ollama is reachable and which models it has, and whether the Twitch credentials work.
- **Known risk:** RTX 50-series GPUs need CUDA 12.8+. If faster-whisper/CTranslate2 can't use the GPU, fall back to `openai-whisper` with PyTorch `cu128` wheels, or to CPU with the `small` model. Record which path was chosen.

**Acceptance:** `clipforge doctor` reports all green, or names the exact fallback in use. A 10-second test encode with `h264_nvenc` succeeds.

### M1: Fetch and layout calibration
- `twitch_api.py`: get an app token through client credentials, look up the user ID by login, then fetch the latest archive VODs (`/helix/videos?type=archive`) and the viewer clips for that VOD's time range (`/helix/clips?broadcaster_id&started_at&ended_at`). Save `vod_offset`, `view_count` and `duration` for each clip.
- Download the VOD with yt-dlp at 1080p; resume if interrupted. Download chat with TwitchDownloaderCLI to `chat.json`.
- `clipforge calibrate <vod_id>` saves 3 frames (10%, 50%, 90% of the VOD) as PNGs with a pixel grid overlay, so the facecam and gameplay boxes can be read off and written into `config.yaml`.

**Acceptance:** for one real VOD, `vod.mp4`, `chat.json` and `viewer_clips.json` exist. The calibration PNGs exist, and the facecam box in the config matches the camera position on all 3 frames.

### M2: Moment scoring
- Extract audio to a 16 kHz mono WAV with ffmpeg.
- Compute four signals per window (`window_s`/`step_s`):
  - `chat_rate`: messages per second
  - `emotes`: count of the configured emotes
  - `audio`: RMS loudness, as dB above the rolling median (to catch sudden yelling)
  - `viewer_clips`: number of viewer clips overlapping the window, weighted by log(view_count)
- Normalize each signal with a robust z-score over the whole VOD, then compute the weighted sum. Shift the chat signal **~5–8 s earlier**, because chat reacts after the moment happens.
- Peak picking: keep the top N windows that are at least `min_gap_s` apart. Write `signals.csv` and `candidates.json` (start, end, score, per-signal breakdown).

**Acceptance:** at least 70% of the 5 most-viewed viewer clips fall inside a top-15 candidate. `signals.csv` can be plotted (add a `--plot` flag that saves a PNG).

### M3: Transcription (candidates only)
- Transcribe only each candidate's window ±45 s, not the whole VOD (much faster). Use faster-whisper `large-v3` (or `medium` if VRAM is tight) with `word_timestamps=True` and VAD on.
- Save `transcript_<n>.json` with words and their times, relative to the VOD.

**Acceptance:** 15 candidates are transcribed in a few minutes on the GPU. Spot-check 3: the word timings are within ±0.3 s of the audio.

### M4: Cut selection and hook (LLM)
- For each candidate, send the LLM the transcript with timestamps, the signal breakdown and the rules. Require **strict JSON** back:
  `{keep: bool, start: s, end: s, hook: "≤6 words, no clickbait lies", title: "≤60 chars", reason: "…"}`
- Validate in code: check the length limits and that start and end fall inside the window. Snap start and end to word boundaries or silence gaps, never mid-word. Retry once if the JSON is invalid.
- Rank by score × keep and keep the top `keep_max`. Write `selected.json`.

**Acceptance:** every selected clip starts and ends cleanly (no cut-off words), lasts 15–50 s, and has a hook that matches what actually happens in the clip.

### M5: Layout render (no effects yet)
- One ffmpeg `filter_complex` per clip: crop the facecam box, scale it to 1080×`facecam_height`, crop the gameplay box, scale and crop it to fill the remaining height, then `vstack`. Add a thin separator line if desired.
- Normalize audio with `loudnorm` to −14 LUFS. Encode with `h264_nvenc` at 30 fps, 1080×1920, `yuv420p`, `+faststart`.

**Acceptance:** the clips play on a phone, the facecam isn't stretched (aspect ratio kept, cropped instead of squashed), the gameplay is readable, and each clip renders in about 1× real time or faster.

### M6: Captions and hook overlay
- `captions.py` builds an `.ass` subtitle file: 2–3 words per line, karaoke highlight on the current word, bold font with a thick outline, placed just under the seam.
- The hook is a separate ASS event shown for the first `hook_seconds`, large, at the top of the gameplay area, with a pop-in animation (`\t` scale).
- Burn the subtitles in with ffmpeg's `subtitles=` filter (escape Windows paths correctly).

**Acceptance:** the captions stay in sync throughout, no line overflows the frame width, and the hook is readable at a glance in 1 second.

### M7: Effects (zooms and sound effects)
- **Zooms:** find audio peaks inside the clip, at most 1 every 4 s. Apply a time-based `crop` expression on the gameplay layer (and optionally the facecam): ease up to `zoom.max` and back over `ease_s`. Avoid `zoompan` on video because it is slow and jittery.
- **SFX:** generate events from the rules (clip start, loudest peak, keyword hits from the transcript). Mix them in with `adelay` + `amix`, limit each to `max_per_clip`, and duck them under speech so they never drown out the streamer.
- Put all effect parameters in the config and add a `--no-fx` flag for A/B comparisons.

**Acceptance:** effects feel deliberate, not random (at most ~3 zooms and ~3 SFX in a 30 s clip). There are no audio clipping spikes, and rendering stays about 1× real time or faster.

### M8: Review and one-command run
- `clipforge review <vod_id>` builds `output\<vod_id>\review.html`: a grid of the clips with their hook, title, score and reason. Approve or reject by moving files into `approved\` or `rejected\` (optional later: a tiny local Flask app with buttons).
- `run.bat` runs: check for a new VOD → fetch → score → transcribe → select → render → review. It's safe to re-run. Optionally schedule it daily with Windows Task Scheduler.
- Each clip gets a `.txt` next to it containing the title, a description template that credits CaseOh with a channel link, and hashtags.

**Acceptance:** a new VOD becomes 6–8 reviewed-ready clips from one double-click, with no manual steps in between.

### M9 (later): Upload
- YouTube Data API `videos.insert` with OAuth, run from the `approved\` folder on a schedule (staggered, e.g. 2–3 a day).
- **Note:** an unaudited API project can only upload **private** videos. Apply for the audit early, or publish by hand until it's approved.
- Optionally cross-post to TikTok and Reels later through their official APIs or a scheduler.

---

## Quality targets (tune after the first 20 uploads)
- Hook in the first 1 s. Average view duration ≥ 70% on Shorts.
- Retune the M2 weights and the M4 prompt using retention data. Keep a `feedback.csv` (clip id, views, % viewed) to feed back in.

## Compliance checklist
- [ ] Confirm CaseOh's clipping policy (Discord/stream rules) or join a paid campaign before posting.
- [ ] Credit him in every description.
- [ ] Every clip has its own hook, cut points and edits (this is what counts as original under YouTube's Oct 2026 Shorts update).
- [ ] Never include copyrighted music played on stream; skip or mute those segments.

## Review loop
After each milestone, the Claude chat session can read `C:\ClipForge` directly and check:
the code against this plan, the logs, `candidates.json`/`selected.json`, and sample frames from the rendered clips (layout, captions, zoom).
