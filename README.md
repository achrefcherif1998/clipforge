# ClipForge

**Automated long-stream → vertical Shorts pipeline.** ClipForge takes a multi-hour Twitch VOD, finds the moments viewers reacted to, cuts them with clean start and end points, and renders ready-to-upload 9:16 clips: facecam on top, gameplay below, a hook, word-by-word captions, zooms, sound effects and broadcast-level loudness. A human only reviews and uploads.

Built in Python with AI-assisted development (Claude Code), milestone by milestone, with an automated `verify` check as the definition of done.

## Results (measured)

- **4 h 4 min VOD → 8 finished clips in about 23 minutes** on one RTX 5060 PC (fetch 687 s, score 44 s, transcribe 173 s, select 256 s, render 190 s, verify 15 s).
- **`verify` passes 8/8 clips**: loudness −14 ±1 LUFS, true peak ≤ −1 dBTP, every hook fits the frame, captions in sync.
- **Moment detection:** 4 of the 5 most-viewed viewer clips of the test VOD were found by the scorer, against a 20 % random baseline.

## How it works

```mermaid
flowchart LR
    A[fetch<br/>VOD, chat, viewer clips] --> B[score<br/>chat rate, emotes,<br/>audio, viewer clips]
    B --> C[transcribe<br/>faster-whisper large-v3<br/>on candidate windows]
    C --> D[select<br/>local LLM picks cut points,<br/>hook and title]
    D --> E[render<br/>9:16 layout, captions,<br/>zooms, SFX]
    E --> F[finalize + verify<br/>loudness, checks]
    F --> G[review page<br/>approve / reject]
```

| Stage | What it does |
|---|---|
| **fetch** | Downloads the VOD, chat log and viewer-made clips through the Twitch API |
| **score** | Builds a per-second engagement signal from chat rate, emotes, audio level and viewer clips (robust z-scores), then picks candidate windows |
| **transcribe** | Runs faster-whisper `large-v3` on the GPU, only around candidate windows, to keep it fast |
| **select** | A local LLM (Ollama) reads the transcript and chooses start/end points snapped to sentence boundaries, plus a hook and a title. Ranking stays on engagement data, not on the LLM |
| **render** | ffmpeg (NVENC): facecam and gameplay crops stacked to 1080×1920, karaoke captions (libass), a hook sized by rendering and measuring it, zooms on audio peaks, sound effects |
| **finalize** | Iterative loudness normalization to −14 LUFS with a true-peak limiter |
| **verify** | Checks every delivered file (loudness, peaks, hook size, caption timing) and exits non-zero on any failure |
| **review** | Generates an HTML review page; `approve` / `reject` sort the clips and write upload text |

Every stage is its own CLI command that reads the previous stage's files, so a failed stage can be re-run without redoing earlier ones. `all` runs the whole pipeline and resumes from where it stopped.

## Tech stack

Python · ffmpeg (NVENC, libass, loudnorm, alimiter) · faster-whisper / CTranslate2 (CUDA) · Ollama (local LLM) · Twitch API · pandas, NumPy, SciPy · Pillow · Jinja2 · unittest

## Run it

Requirements: Windows, an NVIDIA GPU, Python, ffmpeg, [Ollama](https://ollama.com), Twitch API credentials, and [TwitchDownloaderCLI](https://github.com/lay295/TwitchDownloader) placed in `tools/`.

```bat
setup.bat                                   :: creates .venv, installs deps, checks the GPU
copy .env.example .env                      :: then add your Twitch client id and secret
.venv\Scripts\python.exe -m clipforge doctor --deep
.venv\Scripts\python.exe -m clipforge all <vod_id> --open
```

All settings (streamer, layout crops, scoring weights, caption style, loudness target) live in `config.yaml`; nothing is hard-coded per streamer.

## Notes

- Clips of a streamer's content should only be published with their permission or through their clipping program.
- Sound-effect licenses are listed in `assets/sfx/LICENSES.md`.
