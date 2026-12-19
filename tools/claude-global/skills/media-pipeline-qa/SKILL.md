---
name: media-pipeline-qa
description: Use when building or fixing video/audio pipelines with ffmpeg, ASS subtitles/libass, Whisper transcription or loudness normalization, to avoid known pitfalls and verify output.
---

# Media pipeline QA (ffmpeg, libass, Whisper)

Pitfalls that cost hours in the ClipForge project, with the fix and how to verify.

## Loudness (Shorts/TikTok target -14 LUFS, true peak <= -1 dBTP)
- Normalize as the LAST step, on the delivered file: measure (`loudnorm print_format=json`, parse input_i/input_tp from stderr) -> `volume=<target - I>dB` -> `aresample=192000,alimiter=limit=<lin>:level=disabled,aresample=48000` -> re-encode audio only, `-c:v copy` -> re-measure, iterate (lower limit 0.5 dB if TP too high, add gain if I too low).
- `alimiter` default `level=true` re-raises output after limiting: disable it. Limit is per-sample: oversample for true peak.
- `amix` default `normalize=1` lowers levels: use `normalize=0`.
- Keep the raw render (e.g. `raw/`) so the step is repeatable.
- Verify by measuring the final files, never from the pipeline's own log line.

## ASS subtitles / libass
- Header: `PlayResX/PlayResY` = output size (else positions scale from 384x288), `ScaledBorderAndShadow: yes`.
- `WrapStyle: 2` means NO wrapping: split lines yourself with `\N`.
- `Fontname` must be the font's NAME (e.g. "Montserrat ExtraBold"), not a file name; otherwise libass silently uses a fallback font. Check the font file path in config exists.
- Position with `\an5\pos(x,y)` / `\an8\pos(x,y)`; apply a fitted size with `\fs<n>` in the event (a style size alone is not the fitted size).
- Karaoke: PrimaryColour = highlighted, SecondaryColour = upcoming; `\kf` per word = next_word.start - word.start so pauses are covered; don't double-escape backslashes in the file.
- Group caption lines by pauses (>0.6 s), not word count only; max ~2.5 s per line; no line overlaps.
- Measure text width by rendering with libass on a solid green canvas and taking the bbox of non-green pixels (includes outline/box). Fit, then verify the same way.
- Keep text in the platform safe zone (Shorts: nothing below ~1500/1920 px, keep off the right edge).

## Whisper transcription
- VAD can discard real speech under loud game audio. Compare word counts with and without VAD on sample ranges; streamer content often needs `vad_filter=False` + `condition_on_previous_text=False`.
- Filter hallucinations: blocklist ("Thanks for watching", "Subscribe", "Subtitles by"), drop high `no_speech_prob` segments, drop looping repeats.
- Clamp implausible word durations (> 1.5 s -> start = end - 0.8 s).
- Merge tokens starting with an apostrophe into the previous word.
- Transcribe only the windows you need; load the model once; one GPU model in VRAM at a time.

## Rendering / layout
- Check crops and layout on 3+ still frames (`ffmpeg -ss T -i in -frames:v 1`) before encoding everything; build contact sheets for review.
- Flag frames where an expected element (facecam) is missing; provide a fallback layout.
- Twitch VODs have muted segments (Helix `muted_segments`): treat as unusable, audio signal 0.
- Prefer time-based `crop`/`scale` expressions for zooms over `zoompan` on video.

## Verify command (always)
One command that checks the final files and exits non-zero: loudness + true peak, text fit, caption timing (no line > 3 s, starts within 0.2 s of its first word), file freshness vs inputs.
