
# Global rules (from the ClipForge retrospective)
- Ground truth = the final output files. Never report "done" from logs or intermediate values; run the project's check/verify command and paste its raw output. No check yet? Build one that tests final outputs and exits non-zero on failure.
- Every fallback logs a WARNING. Never default a measured value to its target. Validate config paths and assets at startup.
- Never edit content, data or test expectations to make a check pass.
- Never delete user data: rename or move it. git init early; commit after every passing step.
- Visual work: look at a rendered still before claiming it's fixed.
- Reports: what changed, measured numbers, what still fails. No unverified claims.
- Session degrading (hours long, contradictions, repetition): write STATUS/HANDOVER notes and continue in a fresh session.
- Skills available: verified-delivery (every build task), project-kickoff-plan (new projects), media-pipeline-qa (ffmpeg/subtitles/Whisper/loudness).
