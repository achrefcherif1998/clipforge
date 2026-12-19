# ClipForge

Automated CaseOh Twitch VOD → YouTube Shorts pipeline (Windows, RTX 5060).

**Start every session by reading `HANDOVER.md` (current status, decisions, rules, what's next), then `PLAN.md` (original spec).**

Run commands with: `.venv\Scripts\python.exe -m clipforge <command> <vod_id>`
Check work with: `.venv\Scripts\python.exe -m clipforge verify <vod_id>` (exit 0 = pass). Paste its raw output in reports.

Hard rules:
- Ground truth = the final files in `output/<vod_id>/`. Never claim a fix works without verify output or looking at a still.
- Never edit hooks/titles/selections to make a test pass.
- Never delete user data; rename or move instead. Commit to git after every passing step.
- Only one GPU model in VRAM at a time (whisper or Ollama).
- When a milestone is finished, update `HANDOVER.md` (status, decisions, what's left).
