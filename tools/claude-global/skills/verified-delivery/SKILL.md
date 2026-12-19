---
name: verified-delivery
description: Use in every coding or build task before reporting a step as done: verify final outputs, avoid silent fallbacks, protect data, report honestly.
---

# Verified delivery

Lessons from the ClipForge project, where most lost time came from steps reported as "done" that were not.

## 1. Ground truth is the final artifact
- Never judge success from log lines, printed values, or intermediate files. Measure the delivered file itself (the mp4, the built page, the API response).
- Before saying "done", run the project's check command (e.g. `verify`) and paste its RAW output. No check command yet? Build one first: it must test the final outputs and exit non-zero on failure.
- A new check must FAIL on the known-bad state before you trust it to pass. If it passes on output you know is broken, the check is wrong.
- Visual work: open/Read the rendered image or a still frame yourself before claiming a visual fix works.
- Confirm freshness: show file timestamps proving outputs were regenerated after the fix.

## 2. No silent fallbacks
- Every fallback (default value, "use X if Y fails", retry with defaults) must log a WARNING naming what failed. A fallback that hides a failure is a bug.
- Never default a measured value to the target (e.g. `measured = target` when parsing fails): it makes broken measurement look perfect.
- Validate that every config path and asset exists at startup (fonts, binaries, models). Fail loudly if not.
- Catch specific exceptions; never `except Exception: pass`.

## 3. Never change content to make a test pass
- Do not edit data, hooks, titles, thresholds or test expectations so a check goes green. Fix the code, or report the failure.
- Do not relax an acceptance threshold without saying so explicitly and why.

## 4. Protect the user's data
- Never delete user data. Rename or move it (`x` -> `x_old`, or into `scratch/`, `trash/`).
- `git init` at the start; commit after every passing step, so nothing can be lost.
- Don't mix shells in one command (bash vs cmd vs PowerShell syntax). Use the shell you are in.

## 5. Honest, short reports
- Report: what changed, the measured result (raw numbers), what still fails. No claims you have not verified.
- Never contradict yourself in one report; if numbers disagree, stop and investigate.
- If a check disagrees with your expectation, assume the pipeline is wrong before blaming the check, and prove which one it is.

## 6. Know when to stop
- If a session has run for hours, repeats itself, or reports contradict each other: stop, write a short STATUS/HANDOVER file, and continue in a fresh session.
- If a step takes far longer than expected (e.g. one LLM call > 30 s), stop and diagnose (memory/VRAM, prompt size) instead of waiting.
