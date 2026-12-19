---
name: project-kickoff-plan
description: Use when starting a new multi-step software or automation project: research constraints, write PLAN.md with testable milestones, set up the environment, sessions and handover files.
---

# Project kickoff and plan

How to start a project so it ships fast and clean. Derived from the ClipForge build (VOD -> Shorts pipeline).

## 1. Research the hard constraints FIRST
Before designing, look up current rules that can kill or reshape the product, with sources:
- Platform policies (e.g. YouTube reused/inauthentic content, Shorts originality ranking).
- API access and audits (e.g. TikTok Content Posting API: unaudited apps post private only; YouTube API projects private-only until audited).
- Account requirements (business/creator accounts, region-specific verification).
- Free-tier limits of tools (e.g. Buffer free: 1 YouTube Short per day).
- Monetization reality (real rates, thresholds).
Put findings in PLAN.md under "Constraints". Prefer approved third-party tools over building against audited APIs.

## 2. PLAN.md with testable milestones
- Split into milestones M0..Mn, each one CLI command / stage reading the previous stage's files from disk (re-runnable, skips done work).
- Every milestone gets an Acceptance checklist measured ON THE FINAL OUTPUT of that stage, with numbers (e.g. "-14 ±1 LUFS measured on the delivered mp4", "hook bbox within 40 px of edges").
- Avoid circular metrics: never validate with the same data used as an input signal; add an ablation and a random baseline.
- All settings in one config file; secrets in .env (never in chat or code).
- M0 = environment doctor: versions, GPU really computing (time a real workload, not just "device visible"), every binary/filter/codec needed, every asset path in config exists.

## 3. Environment checklist
- Pin Python version and library builds that match the hardware (e.g. CUDA 12.8+ for RTX 50xx).
- One GPU model in VRAM at a time; set context sizes and timeouts for local LLMs (num_ctx, num_predict, think off) and benchmark seconds/call.
- Windows: pathlib everywhere, full binary paths in config, escape paths in ffmpeg filters.
- Permission rules for agents: `Bash(<command prefix>:*)` per safe command (python -m <pkg>, ffmpeg, git add, git commit), added before long runs.

## 4. Working loop
- Builder agent implements ONE milestone, then stops at its acceptance checklist.
- A separate reviewer (fresh context) checks the real files: measures, opens stills, reads outputs. Builder never grades itself.
- Send precise fix prompts: observed fact (with measurement) -> cause -> required fix -> required proof.
- git commit after each passing milestone.

## 5. Sessions and handover
- Fresh session per milestone or whenever quality drops.
- Keep `CLAUDE.md` (auto-loaded: hard rules + "read HANDOVER.md first") and `HANDOVER.md` (status, commands, key decisions, rules learned, what's left). Update HANDOVER at the end of every milestone.
- Keep the project root clean: debug files go to `scratch/`.

## 6. Human checkpoints
- The user reviews real outputs (e.g. watches clips on a phone with sound) before scaling up. Batch their feedback into one fix round.
