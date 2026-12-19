@echo off
REM Installs the ClipForge-retrospective skills and global rules for Claude Code.
set SRC=%~dp0
set DST=%USERPROFILE%\.claude
if not exist "%DST%\skills" mkdir "%DST%\skills"
for %%S in (verified-delivery project-kickoff-plan media-pipeline-qa) do (
  if not exist "%DST%\skills\%%S" mkdir "%DST%\skills\%%S"
  copy /Y "%SRC%skills\%%S\SKILL.md" "%DST%\skills\%%S\SKILL.md" >nul
  echo Installed skill %%S
)
findstr /C:"Global rules (from the ClipForge retrospective)" "%DST%\CLAUDE.md" >nul 2>&1
if errorlevel 1 (
  type "%SRC%CLAUDE-global.md" >> "%DST%\CLAUDE.md"
  echo Added global rules to %DST%\CLAUDE.md
) else (
  echo Global rules already present in %DST%\CLAUDE.md
)
echo Done. Restart Claude Code to load the skills.
pause
