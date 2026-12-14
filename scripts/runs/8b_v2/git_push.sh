#!/bin/bash
# Commit the given paths and push retrain_8b; one git writer at a time (flock), token redacted.
# Usage: git_push.sh "<message>" path...
set -euo pipefail
cd /workspace/stuff_writer/mas-risks
msg=$1; shift
exec 9>/tmp/mas_risks_git.lock
flock 9
set -a; . ./.env; set +a
git add -- "$@"
if git diff --cached --quiet; then echo "nothing to commit"; exit 0; fi
git -c user.name="Claude (remote agent)" -c user.email=noreply@anthropic.com commit -q -m "$msg

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01USTUmfzRJmis6WChBn2QmR"
for i in 1 2 3; do
  if git push -q "https://x-access-token:${GITHUB}@github.com/Ankush7890/mas-risks.git" retrain_8b 2>&1 | sed "s/${GITHUB}/***/g"; then break; fi
  sleep 30
done
git log --oneline -1
