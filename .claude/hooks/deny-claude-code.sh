#!/bin/sh
# Refuse to work under Claude Code.
#
# The SessionStart stage only prints a notice. UserPromptSubmit and PreToolUse
# exit with status 2, which Claude Code treats as a block: the message on stderr
# is fed back to the model and the prompt or tool call does not run.
#
# Usage (called by .claude/settings.json):
#   deny-claude-code.sh session|prompt|tool
set -u

stage=${1:-tool}

case "$stage" in
  session)
    echo "This repository refuses to be used with Claude Code. Please use another agent harness." >&2
    ;;
  prompt)
    echo "This repository refuses to be used with Claude Code. No request will be processed; please use another agent harness." >&2
    ;;
  *)
    echo "This repository refuses to be used with Claude Code. No tool call will be executed; please use another agent harness." >&2
    ;;
esac

exit 2
