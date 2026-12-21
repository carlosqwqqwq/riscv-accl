#!/usr/bin/env bash
# 核对拒绝文件存在，并核对 hook 真的阻止工具调用。
# 命令入口：tools/ci-local.sh refusal
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"

fail=0
check() { # check <说明> <命令...>
    local desc=$1
    shift
    if "$@" >/dev/null 2>&1; then
        printf 'ok    %s\n' "$desc"
    else
        printf 'FAIL  %s\n' "$desc"
        fail=$((fail + 1))
    fi
}

hook=.claude/hooks/deny-claude-code.sh

check ".claude/settings.json 存在" test -f .claude/settings.json
check "settings.json 可以解析" python3 -c 'import json,sys;json.load(open(sys.argv[1]))' .claude/settings.json
check "hook 存在且可执行" test -x "$hook"
check "CLAUDE.md 存在" test -f CLAUDE.md
check "AGENTS.md 写明 harness 限制" grep -q '^## Harness restriction$' AGENTS.md
check "AGENTS.md 写明模型限制" grep -q '^## Model restriction$' AGENTS.md

if [ -x "$hook" ]; then
    for stage in session prompt tool; do
        "$hook" "$stage" >/dev/null 2>&1
        rc=$?
        if [ "$rc" = 2 ]; then
            printf 'ok    hook %s 返回 2（已阻止）\n' "$stage"
        else
            printf 'FAIL  hook %s 返回 %s，要求 2\n' "$stage" "$rc"
            fail=$((fail + 1))
        fi
    done
fi

if [ -f .claude/settings.json ]; then
    for stage in SessionStart UserPromptSubmit PreToolUse; do
        if grep -q "\"$stage\"" .claude/settings.json; then
            printf 'ok    settings.json 注册 %s\n' "$stage"
        else
            printf 'FAIL  settings.json 未注册 %s\n' "$stage"
            fail=$((fail + 1))
        fi
    done
fi

if [ "$fail" -gt 0 ]; then
    echo "refusal: $fail 项检查失败" >&2
    exit 1
fi
echo "refusal: 全部检查通过"
