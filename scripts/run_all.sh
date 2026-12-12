#!/usr/bin/env bash
# 一键跑通：生成数据 → 质量校验 → 分析 → 序贯 → 分群 → Uplift → 决策 → 报告
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  PY=python3
fi

echo "使用解释器：$PY"
"$PY" -m src.run_all "$@"
