#!/bin/bash
# 把 runs/tccrp 下所有 seed_2026.json 的逐轮曲线与测试行汇总到 runs/_analyze.txt。
# 用脚本重定向（而不是在 PowerShell 里写 >）以避免编码与引号问题。
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."
python tools/analyze_history.py > runs/_analyze.txt 2>&1
echo "已写入 runs/_analyze.txt 行数 $(wc -l < runs/_analyze.txt)"
