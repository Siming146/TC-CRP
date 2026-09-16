#!/bin/bash
# 从 paper_zh.md 同步 LaTeX 并编译（摘要→abstract 环境，正文剥离手工编号后 pandoc）
set -e
cd "$(dirname "$0")"
python3 - <<'PY'
import re
text = open('paper_zh.md', encoding='utf-8').read()
abstract = text[text.index('## 摘要') + len('## 摘要'):text.index('## 1 引言')]
abstract = abstract.strip()
if abstract.startswith('---'):
    abstract = abstract[3:].strip()
if abstract.endswith('---'):
    abstract = abstract[:-3].strip()
open('abstract_zh.tex', 'w', encoding='utf-8').write(abstract)
body = text[text.index('## 1 引言'):]
lines = []
for ln in body.split('\n'):
    m = re.match(r'^(#{2,4})\s+[\d.]+\s+(.*)$', ln)
    lines.append(f'{m.group(1)} {m.group(2)}' if m else ln)
body = '\n'.join(lines)
for a, b in [('µ', r'$\mu$'), ('δ', r'$\delta$'), ('λ', r'$\lambda$'), ('→', r'$\to$')]:
    body = body.replace(a, b)
open('body_zh_src.md', 'w', encoding='utf-8').write(body)
PY
pandoc body_zh_src.md --shift-heading-level-by=-1 -f markdown -t latex -o body_zh.tex
xelatex -interaction=nonstopmode main_zh.tex > /dev/null
bibtex main_zh > /dev/null
xelatex -interaction=nonstopmode main_zh.tex > /dev/null
xelatex -interaction=nonstopmode main_zh.tex > /dev/null
echo "build done: main_zh.pdf"
