"""Build the Chinese manuscript with the unmodified official ICLR 2027 style.

Run with WSL Python from this directory. Only text conversion/LaTeX; no models.
"""
from pathlib import Path
import re
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PANDOC = '/home/fail/.local/bin/pandoc'
md = (HERE.parent / 'draft_zh.md').read_text(encoding='utf-8')
title = md.splitlines()[0][2:]
abstract = md.split('## 摘要\n', 1)[1].split('## 1. 引言', 1)[0].strip()
main = '## 1. 引言' + md.split('## 1. 引言', 1)[1].split('## 参考文献', 1)[0]
appendix = '## 附录 A.' + md.split('## 附录 A.', 1)[1]
appendix = appendix.split('## 附录 D.', 1)[0] + r'''
## 附录 D. 复现入口

核心代码位于仓库 `snn_cuda/snn_cuda/tc_crp_core.py` 与 `pairing.py`；图像和事件入口分别为 `run_equal_j_confirmation.py` 和 `run_events_minimal_v2.py`。固定协议、代码快照、逐种子记录与检查点哈希位于对应的 `equal_j_v1_20260922` 和 `events_minimal_v2_20260922` 运行目录。共享投票与同特征参照分别对应 `publication_v23/frozen_sequence` 和 `publication_v24/compare_efficiency/P1`。

图像协议 SHA256：`5d79f95f42936cd68f89767221dccca399a136d7e8df05fdfa9042920585ec37`。
事件协议 SHA256：`305189c62d1dc711c6262aad032689644ae908dfe58daa6feea934a3f1570c02`。
数据处理见附录 B，全部种子结果及成本口径见附录 C；理论证明和失效反例见附录 A。仓库中的来源索引记录逐表字段和文献核查范围。
'''

figures = {
    'primary_contrasts.png': ROOT / 'snn_cuda/runs/budget_tracking_v1/equal_j_v1_20260922/primary_contrasts.png',
    'fixed_endpoint.png': ROOT / 'snn_cuda/runs/budget_tracking_v1/events_minimal_v2_20260922/fixed_endpoint.png',
}
for name, src in figures.items():
    shutil.copyfile(src, HERE / name)

def convert(s):
    s = s.replace('∈', r'\(\in\)')
    s = re.sub(r'^## (?:\d+\. |附录 [A-D]\. )', '## ', s, flags=re.M)
    s = re.sub(r'^### (?:\d+\.\d+ |[A-D]\.\d+ )', '### ', s, flags=re.M)
    s = re.sub(r'\[([A-Z]+\d+)\](?!\()', lambda m: r'\citep{' + m.group(1) + '}', s)
    # Local links are source-navigation artifacts, not PDF destinations.
    s = re.sub(r'(?<!!)\[([^\]]+)\]\((?!https?://)([^)]+)\)', r'\1', s)
    s = re.sub(r'!\[[^\]]*\]\([^)]*/([^/)]+\.png)\)',
               lambda m: '\n\\begin{center}\n\\includegraphics[width=\\linewidth]{' + m.group(1) + '}\n\\end{center}\n', s)
    # Handle inline code before adding fenced raw-LaTeX table blocks.
    s = re.sub(r'`([a-f0-9]{64})`', lambda m:r'\texttt{\seqsplit{'+m.group(1)+'}}', s)
    s = re.sub(r'`([^`]+)`', lambda m: r'\path{'+m.group(1)+'}', s)
    # Stable full-width tables; wrap headers rather than scaling the paper.
    def make_table(match):
        rows = [[v.strip() for v in line.strip().strip('|').split('|')] for line in match.group().splitlines()]
        rows.pop(1)
        n = len(rows[0])
        def cell(x):
            x = x.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&')
            x = x.replace('±', r'\(\pm\)').replace('−', r'\(-\)')
            x = x.replace('Fashion-MNIST', r'Fashion-\allowbreak MNIST')
            return x
        spec = r'@{}>{\raggedright\arraybackslash}X' + r'>{\centering\arraybackslash}X' * (n-1) + '@{}'
        return '\n```{=latex}\n{\\small\n\\begin{tabularx}{\\linewidth}{' + spec + '}\n\\toprule\n' + '\n'.join(' & '.join(cell(x) for x in row) + r' \\' + ('\n\\midrule' if i == 0 else '') for i,row in enumerate(rows)) + '\n\\bottomrule\n\\end{tabularx}\n}\n```\n'
    s = re.sub(r'^\|.*(?:\n\|.*)*', make_table, s, flags=re.M)
    p = subprocess.run([PANDOC, '-f', 'markdown+tex_math_single_backslash-implicit_figures', '-t', 'latex', '--shift-heading-level-by=-1', '--top-level-division=section', '--wrap=none'], input=s, text=True, capture_output=True, check=True)
    return p.stdout

preamble = r'''\documentclass[10pt]{article}
\usepackage{iclr2027_conference}
\usepackage{fontspec}
\setmainfont{TeX Gyre Termes}
\setsansfont{TeX Gyre Heros}
\setmonofont{TeX Gyre Cursor}
\usepackage{xeCJK}
\setCJKmainfont{simsun.ttc}[Path=/mnt/c/Windows/Fonts/,FontIndex=0,AutoFakeBold=2,SmallCapsFont=simsun.ttc]
\setCJKsansfont{simhei.ttf}[Path=/mnt/c/Windows/Fonts/,AutoFakeBold=2]
\setCJKmonofont{simsun.ttc}[Path=/mnt/c/Windows/Fonts/,FontIndex=0]
\usepackage{amsmath,amssymb}
\usepackage{graphicx,booktabs,tabularx,array,seqsplit}
\usepackage[unicode,hidelinks]{hyperref}
\usepackage{xurl}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
\hypersetup{pdftitle={TC-CRP：零和整数单位修改预算下的更新选择与跨批记忆},pdfauthor={},pdfsubject={中文排版稿，ICLR 2027 官方匿名审稿样式}}
\title{TITLE}
\author{Anonymous authors}
\begin{document}
\maketitle
\begin{abstract}
ABSTRACT
\end{abstract}
'''.replace('TITLE', title).replace('ABSTRACT', convert(abstract))
statements = r'''
\label{main-text-end}
\clearpage
\section*{AI 使用说明}
本研究使用生成式 AI 工具辅助方法与实验脚本实现、实验方案比较、数学定义和证明整理、文献检索、已有实验记录核对与结果解释，以及论文撰写、翻译和排版。本文结果来自保存的实验运行记录；论文编写和本次 PDF 构建未新增训练或模型评价。公式、主张、引用和数值已与对应代码、原始记录和文献来源作交叉核对。作者对最终提交内容承担责任。

\section*{可复现性说明}
第 3 节给出确定的更新规则，第 4 节及附录 A 陈述保证、证明和反例；附录 B 说明编码、划分、基线与安全算术条件，附录 C 给出逐种子结果、统计口径与执行成本，附录 D 给出实现与冻结协议入口。事件预算修订和检查点复用在第 5.4 节明确披露。

\bibliographystyle{iclr2027_conference}
\bibliography{references}
\appendix
'''
main_tex = convert(main)
# Keep each main-table caption with its table, without changing text size/margins.
main_tex = re.sub(r'(\\textbf\{表 [1-6]：.*?\\end\{tabularx\}\n\})',
                  lambda m: '\n\\par\\noindent\\begin{minipage}{\\linewidth}\n' + m.group(1) + '\n\\end{minipage}\\par\n', main_tex, flags=re.S)
# Keep the complete executable definition together and measure it at native size.
start = main_tex.index(r'\subsection{紧凑核心定义}')
end = main_tex.index(r'\subsection{三种规则与执行语义}')
core = main_tex[start:end]
main_tex = (main_tex[:start] + '\n\\newpage\n\\newsavebox{\\coredefinition}\n\\begin{lrbox}{\\coredefinition}\n\\begin{minipage}{\\linewidth}\n'
            + core + '\\end{minipage}\n\\end{lrbox}\n\\typeout{COREHEIGHT=\\the\\dimexpr\\ht\\coredefinition+\\dp\\coredefinition\\relax}\n\\par\\noindent\\usebox{\\coredefinition}\\par\n' + main_tex[end:])
(HERE/'main_zh.tex').write_text(preamble + main_tex + statements + convert(appendix) + '\n\\end{document}\n', encoding='utf-8')
print('Generated main_zh.tex from the Chinese Markdown; official style unchanged.')
