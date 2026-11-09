"""Insert the pipeline figure into Section 3 and pay for it on page 9.

Three edits, applied to the English source, the translation table and the structure
map together (their key is the English line number):

  1. the Calibrated-extensions subsection (heading plus two paragraphs) collapses to
     one sentence pointing at Appendix H, where the full analysis already lives;
  2. a figure environment with the pipeline diagram is inserted at the top of
     Section 3, followed by one sentence that refers to it;
  3. translation rows and structure entries are remapped, and a Chinese caption is
     added for the new figure.

Run: python insert_pipeline_figure.py            (dry run)
      python insert_pipeline_figure.py --write    (apply)
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EN = ROOT / 'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
TSV = HERE / 'paragraphs.tsv'
STRUCT = HERE / 'structure.json'

FIG = [
    r'\begin{figure}[t]',
    r'\centering',
    r'\includegraphics[width=\linewidth]{fig_pipeline.pdf}',
    r'\caption{The TC-CRP execution pipeline turns a batch of discriminative votes into legal unit '
    r'updates. Each batch forms a centred demand $U$, ranks coordinates by the priority vector $g$, and '
    r'proposes $k$ pairs that add one to one coordinate and subtract one from another; a pair is committed '
    r'only when neither endpoint leaves the bound and the remaining budget admits a complete pair, so bound '
    r'dropping (1) and budget-prefix truncation (2) are the two execution conditions under which the ranked '
    r'choice is no longer optimal. The dashed feedback edge shows that committed updates change the next '
    r"batch's votes, and the grey block marks the optional memory variants, which carry priority across "
    r'batches but are not part of the default rule A.}',
    r'\label{fig:pipeline}',
    r'\end{figure}',
]
FIG_CAPTION_ZH = ('TC-CRP 的执行流水线把一批判别投票转成合法的单位更新。每一批形成中心化需求 $U$，'
                  '按优先级向量 $g$ 对坐标排序，并提出 $k$ 个把一个坐标加一、另一个坐标减一的配对；'
                  '只有当两端都不越界、且剩余预算允许一个完整配对时，该配对才被提交，因此边界删对（1）与'
                  '预算前缀截断（2）正是排序选择不再最优的两种执行条件。虚线反馈边表示已提交的更新会改变'
                  '下一批的投票；灰色块标出可选的记忆变体，它们跨批携带优先级，但不属于默认规则 A。')
FIG_REF_EN = (r'Figure~\ref{fig:pipeline} summarises the pipeline; the subsections below define each step.')
FIG_REF_ZH = (r'图~\ref{fig:pipeline} 概括了这条流水线；以下各小节逐步定义其中的每一步。')
CAL_EN = (r'The calibrated variants, which separate target construction from tracking and classification, '
          r'are analysed in Appendix~\ref{app:calibration}.')
CAL_ZH = (r'标定变体把目标构造、跟踪与分类三者分开，其分析见附录~\ref{app:calibration}。')


def main():
    write = '--write' in sys.argv
    lines = EN.read_text(encoding='utf8').splitlines()

    def find(prefix, start=0):
        for i in range(start, len(lines)):
            if lines[i].startswith(prefix):
                return i
        raise AssertionError(prefix)

    i_sec3 = find(r'\section{Problem Setup and TC-CRP')
    i_cal = find(r'\subsection{Calibrated extensions')
    i_disc = find(r'\section{Discussion', i_cal)
    i_nn2 = i_cal - 1                      # the second nearest-neighbour paragraph
    assert lines[i_nn2].startswith('The three-seed means'), lines[i_nn2][:60]

    new, old2new = [], {}

    def emit(text, old=None):
        new.append(text)
        if old is not None:
            old2new[old] = len(new)        # 1-based new line number

    for i in range(0, i_sec3 + 1):
        emit(lines[i], i + 1)
    for text in [''] + FIG + ['', FIG_REF_EN]:
        emit(text)
    for i in range(i_sec3 + 1, i_nn2 + 1):
        emit(lines[i], i + 1)
    emit(CAL_EN)
    for i in range(i_disc, len(lines)):
        emit(lines[i], i + 1)

    print(f'calibrated subsection was lines {i_cal + 1}-{i_disc}; now one sentence')
    print(f'figure block inserted after line {i_sec3 + 1}')

    # translation table: drop the two removed paragraphs, keep everything else
    rows = {}
    for line in TSV.read_text(encoding='utf8').splitlines():
        key, _, body = line.partition('\t')
        rows[int(key)] = body
    removed = [k for k in rows if k not in old2new]
    new_rows = {old2new[k]: v for k, v in rows.items() if k in old2new}
    caption_line = i_sec3 + 6                      # '\caption{...}' inside the figure block
    new_rows[i_sec3 + 10] = FIG_REF_ZH             # the sentence after the figure
    new_rows[i_nn2 + 11] = CAL_ZH                  # the sentence that replaces the subsection
    print(f'translation rows: {len(rows)} -> {len(new_rows)} (dropped {removed})')

    struct = json.loads(STRUCT.read_text(encoding='utf8'))
    for field in ('headings', 'captions'):
        struct[field] = {str(old2new[int(k)]): v for k, v in struct[field].items() if int(k) in old2new}
    struct['captions'][str(caption_line)] = FIG_CAPTION_ZH
    print(f'headings {len(struct["headings"])}, captions {len(struct["captions"])} (figure caption at {caption_line})')

    assert new[caption_line - 1].startswith(r'\caption{'), new[caption_line - 1][:40]
    assert new[i_sec3 + 10 - 1].startswith('Figure~'), new[i_sec3 + 9][:40]

    if write:
        EN.write_text('\n'.join(new) + '\n', encoding='utf8')
        TSV.write_text('\n'.join(f'{k}\t{v}' for k, v in sorted(new_rows.items())) + '\n', encoding='utf8')
        STRUCT.write_text(json.dumps(struct, ensure_ascii=False, indent=2), encoding='utf8')
        print('written: main_en.tex, paragraphs.tsv, structure.json')
    else:
        print('dry run, nothing written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
