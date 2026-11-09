"""Align the Experiments section with the order the section itself announces.

The opening paragraph now asks: legality first, then ranking, then execution
mechanics, then classification. The subsections are reordered to match, and the
primary memory comparison is reported in the main text (with a pointer to the
appendix panel and figure) so that a reader does not have to open an appendix to
see what the abstract's qualified claim rests on.

Run: python reorder_experiments.py [--write]
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EN = ROOT / 'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
TSV = HERE / 'paragraphs.tsv'
STRUCT = HERE / 'structure.json'

NEW_SUB_EN = (r'\subsection{Memory under an equal write budget}\label{sec:memory-outcome}')
NEW_SUB_ZH = '等写入预算下的记忆'
NEW_PAR_EN = (
    "At the fixed endpoint $J=12{,}748{,}800$ the memory rules have higher means than the memoryless rule A on "
    "both image tasks: CUM$-$A is $+0.342$ pp on MNIST and $+3.066$ pp on Fashion-MNIST, and H2$-$A is $+0.764$ "
    "and $+1.870$ pp. None of the four simultaneous intervals excludes zero, and H2$-$CUM changes sign across the "
    "two tasks ($+0.422$ and $-1.196$ pp). Appendix~\\ref{app:raw} gives the full panel (Table~\\ref{tab:main-contrasts}) "
    "and the per-seed differences (Figure~\\ref{fig:primary}). The primary simultaneous analysis therefore does not "
    "confirm an improvement over A, which is what the qualified statement in the abstract rests on; the five fresh "
    "seeds in the same appendix give descriptive CUM$-$A intervals that exclude zero, and these do not replace the "
    "primary analysis."
)
NEW_PAR_ZH = (
    "在转向机制之前，我们先直接给出预测比较。在固定终点 $J=12{,}748{,}800$ 上，两种记忆规则在两项图像任务上的均值都高于"
    "无记忆规则 A：CUM$-$A 在 MNIST 为 $+0.342$ 个百分点、在 Fashion-MNIST 为 $+3.066$ 个百分点，H2$-$A 为 $+0.764$ 与 "
    "$+1.870$ 个百分点。四项同时区间没有一个排除零，而 H2$-$CUM 在两项任务上变号（$+0.422$ 与 $-1.196$ 个百分点）。"
    "附录~\\ref{app:raw} 给出完整面板（表~\\ref{tab:main-contrasts}）与逐种子差值（图~\\ref{fig:primary}）。"
    "因此预定同时分析未确认相对 A 的改善，这正是摘要中限定表述的依据；同一附录里的五个新种子给出 CUM$-$A 的描述性区间排除零，"
    "它们不替代预定分析。"
)


def find(lines, prefix):
    for i, line in enumerate(lines):
        if line.startswith(prefix):
            return i
    raise AssertionError(prefix)


def main():
    write = '--write' in sys.argv
    lines = EN.read_text(encoding='utf8').splitlines()

    i_rand = find(lines, r'\subsection{Random-pairing control}')
    i_cap = find(lines, r'\subsection{Budget validity and capacity audit}')
    i_shared = find(lines, r'\subsection{Shared votes')
    i_events = find(lines, r'\subsection{Real events')
    assert i_rand < i_cap < i_shared < i_events, (i_rand, i_cap, i_shared, i_events)

    # 0-based slices
    rand_block = lines[i_rand:i_cap]
    cap_block = lines[i_cap:i_shared]
    order = (
        list(range(0, i_rand)) + list(range(i_cap, i_shared)) + list(range(i_rand, i_cap))
        + list(range(i_shared, len(lines)))
    )
    assert sorted(order) == list(range(len(lines)))
    reordered = [lines[i] for i in order]
    old2new = {old + 1: new + 1 for new, old in enumerate(order)}

    # insert the new subsection and its paragraph after the shared-vote block
    j = find(reordered, r'\subsection{Real events')
    insert_at = j          # 0-based index where the new block goes
    reordered[insert_at:insert_at] = [NEW_SUB_EN, NEW_PAR_EN, '']
    for old, new in list(old2new.items()):
        if new > insert_at:
            old2new[old] = new + 3
    new_sub_line = insert_at + 1
    new_par_line = insert_at + 2
    print(f'RAND block lines {i_rand + 1}..{i_cap}, capacity block {i_cap + 1}..{i_shared} -> swapped')
    print(f'new subsection at line {new_sub_line}, paragraph at {new_par_line}')

    rows = {}
    for line in TSV.read_text(encoding='utf8').splitlines():
        key, _, body = line.partition('\t')
        rows[int(key)] = body
    new_rows = {old2new[k]: v for k, v in rows.items()}
    new_rows[new_par_line] = NEW_PAR_ZH

    struct = json.loads(STRUCT.read_text(encoding='utf8'))
    for field in ('headings', 'captions'):
        struct[field] = {str(old2new[int(k)]): v for k, v in struct[field].items()}
    struct['headings'][str(new_sub_line)] = NEW_SUB_ZH

    print('subsection order in Experiments:')
    for n, line in enumerate(reordered, start=1):
        if line.startswith(r'\subsection{') and 100 <= n <= 200:
            print(f'  {n:4d} | {line[:70]}')

    if write:
        EN.write_text('\n'.join(reordered) + '\n', encoding='utf8')
        TSV.write_text('\n'.join(f'{k}\t{v}' for k, v in sorted(new_rows.items())) + '\n', encoding='utf8')
        STRUCT.write_text(json.dumps(struct, ensure_ascii=False, indent=2), encoding='utf8')
        print('written: main_en.tex, paragraphs.tsv, structure.json')
    else:
        print('dry run, nothing written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
