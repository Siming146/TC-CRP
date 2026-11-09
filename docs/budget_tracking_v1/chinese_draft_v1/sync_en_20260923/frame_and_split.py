"""Insert two framing paragraphs and make every logical paragraph physical.

Three files change together, because the key of the translation table and of the
structure map is the English line number:

  1. a running example is inserted after introduction paragraph 1, showing where a
     conventional update becomes illegal, what the executor does instead, and what
     that costs;
  2. a short paragraph closing the related-work section is inserted, separating the
     borrowed elements from what is new here;
  3. a blank line is inserted between any two consecutive translated paragraphs, so
     that LaTeX actually starts a new paragraph. Without it the introduction and the
     conclusion print as single blocks.

Run: python frame_and_split.py            (dry run)
      python frame_and_split.py --write    (apply)
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EN = ROOT / 'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
TSV = HERE / 'paragraphs.tsv'
STRUCT = HERE / 'structure.json'

EXAMPLE_EN = (
    "Consider a concrete step. Let one class row have six coordinates, let the executor commit two pairs per "
    "batch, and suppose the current signal orders the coordinates by priority as $1,2,3,4,5,6$, with coordinate 1 "
    "highest. A conventional update would move coordinate 1 by a real-valued amount, which the execution model "
    "forbids. The executor instead proposes the pairs $(1,6)$ and $(2,5)$: each adds one to one endpoint and "
    "subtracts one from the other, so the row sum is unchanged and the cost is four unit writes. If coordinate 6 "
    "has already reached its lower bound, the first pair is illegal; the executor drops it, keeps $(2,5)$, and no "
    "longer acts on its highest-priority coordinate. The example fixes both what the model delivers and what it "
    "costs. The committed action is optimal for the current signal only while no pair is dropped at the bound and "
    "the batch is not cut by the budget prefix, and because $J$ counts writes rather than distance, a row can "
    "return to a previous state after spending writes in both directions."
)
EXAMPLE_ZH = (
    "考虑一个具体步骤。设某一类别行有六个坐标，执行器每批提交两对，并假设当前信号给出的坐标优先级次序为 "
    "$1,2,3,4,5,6$，坐标 1 最高。常规更新会把坐标 1 移动一个实数值，而这在执行模型下是不允许的。执行器改为"
    "提出配对 $(1,6)$ 与 $(2,5)$：每一对都让一个端点加一、另一个端点减一，因此行和不变，代价是四次单位写入。"
    "如果坐标 6 已经到达下界，第一对就是非法的；执行器删掉它，保留 $(2,5)$，于是它不再作用于自己优先级最高的"
    "坐标。这个例子同时固定了模型给出了什么、以及代价是什么。所提交的动作只在对没有因越界被删除、且该批没有"
    "被预算前缀截断时，才对当前信号最优；又因为 $J$ 统计的是写入次数而不是距离，一行可以在两个方向都花了写入"
    "之后回到先前的状态。"
)

RELATED_EN = (
    "Taken together, this work borrows three elements: the class-discriminative direction, the idea of carrying "
    "an accumulated signal across updates, and the practice of reporting a modification count separately from "
    "wall-clock time. What is new here is their combination with an executor that must commit legal unit actions "
    "while an algebraic row sum, a coordinate bound and a cumulative budget hold at the same time, together with "
    "an execution contract that makes the resulting guarantees and their failure conditions checkable."
)
RELATED_ZH = (
    "综合起来，本文借鉴了三件事：类别判别方向、把累积信号跨更新携带的做法，以及把修改次数与墙钟时间分开报告"
    "的习惯。本文新增的是它们与一个执行器的组合：这个执行器必须在行代数和、坐标边界与累计预算同时成立的条件下"
    "提交合法的单位动作；此外还有一份执行契约，使由此得到的保证及其失效条件可以被核验。"
)

# (line after which to insert, English text, Chinese translation)
INSERTS = {22: (EXAMPLE_EN, EXAMPLE_ZH), 34: (RELATED_EN, RELATED_ZH)}


def main():
    write = '--write' in sys.argv
    lines = EN.read_text(encoding='utf8').splitlines()
    assert len(lines) == 584, len(lines)
    assert lines[21].startswith('A learning rule usually specifies'), lines[21][:60]
    assert lines[33].startswith(r'\textbf{Scope of the cost claim'), lines[33][:60]

    rows = {}
    for line in TSV.read_text(encoding='utf8').splitlines():
        key, _, body = line.partition('\t')
        rows[int(key)] = body

    # stage 1: insert the two paragraphs
    staged, marks, staged_zh, old2staged = [], [], {}, {}
    for idx, line in enumerate(lines, start=1):
        staged.append(line)
        marks.append('para' if idx in rows else 'other')
        old2staged[idx] = len(staged)
        if idx in rows:
            staged_zh[len(staged)] = rows[idx]
        if idx in INSERTS:
            en, zh = INSERTS[idx]
            staged.append(en)
            marks.append('para')
            staged_zh[len(staged)] = zh

    # stage 2: split consecutive paragraphs with a blank line
    final, final_zh, staged2final = [], {}, {}
    for i, (line, mark) in enumerate(zip(staged, marks), start=1):
        prev = marks[i - 2] if i >= 2 else 'other'
        if mark == 'para' and prev == 'para':
            final.append('')
        final.append(line)
        staged2final[i] = len(final)
        if i in staged_zh:
            final_zh[len(final)] = staged_zh[i]

    # stage 3: structure-map keys follow their lines
    struct = json.loads(STRUCT.read_text(encoding='utf8'))
    for field in ('headings', 'captions'):
        struct[field] = {
            str(staged2final[old2staged[int(k)]]): v for k, v in struct[field].items()
        }

    n_blank = sum(1 for x in final if x == '')
    print(f'lines {len(lines)} -> {len(final)} (blank separators added: {n_blank})')
    print(f'translation rows {len(rows)} -> {len(final_zh)} (+2 inserted paragraphs)')
    print(f'headings remapped: {len(struct["headings"])}, captions remapped: {len(struct["captions"])}')
    print('first introduction rows after the change:')
    for n, line in enumerate(final, start=1):
        if 21 <= n <= 30:
            print(f'  {n:4d} | {line[:72]}')

    if write:
        EN.write_text('\n'.join(final) + '\n', encoding='utf8')
        TSV.write_text('\n'.join(f'{k}\t{v}' for k, v in sorted(final_zh.items())) + '\n', encoding='utf8')
        STRUCT.write_text(json.dumps(struct, ensure_ascii=False, indent=2), encoding='utf8')
        print('written: main_en.tex, paragraphs.tsv, structure.json')
    else:
        print('dry run, nothing written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
