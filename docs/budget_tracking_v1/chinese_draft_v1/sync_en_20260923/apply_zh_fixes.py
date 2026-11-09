"""Apply the ten confirmed fidelity fixes to the Chinese draft.

Two files are edited in lockstep:
  * sync_en_20260923/paragraphs.tsv  -- the authoritative translation table
    (its key is the English source line number)
  * chinese_draft_v1/draft_zh.md     -- the reading copy generated from the tex

Every fix is located by its own text, not by a line number: the old string must
occur exactly once in the whole translation table and exactly once in the
reading copy, otherwise the script aborts without writing anything. No number,
formula, citation or structural element is touched -- all ten fixes are wording,
so no claim can change meaning.

Run:  python apply_zh_fixes.py            (dry run, report only)
      python apply_zh_fixes.py --write    (apply)
"""
from pathlib import Path
import hashlib
import sys

HERE = Path(__file__).resolve().parent
ZH = HERE.parent
TSV = HERE / 'paragraphs.tsv'
MD = ZH / 'draft_zh.md'

# (old text, new text, why this is a fidelity fix)
FIXES = [
    ('另一组五种子实验的 CUM$-$A 差值为 0.532 和 2.342 个百分点',
     '另一组五种子实验给出正的 CUM$-$A 差值 0.532 和 2.342 个百分点',
     '英文 positive 未译出，差值的正负方向被省略'),
    ('当前批次信号要求优先修改哪里',
     '当前批次信号要求在哪里做出改变',
     '英文只说信号要求在哪里改变，中文多出"优先"，与排序概念混同'),
    ('只要恢复时不重复提交一批（核心合成检查覆盖该语义）',
     '只要恢复过程不重复提交同一批（这一点由核心的合成检查覆盖）',
     '"覆盖该语义"含混，结论成立的前提被写成附带说明'),
    ('全程界补充了快照审计。',
     '一项覆盖整轮运行的论证补充了这些快照。',
     '"全程界"不成词，且把 run-wide argument（论证）误作"界"'),
    ('不推断六名测试被试的总体不确定性',
     '不对六名测试被试作任何推断',
     '英文是"不对被试作推断"，中文改成对"总体不确定性"作推断'),
    ('因此不能直接完整复现训练或全部诊断',
     '因此它不是训练或全部诊断的开箱即用复现',
     '英文 turnkey（开箱即用）未译，语意偏成"无法复现"'),
    ('也不证明某种缩放更好',
     '也不构成某种缩放更优的证据',
     '英文是"不构成证据"，中文抬成了"不证明"'),
    ('类别共有分量不影响得分差。',
     '类别共有分量不可能影响得分差。',
     '英文 cannot（数学上不可能）的模态被削弱'),
    ('不足以证明分类收益',
     '不足以作为分类收益的证据',
     '英文 insufficient evidence（证据不足）被译成"不足以证明"'),
    ('则扣除 $W$ 保持两端端点集：',
     '则扣除 $W$ 会同时保持两个端点集合不变：',
     '"两端端点集"指代不清，both endpoint sets 是两个端点集合'),
]


def main():
    write = '--write' in sys.argv
    lines = TSV.read_text(encoding='utf8').splitlines()
    md = MD.read_text(encoding='utf8')
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (TSV, MD)}

    problems, edits = [], []
    for old, new, why in FIXES:
        hits = [i for i, row in enumerate(lines) if old in row.partition('\t')[2]]
        if len(hits) != 1:
            problems.append(f'{why}: found in {len(hits)} translation rows, need 1')
            continue
        i = hits[0]
        key, _, body = lines[i].partition('\t')
        if body.count(old) != 1:
            problems.append(f'{why}: occurs {body.count(old)} times inside row {key}')
            continue
        if md.count(old) != 1:
            problems.append(f'{why}: occurs {md.count(old)} times in draft_zh.md')
            continue
        edits.append((i, key, body, old, new, why))

    if problems:
        print('ABORTED, nothing written:')
        for p in problems:
            print(' -', p)
        return 1

    patched = {}
    for i, key, body, old, new, why in edits:
        key2, _, current = patched.get(i, lines[i]).partition('\t')
        patched[i] = key2 + '\t' + current.replace(old, new)
        md = md.replace(old, new)
        print(f'OK  English line {key}: {why}')
    for i, row in patched.items():
        lines[i] = row

    if write:
        TSV.write_text('\n'.join(lines) + '\n', encoding='utf8')
        MD.write_text(md, encoding='utf8')
        after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (TSV, MD)}
        print('\nwritten; sha256')
        for name in before:
            print(f'  {name}: {before[name][:16]} -> {after[name][:16]}')
    else:
        print(f'\n{len(edits)} fixes would be applied; re-run with --write to write them.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
