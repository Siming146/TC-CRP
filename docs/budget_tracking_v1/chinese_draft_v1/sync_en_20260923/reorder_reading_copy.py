"""Bring the Chinese reading copy (draft_zh.md) to the same section order as the
reordered LaTeX source, so the two stay honest about each other.

Block map, in 1-based line numbers of the pre-move file:
  A = 1..44     head of the file up to the old images subsection
  M = 45..84    images subsection: title, Table 1, Table 2, Figure 1, and their reading paragraphs
  S = 85..101   shared-vote subsection
  R = 102..120  random-pairing subsection
  E = 121..124  real-events subsection
  N = 125..128  same-feature neighbours subsection
  C = 129..132  capacity-audit subsection
  K = 133..188  calibrated extensions plus Appendices A and B
  P = 189..192  Appendix C heading and its lead paragraph
  Z = 193..664  Appendix C subsections onward

New order: A R C S E N K P M Z, and the moved title is renamed.

Run:  python reorder_reading_copy.py [--write]
"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MD = HERE.parent / 'draft_zh.md'

PERM = (
    list(range(1, 45))
    + list(range(102, 121))
    + list(range(129, 133))
    + list(range(85, 102))
    + list(range(121, 125))
    + list(range(125, 129))
    + list(range(133, 189))
    + list(range(189, 193))
    + list(range(45, 85))
    + list(range(193, 665))
)

OLD_TITLE = '## 图像：等动作预算的主要比较'
NEW_TITLE = '## 固定预算比较中的记忆变体'


def main():
    write = '--write' in sys.argv
    lines = MD.read_text(encoding='utf8').splitlines()
    assert len(lines) == 664, len(lines)
    assert sorted(PERM) == list(range(1, 665)), 'permutation must cover 1..664 exactly once'
    new_lines = [lines[i - 1] for i in PERM]

    idx = new_lines.index(OLD_TITLE)
    new_lines[idx] = NEW_TITLE

    print('subsection order after the move:')
    for n, line in enumerate(new_lines, start=1):
        if line.startswith('## ') and 35 <= n <= 150:
            print(f'  line {n:4d}: {line[:60]}')

    if write:
        MD.write_text('\n'.join(new_lines) + '\n', encoding='utf8')
        print('written: draft_zh.md')
    else:
        print('dry run, nothing written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
