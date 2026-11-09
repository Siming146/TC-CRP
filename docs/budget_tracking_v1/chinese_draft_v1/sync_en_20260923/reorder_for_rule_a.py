"""Reorder the Experiments section so that rule A carries the main line.

Move into Appendix C (new subsection):
  * the three-method accuracy table (tab:image-acc)
  * the six-contrast table (tab:main-contrasts)
  * the memory-interval figure (fig:primary)
  * the two paragraphs that read those results
  * the old subsection title, renamed to describe the moved content

Bring forward in the main text, right after the shared setup:
  * the random-pairing control (tab:rand), the confirmed advantage of A
  * the capacity audit (tab:capacity), which characterises these runs

Because the Chinese draft is generated line-by-line from the English source
(the key of paragraphs.tsv and structure.json is the English line number),
the permutation is applied to all three files at once.

Run:  python reorder_for_rule_a.py           (dry run)
      python reorder_for_rule_a.py --write   (apply)
"""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ZH = HERE.parent
EN = HERE.parents[3] / 'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
TSV = HERE / 'paragraphs.tsv'
STRUCT = HERE / 'structure.json'

# block endpoints in the pre-move file (1-based, inclusive)
PERM = (
    list(range(1, 85))        # preamble .. section Experiments .. up to and incl. line 84
    + [86, 87, 127]           # shared setup paragraphs and the equal-J accounting paragraph
    + list(range(145, 165))   # random-pairing control (A's confirmed advantage)
    + list(range(170, 176))   # capacity audit
    + list(range(128, 145))   # shared-vote mechanical comparison
    + list(range(165, 167))   # real events
    + list(range(167, 170))   # same-feature nearest neighbours
    + list(range(176, 180))   # calibrated extensions
    + list(range(180, 227))   # discussion, statements, appendices A and B, head of C
    + [85]                    # old subsection title, now heading the moved block
    + list(range(88, 127))    # tables 1-2, figure 1 and their reading paragraphs
    + list(range(227, 585))   # rest of Appendix C onwards
)

NEW_TITLE = r'\subsection{Memory variants in the fixed-budget comparison}\label{sec:images}'
NEW_TITLE_ZH = '固定预算比较中的记忆变体'
OLD_NN_SENTENCE = 'This panel differs from the fixed-$J$ test protocol above and does not match the number of historical modifications.'
NEW_NN_SENTENCE = 'This panel differs from the fixed-$J$ comparison reported in Appendix~\\ref{app:raw} and does not match the number of historical modifications.'
OLD_NN_SENTENCE_ZH = '该面板不同于前述固定 $J$ 测试协议，也不配平历史修改次数。'
NEW_NN_SENTENCE_ZH = '该面板不同于附录~\\ref{app:raw} 报告的固定 $J$ 比较，也不配平历史修改次数。'


def main():
    write = '--write' in sys.argv
    assert sorted(PERM) == list(range(1, 585)), 'permutation must cover every line exactly once'
    old2new = {old: new for new, old in enumerate(PERM, start=1)}

    lines = EN.read_text(encoding='utf8').splitlines()
    assert len(lines) == 584, len(lines)
    new_lines = [lines[i - 1] for i in PERM]

    # 1. rename the moved subsection title
    t_new = old2new[85]
    assert new_lines[t_new - 1].startswith(r'\subsection{Images:'), new_lines[t_new - 1]
    new_lines[t_new - 1] = NEW_TITLE

    # 2. the nearest-neighbour paragraph must no longer point "above"
    nn_new = old2new[168]
    assert OLD_NN_SENTENCE in new_lines[nn_new - 1]
    new_lines[nn_new - 1] = new_lines[nn_new - 1].replace(OLD_NN_SENTENCE, NEW_NN_SENTENCE)

    # 3. translations follow their English lines
    rows = {}
    for line in TSV.read_text(encoding='utf8').splitlines():
        key, _, body = line.partition('\t')
        rows[int(key)] = body
    new_rows = {}
    for old_key, body in rows.items():
        assert old_key in old2new, old_key
        if old_key == 168:
            assert OLD_NN_SENTENCE_ZH in body
            body = body.replace(OLD_NN_SENTENCE_ZH, NEW_NN_SENTENCE_ZH)
        new_rows[old2new[old_key]] = body

    # 4. structure.json keys are English line numbers too
    struct = json.loads(STRUCT.read_text(encoding='utf8'))
    for field in ('headings', 'captions'):
        remapped = {}
        for old_key, text in struct[field].items():
            new_key = old2new[int(old_key)]
            if int(old_key) == 85:
                text = NEW_TITLE_ZH
            remapped[str(new_key)] = text
        struct[field] = remapped

    print('subsection order after the move:')
    for n, line in enumerate(new_lines, start=1):
        if line.startswith(r'\subsection{') and 80 <= n <= 200:
            print(f'  new line {n:4d}: {line[:76]}')
    print(f'translation rows: {len(rows)} -> {len(new_rows)}')
    print(f'headings remapped: {len(struct["headings"])}, captions remapped: {len(struct["captions"])}')

    if write:
        EN.write_text('\n'.join(new_lines) + '\n', encoding='utf8')
        TSV.write_text('\n'.join(f'{k}\t{v}' for k, v in sorted(new_rows.items())) + '\n', encoding='utf8')
        STRUCT.write_text(json.dumps(struct, ensure_ascii=False, indent=2), encoding='utf8')
        print('written: main_en.tex, paragraphs.tsv, structure.json')
    else:
        print('dry run, nothing written')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
