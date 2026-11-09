"""Independent alignment check: English source vs synchronized Chinese draft.

This checks the things `build_sync.py` did NOT assert:
  * numeric tokens inside translated prose paragraphs
    (build_sync.py only asserted table cells and display equations)
  * citation / reference / label sequences, re-checked independently
  * translations that are suspiciously short (possible dropped clause or sentence)
  * residual English prose left inside a translated paragraph

It only reads the manuscript files and writes its own report next to itself.
No manuscript file is modified.
"""
from pathlib import Path
from collections import Counter
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EN_TEX = ROOT / 'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
ZH_TEX = ROOT / 'docs/budget_tracking_v1/chinese_draft_v1/pdf_build/main_zh.tex'
TSV = HERE / 'paragraphs.tsv'

# Offset between the two tex files, confirmed by comparing section line numbers.
OFFSET = 6

CJK = re.compile(r'[\u4e00-\u9fff]')
LATIN_WORD = re.compile(r'\b[A-Za-z][A-Za-z\-]{2,}\b')

# Terms that legitimately stay in Latin script inside Chinese prose.
KEEP = {
    'A', 'CUM', 'H2', 'H1', 'RAND', 'TAU', 'S-CUM', 'S-H2', 'TC-CRP', 'MNIST',
    'Fashion-MNIST', 'CIFAR', 'DVS', 'Gesture', 'DVS128', 'EventProp', 'signSGD',
    'NITRO-D', 'I-LIF', 'NeuroTrain', 'Safe-EF', 'EControl', 'IntegerSGD', 'int32',
    'int64', 'float64', 'API', 'README', 'json', 'csv', 'GPU', 'CPU', 'SD', 'pp',
    'tex', 'pdf', 'zip', 'SGD', 'hinge', 'ridge', 'logits', 'Gumbel', 'top',
    'Rec', 'IEEE', 'PMLR', 'NeurIPS', 'ICLR', 'WSL', 'PyTorch', 'NVIDIA', 'GeForce',
    'RTX', 'Laptop', 'TrueType', 'CMA', 'SimSun', 'lambda', 'max', 'min', 'argmax',
    'sum', 'mean', 'vote', 'calls', 'samples', 'seen', 'true', 'false', 'test',
    'train', 'val', 'run', 'seed', 'seeds',
}


def strip_latex(s: str) -> str:
    s = re.sub(r'\\(?:citep|citet|ref|label|eqref)\{[^}]*\}', ' ', s)
    s = re.sub(r'\\[A-Za-z]+\*?', ' ', s)
    s = s.replace('{,}', '').replace('{', ' ').replace('}', ' ')
    return s


def numbers(s: str):
    """Numeric tokens, with LaTeX thousands separators normalised away."""
    s = re.sub(r'\\[A-Za-z]+\*?', ' ', s)
    s = s.replace('{,}', '').replace(',', '')
    return re.findall(r'\d+(?:\.\d+)?', s)


def load():
    en = EN_TEX.read_text(encoding='utf8').splitlines()
    zh = ZH_TEX.read_text(encoding='utf8').splitlines()
    rows = {}
    for line in TSV.read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        n, text = line.split('\t', 1)
        rows[int(n)] = text
    return en, zh, rows


def main():
    en, zh, rows = load()
    findings = []

    for n, chinese in sorted(rows.items()):
        english = en[n - 1]
        zh_line = zh[n - 1 + OFFSET]

        # 1. the Chinese tex line must be exactly the translation row
        if zh_line != chinese:
            findings.append({'english_line': n, 'chinese_line': n + OFFSET,
                             'kind': 'line_mismatch', 'severity': 'CRITICAL',
                             'detail': 'ZH tex line differs from paragraphs.tsv row'})

        # 2. numeric tokens inside the prose
        a, b = numbers(english), numbers(chinese)
        if a != b:
            findings.append({
                'english_line': n, 'chinese_line': n + OFFSET, 'kind': 'numbers',
                'severity': 'MAJOR' if Counter(a) != Counter(b) else 'MINOR',
                'english': a, 'chinese': b,
                'english_text': english[:200], 'chinese_text': chinese[:200],
            })

        # 3. citations / references / labels inside the paragraph
        for pat, name in ((r'\\citep\{([^}]+)\}', 'citep'),
                          (r'\\ref\{([^}]+)\}', 'ref'),
                          (r'\\label\{([^}]+)\}', 'label')):
            e = re.findall(pat, english)
            c = re.findall(pat, chinese)
            if e != c:
                findings.append({'english_line': n, 'chinese_line': n + OFFSET,
                                 'kind': name, 'severity': 'MAJOR',
                                 'english': e, 'chinese': c})

        # 4. suspiciously short translation
        plain = strip_latex(chinese)
        cjk = len(CJK.findall(plain))
        words = len(LATIN_WORD.findall(strip_latex(english)))
        if words >= 8 and cjk < words:
            findings.append({'english_line': n, 'chinese_line': n + OFFSET,
                             'kind': 'short_translation', 'severity': 'MAJOR',
                             'english_words': words, 'chinese_chars': cjk,
                             'english_text': english[:220], 'chinese_text': chinese[:220]})

        # 5. residual English prose inside a translated paragraph
        leftover = [w for w in LATIN_WORD.findall(plain) if w not in KEEP]
        runs = re.findall(r'(?:[A-Za-z][A-Za-z\-]{2,}\s+){3,}[A-Za-z][A-Za-z\-]{2,}', plain)
        runs = [r for r in runs if sum(1 for w in LATIN_WORD.findall(r) if w not in KEEP) >= 3]
        if runs:
            findings.append({'english_line': n, 'chinese_line': n + OFFSET,
                             'kind': 'residual_english', 'severity': 'MAJOR',
                             'runs': runs, 'unknown_words': leftover[:20]})

    # whole-file structural re-checks, independent of build_sync.py
    en_all, zh_all = '\n'.join(en), '\n'.join(zh)
    structure = {
        'labels_equal': re.findall(r'\\label\{([^}]+)\}', en_all) == re.findall(r'\\label\{([^}]+)\}', zh_all),
        'refs_equal': Counter(re.findall(r'\\ref\{([^}]+)\}', en_all)) == Counter(re.findall(r'\\ref\{([^}]+)\}', zh_all)),
        'citeps_equal': Counter(re.findall(r'\\citep\{([^}]+)\}', en_all)) == Counter(re.findall(r'\\citep\{([^}]+)\}', zh_all)),
        'paragraphs_checked': len(rows),
        'en_lines': len(en), 'zh_lines': len(zh), 'offset': OFFSET,
        'sections_en': len(re.findall(r'\\section\*?\{', en_all)),
        'sections_zh': len(re.findall(r'\\section\*?\{', zh_all)),
    }

    report = {'structure': structure, 'findings': findings}
    (HERE / 'alignment_check.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')

    print(json.dumps(structure, ensure_ascii=False, indent=2))
    print(f'findings: {len(findings)}')
    for f in findings:
        print('-' * 100)
        print(f"[{f['severity']}] {f['kind']}  EN L{f['english_line']} / ZH L{f['chinese_line']}")
        for k in ('english', 'chinese', 'english_words', 'chinese_chars', 'runs',
                  'unknown_words', 'english_text', 'chinese_text', 'detail'):
            if k in f:
                print(f'  {k}: {f[k]}')


if __name__ == '__main__':
    main()
