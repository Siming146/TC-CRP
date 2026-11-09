"""Regenerate the plain-text English reading copy from the compiled PDF.

The reading copy drops the left-margin line numbers and the text drawn inside the
figures, keeps the page headers, and marks each page as a level-2 heading so a reader
can map any sentence back to the PDF.

Run:  python make_reading_copy_en.py            (dry run, writes reading_copy_en.new.md)
      python make_reading_copy_en.py --write    (replace reading_copy_en.md)
"""
from pathlib import Path
import sys

import pymupdf

HERE = Path(__file__).resolve().parent
PDF = HERE.parent / 'main_en.pdf'
OUT = HERE.parent / 'reading_copy_en.md'
TMP = HERE.parent / 'reading_copy_en.new.md'
TITLE = '# TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers'
NOTE = ('English reading copy ({n} pages). Formulas and tables lose their layout here; '
        'use the PDF for the authoritative version.')


def main():
    write = '--write' in sys.argv
    doc = pymupdf.open(PDF)
    out = [TITLE, '', NOTE.format(n=len(doc)), '']
    for i, page in enumerate(doc, 1):
        out += [f'## Page {i}', '']
        blocks = [b for b in page.get_text('dict')['blocks'] if b.get('type') == 0]
        zone = pymupdf.Rect()                    # rectangle covered by diagram labels
        for b in blocks:
            for ln in b['lines']:
                for sp in ln['spans']:
                    if sp['font'].startswith(('Arial', 'TimesNewRomanPS')):
                        zone |= pymupdf.Rect(sp['bbox'])
        for b in blocks:
            for ln in b['lines']:
                keep = []
                for sp in ln['spans']:
                    if sp['font'].startswith('NimbusSanL'):          # left-margin line numbers
                        continue
                    if not (pymupdf.Rect(sp['bbox']) & zone).is_empty:   # a glyph drawn inside a figure
                        continue
                    keep.append(sp['text'])
                text = ''.join(keep).rstrip()
                if text.strip():
                    out.append(text)
        out.append('')
    text = '\n'.join(out).rstrip() + '\n'
    target = OUT if write else TMP
    target.write_text(text, encoding='utf8')
    print(f'{len(doc)} pages -> {target.name} ({len(text.splitlines())} lines)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
