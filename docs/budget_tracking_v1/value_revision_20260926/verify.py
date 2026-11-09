"""Read-only manuscript checks and rendered page contact sheets."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re

import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
changes = json.loads((OUT / 'changes.json').read_text(encoding='utf-8'))
record = {'changed_paragraphs': len(changes['changed_paragraphs']), 'new_training': 0,
          'new_model_evaluation': 0, 'gpu_seconds': 0, 'documents': {}}
for row in changes['changed_paragraphs']:
    for pattern in (r'(?<!\\)\$(.*?)(?<!\\)\$', r'\\citep\{([^}]+)\}', r'\\ref\{([^}]+)\}'):
        assert Counter(re.findall(pattern, row['new_en'])) == Counter(re.findall(pattern, row['new_zh'])), row['line']
record['changed_paragraphs_bilingual_math_citations_refs_match'] = True
alignment = json.loads((ROOT / 'draft.cn2027/provenance/alignment_check.json').read_text(encoding='utf8'))
changed_lines = {r['line'] for r in changes['changed_paragraphs']}
record['alignment_findings_on_changed_paragraphs'] = [x for x in alignment['findings'] if x.get('english_line') in changed_lines]
assert not record['alignment_findings_on_changed_paragraphs']
record['preexisting_alignment_findings'] = len(alignment['findings'])

for language, folder, title in [('en', 'draft.en2027', 'Discussion and Conclusion'),
                                 ('zh', 'draft.cn2027', '讨论与结论')]:
    base = ROOT / folder
    source = base / f'main_{language}.tex'
    pdf = base / f'main_{language}.pdf'
    log = (base / f'main_{language}.log').read_text(errors='replace')
    assert 'Overfull' not in log
    assert 'Missing character' not in log
    assert not re.search(r'undefined (?:references|citations)|(?:Citation|Reference) .* undefined', log)
    assert 'Label(s) may have changed' not in log
    doc = pymupdf.open(pdf)
    texts = [p.get_text() for p in doc]
    assert not any('??' in t for t in texts)
    conclusion = [i+1 for i,t in enumerate(texts) if title in t]
    fonts = {f[0] for page in doc for f in page.get_fonts()}
    unembedded = sorted({doc.extract_font(f)[0] for f in fonts if not doc.extract_font(f)[3]})
    prior = pymupdf.open(OUT / 'before' / folder / pdf.name)
    prior_fonts = {f[0] for p in prior for f in p.get_fonts()}
    prior_unembedded = sorted({prior.extract_font(f)[0] for f in prior_fonts if not prior.extract_font(f)[3]})
    assert unembedded == prior_unembedded, 'New unembedded font'
    data = dict(pages=len(doc), conclusion_pages=conclusion,
                references_pages=[i+1 for i,t in enumerate(texts) if re.search(r'(?m)^(?:References|参考文献)\s*$',t)],
                sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                all_fonts_embedded=not unembedded, inherited_unembedded_fonts=unembedded,
                no_new_unembedded_fonts=True, overfull=0, missing_characters=0, unresolved_references=0)
    record['documents'][language] = data
    for start in range(0,len(doc),6):
        sheet = Image.new('RGB',(1140,1020),'#dddddd')
        draw = ImageDraw.Draw(sheet)
        for i in range(start,min(start+6,len(doc))):
            pix = doc[i].get_pixmap(matrix=pymupdf.Matrix(.59,.59),alpha=False)
            im = Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
            x=(i-start)%3*380+9; y=(i-start)//3*510+25
            sheet.paste(im,(x,y));draw.text((x,y-18),f'{language} page {i+1}',fill='black')
        sheet.save(OUT/f'{language}_contact_{start//6+1}.png')
    for i in sorted(set([0,1]+[p-1 for p in conclusion])):
        doc[i].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False).save(OUT/f'{language}_page_{i+1}.png')
(OUT / 'validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(record,ensure_ascii=False,indent=2))
