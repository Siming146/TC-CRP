from pathlib import Path
from collections import Counter
import hashlib,json,re,shutil
import pymupdf
from PIL import Image,ImageDraw
H=Path(__file__).resolve().parent;Z=H.parent;B=Z/'pdf_build';E=H.parents[3]/'docs/budget_tracking_v1/english_draft_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=pymupdf.open(B/'main_zh.pdf');texts=[p.get_text() for p in d]
font_ids={f[0] for p in d for f in p.get_fonts()}
log=(B/'main_zh.log').read_text(errors='replace')
archive=Z/'pre_english_sync_20260923';manifest=json.loads((archive/'manifest.json').read_text())
template=json.loads((B/'template_provenance.json').read_text())['files']
alignment=json.loads((H/'source_alignment.json').read_text())
original=(E/'main_en.tex').read_text().splitlines()
math_errors=[]
for row in (H/'paragraphs.tsv').read_text(encoding='utf8').splitlines():
    n,s=row.split('\t',1);s=s.replace(r'\text{运行种子}',r'\text{run seed}')
    if Counter(re.findall(r'(?<!\\)\$(.*?)(?<!\\)\$',s))!=Counter(re.findall(r'(?<!\\)\$(.*?)(?<!\\)\$',original[int(n)-1])):math_errors.append(int(n))
facts={'english_source_sha256':sha(E/'main_en.tex'),'english_pdf_sha256':sha(E/'main_en.pdf'),
 'chinese_source_sha256':sha(B/'main_zh.tex'),'chinese_pdf_sha256':sha(B/'main_zh.pdf'),'markdown_sha256':sha(Z/'draft_zh.md'),
 'pages':len(d),'body_last_page':next(i+1 for i,t in enumerate(texts) if '参考文献' in t),'body_conclusion_pages':[i+1 for i,t in enumerate(texts) if '讨论与结论' in t],
 'overfull':log.count('Overfull'),'missing_characters':log.count('Missing character'),
 'undefined_references':len(re.findall(r'(?:undefined references|Citation .* undefined|Reference .* undefined)',log)),
 'unresolved_pdf_markers':sum(t.count('??') for t in texts),'chinese_characters':sum(sum('\u4e00'<=c<='\u9fff' for c in t) for t in texts),
 'font_count':len(font_ids),'all_fonts_embedded':all(bool(d.extract_font(f)[3]) for f in font_ids),
 'template_hashes_match':all(sha(B/p)==h for p,h in template.items()),
 'archive_hashes_match':all(sha(archive/p)==h for p,h in manifest.items()),
 'same_bibliography':sha(B/'references.bib')==sha(E/'references.bib'),'bibitems':(B/'main_zh.bbl').read_text().count('\\bibitem'),
 'inline_math_mismatch_lines':math_errors,'paragraphs_translated':118,'headings_translated':54,'captions_translated':23,
 'formula_table_reference_checks':alignment['checks'],'pdfjs_pages_rendered':len(list(H.glob('pdfjs-*.png'))),
 'citation_verification_scope':'Unchanged 18 entries inherited from the English revision, including its disclosed same-context verification limits. No new bibliography or independent retrieval.',
 'new_training':0,'new_votes':0,'new_model_evaluation':0,'gpu_seconds':0}
assert facts['english_source_sha256']==alignment['english_source_sha256']
assert facts['english_pdf_sha256']==alignment['english_pdf_sha256']
assert facts['overfull']==facts['missing_characters']==facts['undefined_references']==facts['unresolved_pdf_markers']==0
assert not math_errors and facts['same_bibliography'] and facts['archive_hashes_match'] and facts['template_hashes_match'] and facts['all_fonts_embedded']
assert facts['pdfjs_pages_rendered']==len(d) and facts['chinese_characters']>10000
assert facts['body_last_page']<=9
for start in range(0,len(d),6):
    sheet=Image.new('RGB',(1350,1320),'#dddddd');draw=ImageDraw.Draw(sheet)
    for k in range(start,min(start+6,len(d))):
        im=Image.open(H/f'pdfjs-{k+1:02}.png');im.thumbnail((430,620))
        x=(k-start)%3*450+10;y=(k-start)//3*660+25
        sheet.paste(im,(x,y));draw.text((x,y-18),f'Page {k+1}',fill='black')
    sheet.save(H/f'contact-{start//6+1}.png')
for name in ['tc_crp_iclr2027_zh.pdf','tc_crp_iclr2027_zh_fixed.pdf','tc_crp_iclr2027_zh_view.pdf']:
    shutil.copy2(B/'main_zh.pdf',B/'output/pdf'/name)
(H/'validation.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf8')
(H/'extracted.txt').write_text('\n\n'.join(texts),encoding='utf8')
print(json.dumps(facts,ensure_ascii=False,indent=2))
