from pathlib import Path
import hashlib,json,re
import pymupdf
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
report={}
for lang,folder in [('en','draft.en2027'),('zh','draft.cn2027')]:
    src=ROOT/folder/f'main_{lang}.tex'
    before=(HERE/'before'/folder/src.name).read_text(encoding='utf8')
    after=src.read_text(encoding='utf8')
    a,b=before.splitlines(),after.splitlines()
    assert len(a)==len(b)
    changed=[n+1 for n,(x,y) in enumerate(zip(a,b)) if x!=y]
    assert len(changed)==4,changed
    for env in ['abstract','equation','tabular']:
        pat=r'\\begin\{'+env+r'\}.*?\\end\{'+env+r'\}'
        assert re.findall(pat,before,re.S)==re.findall(pat,after,re.S),env
    assert before[before.index(r'\section{Related Work}' if lang=='en' else r'\section{相关工作}'):]==after[after.index(r'\section{Related Work}' if lang=='en' else r'\section{相关工作}'):]
    intro=after.split(r'\label{sec:intro}',1)[1].split(r'\section',1)[0]
    assert intro.count(r'\item ')==3
    log=(ROOT/folder/f'main_{lang}.log').read_text(errors='replace')
    for bad in ['Overfull','Missing character','Label(s) may have changed','undefined references','undefined citations']:
        assert bad not in log,(lang,bad)
    pdf=ROOT/folder/f'main_{lang}.pdf'
    doc=pymupdf.open(pdf)
    references=[i+1 for i,p in enumerate(doc) if re.search(r'(?m)^(References|参考文献)\s*$',p.get_text())]
    record={'pages':len(doc),'references_pages':references,'changed_source_lines':changed,
            'abstract_and_post_introduction_source_unchanged':True,
            'display_equations_and_tables_unchanged':True,
            'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),
            'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
    report[lang]=record
    for start in range(0,len(doc),6):
        sheet=Image.new('RGB',(1140,1020),'#dddddd');draw=ImageDraw.Draw(sheet)
        for i in range(start,min(start+6,len(doc))):
            pix=doc[i].get_pixmap(matrix=pymupdf.Matrix(.59,.59),alpha=False)
            x=(i-start)%3*380+9;y=(i-start)//3*510+25
            sheet.paste(Image.frombytes('RGB',[pix.width,pix.height],pix.samples),(x,y))
            draw.text((x,y-18),f'{lang} page {i+1}',fill='black')
        sheet.save(HERE/f'{lang}_contact_{start//6+1}.png')
    for i in range(3):
        doc[i].get_pixmap(matrix=pymupdf.Matrix(1.4,1.4),alpha=False).save(HERE/f'{lang}_page_{i+1}.png')
(HERE/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(report,ensure_ascii=False,indent=2))

