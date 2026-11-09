from pathlib import Path
import hashlib,json,re
import pymupdf
from PIL import Image,ImageDraw
root=Path(__file__).resolve().parents[3]
out=Path(__file__).parent/'concrete_openings'
changes=json.loads((out/'changes.json').read_text(encoding='utf8'))
record={}
for lang,folder in [('en','draft.en2027'),('zh','draft.cn2027')]:
    src=root/folder/f'main_{lang}.tex'
    before=(out/'before'/folder/src.name).read_text(encoding='utf8');after=src.read_text(encoding='utf8')
    assert len(before.splitlines())==len(after.splitlines())
    assert sum(a!=b for a,b in zip(before.splitlines(),after.splitlines()))==14
    for env in ['equation','tabular','abstract']:
        pattern=r'\\begin\{'+env+r'\}.*?\\end\{'+env+r'\}'
        assert re.findall(pattern,before,re.S)==re.findall(pattern,after,re.S)
    assert re.findall(r'\\(?:citep|ref|label)\{[^}]*\}',before)==re.findall(r'\\(?:citep|ref|label)\{[^}]*\}',after)
    log=(root/folder/f'main_{lang}.log').read_text(errors='replace')
    for bad in ['Overfull','Missing character','Label(s) may have changed','undefined references','undefined citations']:assert bad not in log,(lang,bad)
    pdf=root/folder/f'main_{lang}.pdf';doc=pymupdf.open(pdf)
    record[lang]=dict(pages=len(doc),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),changed_paragraphs=14,abstract_equations_tables_citations_unchanged=True,references_pages=[i+1 for i,p in enumerate(doc) if re.search(r'(?m)^(References|参考文献)\s*$',p.get_text())])
    for start in range(0,len(doc),6):
        sheet=Image.new('RGB',(1140,1020),'#dddddd');draw=ImageDraw.Draw(sheet)
        for i in range(start,min(start+6,len(doc))):
            pix=doc[i].get_pixmap(matrix=pymupdf.Matrix(.59,.59),alpha=False)
            x=(i-start)%3*380+9;y=(i-start)//3*510+25
            sheet.paste(Image.frombytes('RGB',[pix.width,pix.height],pix.samples),(x,y));draw.text((x,y-18),f'{lang} page {i+1}',fill='black')
        sheet.save(out/f'{lang}_contact_{start//6+1}.png')
(out/'validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(record,ensure_ascii=False,indent=2))
