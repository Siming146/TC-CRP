from pathlib import Path
import hashlib, json, re, sys
import pymupdf
from PIL import Image, ImageDraw

root=Path(__file__).resolve().parents[3]
out=Path(__file__).resolve().parent/(sys.argv[1] if len(sys.argv)>1 else 'abstract_style_restore')
record={}
for lang,folder in [('en','draft.en2027'),('zh','draft.cn2027')]:
    source=root/folder/f'main_{lang}.tex'
    before=(out/'before'/folder/source.name).read_text(encoding='utf8')
    after=source.read_text(encoding='utf8')
    strip=lambda s:re.sub(r'\\begin\{abstract\}.*?\\end\{abstract\}','ABSTRACT',s,flags=re.S)
    assert strip(before)==strip(after)
    log=(root/folder/f'main_{lang}.log').read_text(errors='replace')
    for bad in ['Overfull','Missing character','Label(s) may have changed','undefined references','undefined citations']:
        assert bad not in log,(lang,bad)
    pdf=root/folder/f'main_{lang}.pdf'
    doc=pymupdf.open(pdf)
    assert all('??' not in p.get_text() for p in doc)
    record[lang]={'pages':len(doc),'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'only_abstract_changed':True,'references_pages':[i+1 for i,p in enumerate(doc) if re.search(r'(?m)^(References|参考文献)\s*$',p.get_text())]}
    doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False).save(out/f'{lang}_page1.png')
    for start in range(0,len(doc),6):
        sheet=Image.new('RGB',(1140,1020),'#dddddd');draw=ImageDraw.Draw(sheet)
        for i in range(start,min(start+6,len(doc))):
            pix=doc[i].get_pixmap(matrix=pymupdf.Matrix(.59,.59),alpha=False)
            x=(i-start)%3*380+9;y=(i-start)//3*510+25
            sheet.paste(Image.frombytes('RGB',[pix.width,pix.height],pix.samples),(x,y));draw.text((x,y-18),f'{lang} page {i+1}',fill='black')
        sheet.save(out/f'{lang}_contact_{start//6+1}.png')
(out/'validation.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(record,ensure_ascii=False,indent=2))
