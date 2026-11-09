from pathlib import Path
import hashlib,json,re
import pymupdf
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
report={}
for lang,folder in [('en','draft.en2027'),('zh','draft.cn2027')]:
    stem=f'main_{lang}'
    before=(HERE/'before'/folder/(stem+'.tex')).read_text(encoding='utf8')
    src=ROOT/folder/(stem+'.tex')
    after=src.read_text(encoding='utf8')
    old_lines,new_lines=before.splitlines(),after.splitlines()
    changes=[(a,b) for a,b in zip(old_lines,new_lines) if a!=b]
    assert len(changes)==1 and changes[0][0].startswith(r'\title{'),changes
    assert changes[0][0].replace(' ','')==changes[0][1].replace(r'\\','').replace(' ','')
    log=(ROOT/folder/(stem+'.log')).read_text(errors='replace')
    for bad in ['Overfull','Missing character','Label(s) may have changed','undefined references','undefined citations']:
        assert bad not in log,(lang,bad)
    pdf=ROOT/folder/(stem+'.pdf')
    old=pymupdf.open(HERE/'before'/folder/(stem+'.pdf'))
    new=pymupdf.open(pdf)
    assert len(old)==len(new)
    identical=[]
    for i in range(len(new)):
        clip=pymupdf.Rect(0,130,new[i].rect.width,new[i].rect.height) if i==0 else None
        identical.append(old[i].get_pixmap(clip=clip).samples==new[i].get_pixmap(clip=clip).samples)
    assert all(identical[1:]),(lang,identical)
    new[0].get_pixmap(matrix=pymupdf.Matrix(1.4,1.4),alpha=False).save(HERE/f'{lang}_page_1.png')
    report[lang]={'pages':len(new),'only_title_line_changed':True,'render_identical_from_page_2':True,'first_page_below_title_pixel_identical':identical[0],'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
(HERE/'validation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print(json.dumps(report,indent=2))
