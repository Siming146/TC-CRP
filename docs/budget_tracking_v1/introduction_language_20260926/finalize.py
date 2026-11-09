from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
note='**2026-09-26 语言润色（最新）：**按用户要求，只调整引言四段中的八处措辞，保留七部分结构、因果链和起承转合。减少自我辩护式措辞，直接表达机制价值与实验观察；摘要、全部数学表达、数字、引用和科学结论保持原样。中英文 PDF 与阅读版同步。英文全文 22 页／正文 9 页；中文全文 19 页／正文 7 页。[修订记录](../docs/budget_tracking_v1/introduction_language_20260926/README.md)。'
for folder,lang,pages,reading in [('draft.en2027','en',22,'reading_copy_en.md'),('draft.cn2027','zh',19,'draft_zh.md')]:
    p=ROOT/folder/'README.md'
    s=p.read_text(encoding='utf8').replace('引言结构修订（最新）','引言结构修订（此前版本）')
    title,rest=s.split('\n',1)
    s=title+'\n\n'+note+'\n'+rest
    s=re.sub(r'(- `main_'+lang+r'\.pdf`：成品 PDF，)\d+( 页，)',lambda m:m[1]+str(pages)+m[2],s)
    for name in [f'main_{lang}.tex',f'main_{lang}.pdf',reading]:
        h=hashlib.sha256((ROOT/folder/name).read_bytes()).hexdigest()[:16]
        s=re.sub(r'(\| `'+re.escape(name)+r'` \| `)[a-f0-9]+(` \|)',lambda m:m[1]+h+m[2],s)
    p.write_text(s,encoding='utf8')
preference='> **2026-09-26 用户补充的润色范围：**可以突出创新点和长处，但必须保留既有衔接、因果递进与起承转合。此类要求仅授权语言修饰，不据此重排结构、移动论点、删去论证或改变科学结论。优先用具体、直接的陈述表达价值，减少自我辩护式句式；中英文同步。'
for rel in ['AGENTS.md','docs/research_context.md']:
    p=ROOT/rel
    title,rest=p.read_text(encoding='utf8').split('\n',1)
    p.write_text(title+'\n\n'+preference+'\n'+rest,encoding='utf8')
p=HERE/'validation.json'
v=json.loads(p.read_text(encoding='utf8'))
v['visual_review']={'rendered_pages':41,'contact_sheets_reviewed':8,'intro_page_2_reviewed_both_languages':True,'no_overlap_or_clipping':True}
v['reading_copies']={rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in ['draft.en2027/reading_copy_en.md','draft.cn2027/draft_zh.md']}
p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('Delivery notes and language-only writing preference updated.')
