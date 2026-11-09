from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
note='**2026-09-26 引言结构修订（最新）：**按用户批准的节奏同步重写中英文引言：前两段各三句，随后三段展开方法（约 500 英文词），倒数第二部分概述实验，最后列出三条贡献。摘要、核心公式、实验表格及引言之后的正文与附录保持原样。英文全文 23 页／正文 9 页；中文全文 19 页／正文 7 页。PDF 与阅读版同步。[修订记录](../docs/budget_tracking_v1/introduction_rhythm_20260926/README.md)。'
for folder,lang,pages,body,reading in [('draft.en2027','en',23,9,'reading_copy_en.md'),('draft.cn2027','zh',19,7,'draft_zh.md')]:
    p=ROOT/folder/'README.md'
    s=p.read_text(encoding='utf8')
    s=s.replace('全文段首修订（最新）','全文段首修订（此前版本）')
    title,rest=s.split('\n',1)
    s=title+'\n\n'+note+'\n'+rest
    s=re.sub(r'(- `main_'+lang+r'\.pdf`：成品 PDF，)\d+( 页，正文在第 )\d+( 页结束。)',lambda m:m[1]+str(pages)+m[2]+str(body)+m[3],s)
    for name in [f'main_{lang}.tex',f'main_{lang}.pdf',reading]:
        h=hashlib.sha256((ROOT/folder/name).read_bytes()).hexdigest()[:16]
        s=re.sub(r'(\| `'+re.escape(name)+r'` \| `)[a-f0-9]+(` \|)',lambda m:m[1]+h+m[2],s)
    p.write_text(s,encoding='utf8')
preference='> **2026-09-26 用户批准的引言节奏：**首段用 2–3 句直接说明脉冲时序学习任务和训练必要性；第二段用 2–3 句介绍具体既有方法及其与本文问题的缺口；第三段开始用 1–3 段展开方法及其解决问题的价值；倒数第二部分概述已有实验成果；最后明确列出 contributions。本轮采用三段方法介绍，重点说明有限写入分配、约束内生于更新的必要性以及 A/CUM/H2 的历史优先级。保持摘要既定的具体仿生来源开场，中英文同步，核心机制和数据不变。'
for rel in ['AGENTS.md','docs/research_context.md']:
    p=ROOT/rel
    s=p.read_text(encoding='utf8')
    title,rest=s.split('\n',1)
    p.write_text(title+'\n\n'+preference+'\n'+rest,encoding='utf8')
p=HERE/'validation.json'
v=json.loads(p.read_text(encoding='utf8'))
v['visual_review']={'rendered_pages':42,'contact_sheets_reviewed':8,'intro_pages_reviewed_at_full_size':True,'notes':'No overlaps or clipping. Normal page breaks within the English contribution list; Chinese final table occupies a float page.'}
v['reading_copies']={rel:hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() for rel in ['draft.en2027/reading_copy_en.md','draft.cn2027/draft_zh.md']}
p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('Updated delivery notes, current hashes, writing preferences and validation record.')
