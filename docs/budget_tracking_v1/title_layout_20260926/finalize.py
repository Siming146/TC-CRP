from pathlib import Path
import hashlib,re
ROOT=Path(__file__).resolve().parents[3]
note='**2026-09-26 标题排版修正（最新）：**中英文标题按语义显式分为两行，修复中文“学习”被拆开、末字孤立，以及英文首行词间距过大的问题。题目文字、字号和官方模板样式保持原样。英文 22 页，中文 19 页；第二页起逐页渲染与上一版完全一致。[修订记录](../docs/budget_tracking_v1/title_layout_20260926/README.md)。'
for folder,lang,reading in [('draft.en2027','en','reading_copy_en.md'),('draft.cn2027','zh','draft_zh.md')]:
    p=ROOT/folder/'README.md'
    s=p.read_text(encoding='utf8').replace('语言润色（最新）','语言润色（此前版本）')
    title,rest=s.split('\n',1)
    s=title+'\n\n'+note+'\n'+rest
    for name in [f'main_{lang}.tex',f'main_{lang}.pdf',reading]:
        h=hashlib.sha256((ROOT/folder/name).read_bytes()).hexdigest()[:16]
        s=re.sub(r'(\| `'+re.escape(name)+r'` \| `)[a-f0-9]+(` \|)',lambda m:m[1]+h+m[2],s)
    p.write_text(s,encoding='utf8')
print('Delivery notes and hashes refreshed.')
