from pathlib import Path
import hashlib,re,shutil,json
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
en=ROOT/'draft.en2027/main_en.tex'
builder=ROOT/'draft.cn2027/provenance/build_sync.py'
for rel in ['draft.en2027/main_en.tex','draft.en2027/main_en.pdf','draft.cn2027/main_zh.tex','draft.cn2027/main_zh.pdf','draft.cn2027/provenance/build_sync.py']:
    target=HERE/'before'/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/rel,target)
a=r'\title{TC-CRP: Budgeted Integer Learning through Zero-Sum Weight Transfers}'
b=r'\title{TC-CRP: Budgeted Integer Learning\\through Zero-Sum Weight Transfers}'
s=en.read_text(encoding='utf8');assert s.count(a)==1
en.write_text(s.replace(a,b),encoding='utf8')
a=r'\title{TC-CRP：通过零和权重转移进行预算受限的整数学习}'
b=r'\title{TC-CRP：通过零和权重转移\\进行预算受限的整数学习}'
s=builder.read_text(encoding='utf8');assert s.count(a)==1
s=s.replace(a,b)
h=hashlib.sha256(en.read_bytes()).hexdigest()
s=re.sub(r"assert sha\(source\)=='[a-f0-9]{64}'", "assert sha(source)=='"+h+"'",s)
builder.write_text(s,encoding='utf8')
print('Inserted semantic line breaks in both titles; no title wording or style changes.')
