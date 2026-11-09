from pathlib import Path
import hashlib,json,re,shutil
root=Path(__file__).resolve().parents[3]
out=Path(__file__).parent/'biomimetic_opening'
out.mkdir(exist_ok=True)
for name in ['draft.en2027/main_en.tex','draft.en2027/main_en.pdf','draft.cn2027/main_zh.tex','draft.cn2027/main_zh.pdf','draft.cn2027/provenance/paragraphs.tsv']:
    dest=out/'before'/name
    assert not dest.exists()
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(root/name,dest)
old_en='Learning in the physical world relies on finite material resources: biological synapses have bounded capacity, and their changes are constrained by the units that constitute them.'
new_en='Biological synapses have bounded capacity, and their changes are constrained by the units that constitute them.'
old_zh='物理世界中的学习依托有限的物质资源：生物突触的容量有界，其变化也受到组成单元的限制。'
new_zh='生物突触的容量有界，其变化受到组成单元的限制。'
for name,a,b in [('draft.en2027/main_en.tex',old_en,new_en),('draft.cn2027/provenance/paragraphs.tsv',old_zh,new_zh)]:
    p=root/name;s=p.read_text(encoding='utf8');assert s.count(a)==1
    p.write_text(s.replace(a,b),encoding='utf8')
p=root/'draft.cn2027/provenance/build_sync.py';s=p.read_text(encoding='utf8')
sha=hashlib.sha256((root/'draft.en2027/main_en.tex').read_bytes()).hexdigest()
p.write_text(re.sub(r"assert sha\(source\)=='[a-f0-9]{64}'",'assert sha(source)=='+repr(sha),s),encoding='utf8')
for name in ['AGENTS.md','docs/research_context.md']:
    p=root/name;s=p.read_text(encoding='utf8')
    s=s.replace('先写物理世界／生物突触的容量和组成单元限制，再写实际可编程突触器件的对应约束，','直接从具体仿生来源（生物突触的容量和组成单元特征）起笔，自然过渡到实际可编程突触器件的对应问题；不用“物理世界的限制”“物理世界中的学习”等泛化开场，')
    p.write_text(s,encoding='utf8')
for name in ['draft.en2027/README.md','draft.cn2027/README.md']:
    p=root/name;s=p.read_text(encoding='utf8')
    s=s.replace('“物理世界的限制 → 实际器件的对应问题 → 学习问题与方法价值”','“生物突触的具体特征 → 实际器件的对应问题 → 学习问题与方法价值”')
    p.write_text(s,encoding='utf8')
p=Path(__file__).parent/'narrative_plan_zh.md';s=p.read_text(encoding='utf8')
s=s.replace('第 19 行的开头保持：物理世界／生物突触的有限资源 → 实际可编程器件的对应限制','第 19 行按用户最新更正：直接从生物突触的容量与组成单元特征起笔 → 实际可编程器件的对应问题')
s=s.replace('此偏好已写入 AGENTS.md 和长期记忆，不采用模板替换它。','此偏好已写入 AGENTS.md 和长期记忆，不采用模板替换它。不使用“物理世界的限制”“物理世界中的学习”等泛化开场。本方案原检查行号仍适用；摘要首句此后按用户更正作了这一处局部修改。')
p.write_text(s,encoding='utf8')
(out/'changes.json').write_text(json.dumps(dict(old_en=old_en,new_en=new_en,old_zh=old_zh,new_zh=new_zh,source_sha256=sha),ensure_ascii=False,indent=2),encoding='utf8')
print('Updated abstract opening, author preference, and narrative plan.')
