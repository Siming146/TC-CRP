"""Expand the three method paragraphs after checking the first PDF layout."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[3]
EN=ROOT/'draft.en2027/main_en.tex'
ZH=ROOT/'draft.cn2027/provenance'
en=EN.read_text(encoding='utf8').splitlines()
append={
26:" The guarantee applies along the learning trajectory, where each completed update must remain usable for the next decision. This is essential when the resource being limited is the sequence of modifications itself: inspecting only the final weights cannot determine how many writes have already been spent.",
28:" The rule turns a potentially dense vote into a sparse set of actual weight changes. A small per-row quota directly limits modification work while allowing all input coordinates to compete for that quota. The optimisation statement explains why the chosen endpoints are useful: among the prescribed unit changes in that setting, they follow the priority signal most closely.",
30:" Accumulation lets information from earlier batches influence a later choice even when the immediate write quota is small. Execution subtraction distinguishes demand already expressed through committed actions from demand merely retained in memory. Comparing CUM with H2 therefore tests a specific question about learning history: whether using the record of executed changes improves allocation beyond accumulation alone.",
}
zh={
26:'这一保证覆盖整段学习轨迹，使每次完成的更新都能直接用于下一次判别。当所限制的资源正是修改序列本身时，这一点尤为必要：只检查最终权重，无法判断已经支出了多少次写入。',
28:'这一规则将可能稠密的投票转化为稀疏的实际权重变化。较小的逐行配额直接限制修改工作量，同时允许所有输入坐标竞争这份配额。最优化性质则解释了所选端点为何有用：在该条件下规定的单位变化中，它们最贴合优先级信号。',
30:'即使当前写入配额较小，累积也能让较早批次的信息影响后续选择。执行扣除则区分已经通过提交动作表达的需求与仅保留在记忆中的需求。因此，CUM 与 H2 的比较检验了一个具体的学习历史问题：在单纯累积之外，利用已执行变化的记录是否能进一步改善分配。',
}
for n,t in append.items():
    assert t not in en[n-1]
    en[n-1]+=t
EN.write_text('\n'.join(en)+'\n',encoding='utf8')
p=ZH/'paragraphs.tsv'
rows=[]
for line in p.read_text(encoding='utf8').splitlines():
    n,t=line.split('\t',1)
    rows.append(n+'\t'+t+zh.get(int(n),''))
p.write_text('\n'.join(rows)+'\n',encoding='utf8')
p=ZH/'build_sync.py'
h=hashlib.sha256(EN.read_bytes()).hexdigest()
p.write_text(re.sub(r"assert sha\(source\)=='[a-f0-9]{64}'", "assert sha(source)=='"+h+"'",p.read_text(encoding='utf8')),encoding='utf8')
p=Path(__file__).parent/'changes.json'
changes=json.loads(p.read_text(encoding='utf8'))
changes['english_source_sha256']=h
changes['english_paragraph_word_counts']={n:len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",en[n-1])) for n in [22,24,26,28,30,32,34]}
p.write_text(json.dumps(changes,indent=2)+'\n',encoding='utf8')
print(json.dumps(changes,indent=2))
