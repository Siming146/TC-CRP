"""Sentence-level polish only: retain paragraph order, arguments and conclusions."""
from pathlib import Path
import hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
EN=ROOT/'draft.en2027/main_en.tex'
ZH=ROOT/'draft.cn2027/provenance'
assert hashlib.sha256(EN.read_bytes()).hexdigest()=='25530558312c2efb1251d1a24ee52bbf7327ae8f3a5dae15b1e4d91f664eab19'
for rel in ['draft.en2027/main_en.tex','draft.en2027/main_en.pdf','draft.cn2027/main_zh.tex','draft.cn2027/main_zh.pdf','draft.cn2027/provenance/paragraphs.tsv','draft.cn2027/provenance/build_sync.py']:
    target=HERE/'before'/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/rel,target)
edits=[
('It also preserves valid weights throughout training without a separate corrective update.',
 'By preserving valid weights at each update, this construction also removes the need for a separate corrective update.',
 '它还使权重在整个训练过程中保持有效，无须另行执行修正更新。',
 '通过在每次更新时保持权重有效，这一构造也省去了额外的修正更新。'),
('This is essential when the resource being limited is the sequence of modifications itself: inspecting only the final weights cannot determine how many writes have already been spent.',
 'Because the resource constraint applies to the sequence of modifications, enforcing it requires the write history alongside the final weights.',
 '当所限制的资源正是修改序列本身时，这一点尤为必要：只检查最终权重，无法判断已经支出了多少次写入。',
 '由于资源约束作用于修改序列本身，落实这一约束需要同时掌握最终权重与写入历史。'),
('TC-CRP directs these limited writes using class-discriminative votes.',
 'Within this write allowance, TC-CRP uses class-discriminative votes to choose which coordinates to modify.',
 'TC-CRP 用类别判别投票为这些有限写入确定方向。',
 '在这份写入额度内，TC-CRP 通过类别判别投票选择需要修改的坐标。'),
('The allocation of writes also extends across batches: a quota, a coordinate bound or the remaining budget can restrict how much of a learning signal is expressed immediately.',
 'These per-batch choices also raise a temporal allocation problem: a quota, a coordinate bound or the remaining budget can restrict how much of a learning signal is expressed immediately.',
 '写入分配还延伸到批次之间：配额、坐标边界或剩余预算都可能限制一批学习信号能够立即表达的程度。',
 '这些逐批选择还带来跨批次的分配问题：配额、坐标边界或剩余预算都可能限制一批学习信号能够立即表达的程度。'),
('This common construction makes it possible to examine separately the value of selecting a direction, retaining past signals and accounting for executed changes, while keeping the allowed parameter modifications fixed',
 'With the permitted parameter modifications held fixed, these rules let us distinguish the contributions of directional selection, retained signals and executed changes',
 '这一共同构造使我们能够在保持允许的参数修改方式不变的同时，分别考察方向选择、保留历史信号和计入已执行变化的作用',
 '在允许的参数修改方式保持不变的条件下，这三种规则使我们能够分别考察方向选择、保留历史信号和计入已执行变化的作用'),
('Experiments combine matched-write classification comparisons with controlled tests of update selection and memory',
 'We evaluate these choices through matched-write classification comparisons and controlled tests of update selection and memory',
 '实验结合配平写入次数的分类比较，以及针对更新选择与记忆的受控检验',
 '我们通过配平写入次数的分类比较，以及针对更新选择与记忆的受控检验，评价上述选择'),
('Memory variants attain higher mean accuracy than A on both primary image tasks and DVS Gesture, although the primary simultaneous intervals do not confirm the image-task gains.',
 'Memory variants attain higher mean accuracy than A on both primary image tasks and DVS Gesture; the primary simultaneous intervals for the image-task gains include zero.',
 '记忆变体在两项主要图像任务及 DVS Gesture 上的平均准确率均高于 A，但主要同时区间尚未确认图像任务上的增益。',
 '记忆变体在两项主要图像任务及 DVS Gesture 上的平均准确率均高于 A；图像任务增益的主要同时区间均包含零。'),
('Shared-vote experiments further isolate how execution subtraction changes action trajectories, connecting the memory rules to their effect on write allocation.',
 'Shared-vote experiments further isolate how execution subtraction changes action trajectories, showing how the memory rules redirect subsequent writes.',
 '共享投票实验进一步分离出执行扣除对动作轨迹的影响，将记忆规则与其对写入分配的作用联系起来。',
 '共享投票实验进一步分离出执行扣除对动作轨迹的影响，展示记忆规则如何改变后续写入的分配。'),
]
old_en=EN.read_text(encoding='utf8')
old_zh=(ZH/'paragraphs.tsv').read_text(encoding='utf8')
en,zh=old_en,old_zh
for a,b,c,d in edits:
    assert en.count(a)==1,a
    assert zh.count(c)==1,c
    en=en.replace(a,b)
    zh=zh.replace(c,d)
assert len(en.splitlines())==len(old_en.splitlines())
assert re.findall(r'\\(?:citep|ref|label)\{[^}]+\}',en)==re.findall(r'\\(?:citep|ref|label)\{[^}]+\}',old_en)
assert re.findall(r'\$[^$]*\$',en)==re.findall(r'\$[^$]*\$',old_en)
assert re.findall(r'\d+(?:\.\d+)?',en)==re.findall(r'\d+(?:\.\d+)?',old_en)
EN.write_text(en,encoding='utf8')
(ZH/'paragraphs.tsv').write_text(zh,encoding='utf8')
builder=ZH/'build_sync.py'
h=hashlib.sha256(EN.read_bytes()).hexdigest()
builder.write_text(re.sub(r"assert sha\(source\)=='[a-f0-9]{64}'", "assert sha(source)=='"+h+"'",builder.read_text(encoding='utf8')),encoding='utf8')
report={'english_source_sha256':h,'changed_lines':[i+1 for i,(a,b) in enumerate(zip(old_en.splitlines(),en.splitlines())) if a!=b], 'bilingual_edits':[{'before_en':a,'after_en':b,'before_zh':c,'after_zh':d} for a,b,c,d in edits], 'paragraph_order_unchanged':True,'numbers_math_citations_unchanged':True}
(HERE/'changes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('Applied eight bilingual phrase edits in four Introduction paragraphs.')
