from pathlib import Path
import hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).parent/'concrete_openings'
OUT.mkdir(exist_ok=True)
enpath=ROOT/'draft.en2027/main_en.tex'
en=enpath.read_text(encoding='utf8').splitlines()
tsv=ROOT/'draft.cn2027/provenance/paragraphs.tsv'
rows={int(x.split('\t',1)[0]):x.split('\t',1)[1] for x in tsv.read_text(encoding='utf8').splitlines()}
changes=[]
def edit(n,old_e,new_e,old_z,new_z):
    assert en[n-1].count(old_e)==1,(n,old_e)
    assert rows[n].count(old_z)==1,(n,old_z)
    before_e,before_z=en[n-1],rows[n]
    en[n-1]=before_e.replace(old_e,new_e);rows[n]=before_z.replace(old_z,new_z)
    changes.append(dict(line=n,old_en=before_e,new_en=en[n-1],old_zh=before_z,new_zh=rows[n]))

edit(22,'Consider an on-device learner whose stored synaptic weights adapt as new data arrive. Each update to programmable weights takes programming events. ','','考虑一个新数据持续到来的设备上学习器，它在可编程单元中保存突触权重。每次权重更新都会耗费编程事件。','')
edit(28,'Integer training and memory-based update rules offer useful neighbouring ideas. ','','整数训练和记忆更新规则提供了相邻思路。','')
edit(30,'TC-CRP assigns separate roles to learning and execution. On samples where the true class fails to beat its strongest competitor, class-discriminative votes','On samples where the true class fails to beat its strongest competitor, TC-CRP forms class-discriminative votes that','TC-CRP 让学习与执行各司其职。对于真实类别未胜过最强竞争类别的样本，类别判别投票','对于真实类别未胜过最强竞争类别的样本，TC-CRP 形成类别判别投票，')
edit(32,'The same executor also supports learning from historical signals. ','','同一执行器还支持利用历史信号学习。','')
edit(34,'Our contributions address three parts of learning under a limited write allowance. ','','本文的贡献对应有限写入额度下学习的三个环节。','')
edit(36,'Multiclass online learning has long adjusted parameters between the true class and a competing class. ','','多类在线学习长期通过真实类别与竞争类别之间的参数调整来学习。','')
edit(42,'Event-driven networks can be trained in several supervised ways. EventProp, for example,','EventProp','事件驱动网络存在多种监督训练方式。例如 EventProp','EventProp')
edit(58,r'Figure~\ref{fig:pipeline} summarises the pipeline; the subsections below define each step.',r'Figure~\ref{fig:pipeline} connects class-discriminative votes, coordinate ranking and paired weight transfers, with optional memory supplying priorities across batches.',r'图~\ref{fig:pipeline} 概括了这条流水线；以下各小节逐步定义其中的每一步。',r'图~\ref{fig:pipeline} 连接类别判别投票、坐标排序与成对权重转移，可选记忆为跨批更新提供优先级。')
edit(114,'The evaluation follows the execution chain.','The experiments test constraint preservation, the classification effect of directional selection, and the effects of accumulation and execution subtraction.','评估按执行链展开：','实验检验约束保持、方向选择对分类的作用，以及累积与执行扣除的影响。我们')
edit(130,r'Additional experiments in Appendix~\ref{app:routeb} test the mechanisms across settings.',r'Appendix~\ref{app:routeb} tests selection temperature, CIFAR-10 inputs, smaller weight bounds, new seeds, larger write budgets and the less restricted H1 rule.',r'附录~\ref{app:routeb} 的追加实验跨设置检验这些机制。',r'附录~\ref{app:routeb} 检验选择温度、CIFAR-10 输入、更小的权重边界、新种子、更大的写入预算及约束较少的 H1 规则。')
edit(176,'An existing five-method panel places TC-CRP among same-feature linear alternatives.','The same-feature comparison evaluates A, CUM and H2 alongside a zero-sum floating-point linear rule and a multiclass perceptron.','既有的五方法面板将 TC-CRP 放到同特征线性参照中定位。','同特征比较将 A、CUM、H2 与零和浮点线性规则及多类感知机一起评价。')
edit(183,'The experiments connect this execution mechanism to learning outcomes. ','','实验将这一执行机制与学习结果联系起来。','')
edit(427,'This appendix reports follow-up experiments added after the first draft.','The follow-up experiments added after the first draft vary selection temperature, task, weight bound, seed and write budget, and include a less restricted H1 reference.','本附录报告初稿之后的追加实验。','初稿之后的追加实验分别改变选择温度、任务、权重边界、种子和写入预算，并加入约束较少的 H1 参照。')
edit(589,'The following analyses study named calibration extensions using validation or fixed external vote streams.','The calibration analyses examine how demand rescaling changes class margins, temporal accumulation and tracking, using validation data or fixed external vote streams.','以下分析研究具名的标定扩展，使用验证数据或固定外生投票流。','标定分析使用验证数据或固定外生投票流，考察需求缩放如何改变类别间隔、时间累积与跟踪。')
for name in ['draft.en2027/main_en.tex','draft.en2027/main_en.pdf','draft.cn2027/main_zh.tex','draft.cn2027/main_zh.pdf','draft.cn2027/provenance/paragraphs.tsv','draft.cn2027/provenance/build_sync.py']:
    dest=OUT/'before'/name;assert not dest.exists()
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
old=enpath.read_text(encoding='utf8');new='\n'.join(en)+'\n'
for env in ['equation','tabular']:
    pattern=r'\\begin\{'+env+r'\}.*?\\end\{'+env+r'\}'
    assert re.findall(pattern,old,re.S)==re.findall(pattern,new,re.S)
assert re.findall(r'\\(?:citep|ref|label)\{[^}]*\}',old)==re.findall(r'\\(?:citep|ref|label)\{[^}]*\}',new)
assert en[18]==old.splitlines()[18]
enpath.write_text(new,encoding='utf8')
tsv.write_text(''.join(str(n)+'\t'+s+'\n' for n,s in rows.items()),encoding='utf8')
sha=hashlib.sha256(enpath.read_bytes()).hexdigest()
p=ROOT/'draft.cn2027/provenance/build_sync.py';s=p.read_text(encoding='utf8')
p.write_text(re.sub(r"assert sha\(source\)=='[a-f0-9]{64}'",'assert sha(source)=='+repr(sha),s),encoding='utf8')
for name in ['AGENTS.md','docs/research_context.md']:
    p=ROOT/name;s=p.read_text(encoding='utf8');anchor='最新稿以 `draft.en2027`／`draft.cn2027` 为准。'
    s=s.replace(anchor,anchor+' 全文段首和图表说明也应直接落到具体研究对象、机制或观察；避免“存在多种方式”“提供相邻思路”“将机制与结果联系起来”等可套用到任意论文的空泛铺垫。',1)
    p.write_text(s,encoding='utf8')
record=dict(source_sha256=sha,reviewed_paragraphs=len(rows),reviewed_captions=24,changed_paragraphs=len(changes),abstract_unchanged=True,equations_tables_citations_refs_unchanged=True,changes=changes)
(OUT/'changes.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
print('Revised',len(changes),'bilingual paragraph openings; abstract, equations, tables and citations unchanged.')
