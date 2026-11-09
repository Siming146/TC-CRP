"""Apply the approved seven-part Introduction to the current bilingual drafts."""
from pathlib import Path
import hashlib, json, re, shutil

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EN = ROOT / 'draft.en2027/main_en.tex'
ZH = ROOT / 'draft.cn2027/provenance'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(EN) == '260fcdd77cefe20bcdf6df761d2c72a59ef9441f01452585525a054b0181e594'
files = ['draft.en2027/main_en.tex', 'draft.en2027/main_en.pdf',
         'draft.en2027/README.md', 'draft.cn2027/main_zh.tex',
         'draft.cn2027/main_zh.pdf', 'draft.cn2027/README.md',
         'draft.cn2027/provenance/paragraphs.tsv',
         'draft.cn2027/provenance/build_sync.py']
for rel in files:
    dest = HERE / 'before' / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / rel, dest)

en = {
22: r'''Learning from spike timing requires adjusting synaptic weights so that temporal input patterns support reliable decisions. For on-device adaptation, this learning must operate through the parameter changes available to the synaptic implementation: multi-memristive synapses use programming pulses, and analog in-memory training must account for conductance range and device endurance \citep{BOYBAT18,RASCH24}. Allocating a finite number of writes to useful weight changes is therefore a concrete training problem for classifiers that read spike or event timing.''',
24: r'''EventProp provides exact gradients for spiking networks, while NITRO-D develops integer-only neural-network training \citep{EP21,NITRO25}. Error feedback carries information across compressed updates, including in constrained optimisation, and residual learning addresses non-ideal pulse responses in resistive devices \citep{EF19,SAFE25,AIMC26}. These advances motivate a further question when integer unit steps, row conservation and a cumulative write limit are required together: how should a learning signal select useful parameter changes while satisfying all three requirements throughout training?''',
26: r'''To address these issues, we introduce TC-CRP, a supervised learning rule that allocates a finite write allowance through zero-sum integer weight transfers. We study a classifier that reads integer first-spike latencies and assigns classes with linear scores. Its elementary update adds one to one coordinate and subtracts one from another in the same weight row, preserving the row sum at a cost of two unit writes. The rule admits a pair only when both coordinates remain within bounds and the remaining budget covers the complete transfer. This construction makes the modification cost controllable at every update: even a later reversal consumes additional writes, so the budget accounts for the full learning history. It also preserves valid weights throughout training without a separate corrective update.''',
28: r'''TC-CRP directs these limited writes using class-discriminative votes. When the true class fails to beat its strongest competitor, the input contributes positively to the true-class row and negatively to the competing row; aggregated votes then rank coordinates within each active row. Selecting at most $k$ pairs limits each row to $2k$ unit writes per batch, while the cumulative count $J$ controls total parameter modification. Under full unobstructed execution, ranked selection maximises per-row linear alignment with the priority signal over the prescribed unit-action set. Zero row sums additionally make class scores invariant to a common additive shift of the encoded latencies. Thus the same paired action supports directed learning, a controlled write cost and sensitivity to relative encoded timing.''',
30: r'''The allocation of writes also extends across batches: a quota, a coordinate bound or the remaining budget can restrict how much of a learning signal is expressed immediately. We therefore compare three ways of assigning priorities within the same action set. The default rule A uses the current signal; CUM carries accumulated centred demand; H2 additionally subtracts committed actions, allowing subsequent priorities to reflect both demand and execution history. All three share the same integer, row-balance, bound and budget guarantees. This common construction makes it possible to examine separately the value of selecting a direction, retaining past signals and accounting for executed changes, while keeping the allowed parameter modifications fixed (Section~\ref{sec:rules}).''',
32: r'''Experiments combine matched-write classification comparisons with controlled tests of update selection and memory (Section~\ref{sec:exp}). At the fixed terminal write count, A exceeds the specified random-coordinate control by 76.554 percentage points on MNIST and 66.620 on Fashion-MNIST, demonstrating the value of directional selection. Memory variants attain higher mean accuracy than A on both primary image tasks and DVS Gesture, although the primary simultaneous intervals do not confirm the image-task gains. Shared-vote experiments further isolate how execution subtraction changes action trajectories, connecting the memory rules to their effect on write allocation.''',
34: r'''Our contributions are threefold. \begin{itemize}\item \textbf{Learning with a controllable write cost.} TC-CRP allocates a finite parameter-modification allowance through supervised zero-sum unit transfers, enforcing the cumulative limit throughout training (Section~\ref{sec:setup}).\item \textbf{Constraint-preserving, directed updates.} Complete pairs retain integer weights, row balance and bounds; ranked selection has an exact alignment objective under full unobstructed execution (Section~\ref{sec:theory}).\item \textbf{Evidence on direction and memory.} Matched-write comparisons and shared-vote tests establish the role of directional selection and isolate how historical demand and executed actions shape subsequent updates (Section~\ref{sec:exp}).\end{itemize}''',
}
zh = {
22: r'''利用脉冲时序进行学习，需要调整突触权重，使时间输入模式能够支持可靠的判别。对于端侧适应，这一学习过程需要通过突触实现所支持的参数变化来完成：多忆阻器突触使用编程脉冲，模拟存内训练也需要考虑电导范围与器件耐久度 \citep{BOYBAT18,RASCH24}。因此，如何将有限次数的写入分配给有用的权重变化，是脉冲或事件时序分类器面临的具体训练问题。''',
24: r'''EventProp 为脉冲网络提供精确梯度，NITRO-D 则研究纯整数神经网络训练 \citep{EP21,NITRO25}。误差反馈在压缩更新之间保留信息，也已用于受约束优化；残差学习则用于处理阻性器件的非理想脉冲响应 \citep{EF19,SAFE25,AIMC26}。当整数单位步、行和守恒与累计写入上限需要同时满足时，这些进展引出一个进一步的问题：学习信号应如何选择有用的参数变化，并在整个训练过程中持续满足这三项要求？''',
26: r'''为解决上述问题，我们提出 TC-CRP，一种通过零和整数权重转移分配有限写入额度的监督学习规则。我们研究读取整数首脉冲时刻、通过线性得分判别类别的分类器。其基本更新将同一权重行的一个坐标加一、另一个坐标减一，以两次单位写入保持行和。只有当两个坐标均保持在边界内，且剩余预算足以覆盖完整转移时，规则才允许提交该配对。这样的构造使每次更新的修改成本都可控：即使后来撤销某次变化，也会消耗新的写入，因此预算覆盖的是完整学习历史。它还使权重在整个训练过程中保持有效，无须另行执行修正更新。''',
28: r'''TC-CRP 用类别判别投票为这些有限写入确定方向。当真实类别未胜过最强竞争类别时，输入对真实类别行作正向贡献，对竞争类别行作负向贡献；聚合后的投票随后在各活跃行内排列坐标。每批每行至多选择 $k$ 个配对，将该行的写入限制为 $2k$ 次单位写入，同时由累计计数 $J$ 控制参数修改总量。在完整且无阻塞执行时，排序选择在规定的单位动作集上最大化与优先级信号的逐行线性对齐。零行和还使类别得分对编码时刻的共同加性平移保持不变。因此，同一种配对动作同时支持有方向的学习、可控的写入成本，以及对编码后相对时序的响应。''',
30: r'''写入分配还延伸到批次之间：配额、坐标边界或剩余预算都可能限制一批学习信号能够立即表达的程度。因此，我们在相同动作集内比较三种优先级分配方式。默认规则 A 使用当前信号；CUM 携带累计中心化需求；H2 进一步扣除已提交动作，使后续优先级同时反映需求与执行历史。三者共享相同的整数、行平衡、边界与预算保证。这一共同构造使我们能够在保持允许的参数修改方式不变的同时，分别考察方向选择、保留历史信号和计入已执行变化的作用（第~\ref{sec:rules} 节）。''',
32: r'''实验结合配平写入次数的分类比较，以及针对更新选择与记忆的受控检验（第~\ref{sec:exp} 节）。在固定终点写入次数下，A 在 MNIST 和 Fashion-MNIST 上分别超过指定随机坐标对照 76.554 和 66.620 个百分点，展示了方向选择的价值。记忆变体在两项主要图像任务及 DVS Gesture 上的平均准确率均高于 A，但主要同时区间尚未确认图像任务上的增益。共享投票实验进一步分离出执行扣除对动作轨迹的影响，将记忆规则与其对写入分配的作用联系起来。''',
34: r'''本文的贡献包括三点。\begin{itemize}\item \textbf{写入成本可控的学习。}TC-CRP 通过受监督信号引导的零和单位转移分配有限参数修改额度，并在整个训练过程中落实累计上限（第~\ref{sec:setup} 节）。\item \textbf{保持约束且有方向的更新。}完整配对保持整数权重、行平衡与边界；排序选择在完整且无阻塞执行时具有精确的对齐目标（第~\ref{sec:theory} 节）。\item \textbf{方向与记忆的实验证据。}配平写入次数的比较和共享投票检验确立方向选择的作用，并分离历史需求与已执行动作如何塑造后续更新（第~\ref{sec:exp} 节）。\end{itemize}''',
}
old = EN.read_text(encoding='utf8').splitlines()
new = old.copy()
for n, text in en.items():
    new[n-1] = text
assert [n+1 for n,(a,b) in enumerate(zip(old,new)) if a!=b] == list(en)
EN.write_text('\n'.join(new)+'\n', encoding='utf8')
mapping = ZH / 'paragraphs.tsv'
rows = mapping.read_text(encoding='utf8').splitlines()
out = []
for row in rows:
    n, text = row.split('\t',1)
    out.append(n+'\t'+zh.get(int(n), text))
mapping.write_text('\n'.join(out)+'\n', encoding='utf8')
builder = ZH / 'build_sync.py'
text = builder.read_text(encoding='utf8')
text, count = re.subn(r"assert sha\(source\)=='[a-f0-9]{64}'", "assert sha(source)=='"+sha(EN)+"'", text)
assert count == 1
builder.write_text(text, encoding='utf8')
report = {'changed_english_lines': list(en), 'abstract_unchanged': old[18]==new[18],
          'english_source_sha256': sha(EN),
          'english_paragraph_word_counts': {n:len(re.findall(r"\b[\w]+(?:[-'][\w]+)*\b", t)) for n,t in en.items()},
          'new_experiments': 0, 'changed_tables': 0, 'changed_display_equations': 0}
(HERE/'changes.json').write_text(json.dumps(report,indent=2)+'\n', encoding='utf8')
print(json.dumps(report,indent=2))
