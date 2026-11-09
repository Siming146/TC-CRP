"""Rewrite the current delivery drafts around mechanism value; preserve evidence."""
from pathlib import Path
import hashlib
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EN = ROOT / 'draft.en2027/main_en.tex'
ZH = ROOT / 'draft.cn2027'
TSV = ZH / 'provenance/paragraphs.tsv'
BUILD = ZH / 'provenance/build_sync.py'

changes = {
19: (
r'''Learning with a limited allowance of parameter writes requires deciding which changes deserve that allowance and keeping every committed state usable. TC-CRP addresses this problem through paired integer weight transfers. Class-discriminative votes identify promising coordinates, and an executor realises their priorities as bounded, zero-sum $\pm1$ updates. Each pair has a known cost of two unit writes. A per-batch quota limits the number of changed coordinates, and a cumulative ledger enforces the total write budget throughout training. Embedding the constraints in the action itself preserves integer weights, exact row balance and coordinate bounds at every complete commit. For latency inputs, zero row sums also make class scores invariant to a common additive shift of the encoded input. With full unobstructed execution, ranked selection maximises per-row alignment with the learning signal over the prescribed unit-action set. Historical accumulation and execution subtraction extend this mechanism across batches while retaining the same executor. At matched write counts, directional selection outperforms a random-coordinate control on the two primary image tasks. TC-CRP thereby connects a controllable cost of parameter modification to supervised learning: it specifies how much may be written, which coordinates receive those writes, and how historical signals influence later choices.''',
r'''在参数写入额度有限的条件下学习，需要决定哪些变化值得支出额度，并让每次提交后的状态都保持可用。TC-CRP 通过成对整数权重转移解决这一问题。类别判别投票识别值得修改的坐标，执行器将其优先级实现为有界、零和的 $\pm1$ 更新。每个配对的成本明确为两次单位写入；批次配额限制被修改坐标的数量，累计账本在整个训练过程中落实总写入预算。将约束直接纳入动作，使每次完整提交都保持整数权重、精确行平衡和坐标边界。对于时延输入，零行和还使各类别得分对编码输入的共同加性平移保持不变。在完整且无阻塞执行时，排序选择在规定的单位动作集上最大化与学习信号的逐行对齐。历史累积与执行扣除在共用同一执行器的基础上将该机制扩展到跨批决策。在配平写入次数的两项主要图像任务上，方向选择优于随机坐标对照。TC-CRP 由此将可控的参数修改成本与监督学习连接起来，明确允许写入多少、哪些坐标获得写入，以及历史信号如何影响后续选择。'''),
22: (
r'''Consider an on-device learner whose stored synaptic weights adapt as new data arrive. Each update to programmable weights takes programming events. Experiments with multi-memristive synapses use pulses to modify conductance, while studies of analog in-memory training treat conductance range and device endurance as design constraints \citep{BOYBAT18,RASCH24}. This motivates learning with an explicit allowance for parameter modification. The practical question is how to allocate that allowance to useful changes while retaining valid weights after each committed update. A coordinate increased and later decreased returns to its initial value but consumes writes in both directions. Tracking this history makes the allowance enforceable as training proceeds and gives the learner a concrete basis for choosing where to spend it.''',
r'''考虑一个新数据持续到来的设备上学习器，它在可编程单元中保存突触权重。每次权重更新都会耗费编程事件。多忆阻器突触实验用脉冲修改电导，模拟存内训练研究也将电导范围和器件耐久度纳入设计约束 \citep{BOYBAT18,RASCH24}。这为给参数修改设置明确额度的学习方式提供了动机。实际问题是，怎样将这份额度分配给有用的变化，同时让每次提交更新后的权重保持有效。一个坐标先增加再减少后会回到初值，但两个方向的修改都已经支出写入。记录这段历史，才能在训练进行时落实额度，并为学习器决定把额度花在哪里提供具体依据。'''),
24: (
r'''We make this execution problem precise for a classifier that reads integer first-spike latencies $x$ with signed integer weight rows $W_c$. Maintaining $\mathbf1^\top W_c=0$ gives $W_c^\top(x+a\mathbf1)=W_c^\top x$, so class scores depend on relative encoded timing and are insensitive to a common additive shift. The smallest nonzero unit modification preserving this property is $e_i-e_j$: one increment paired with one decrement in the same row. We use this transfer as the logical commit unit and check the coordinate bounds and remaining budget before committing it. This ordering matters during training: a correction made after an invalid write would itself consume writes, and a final valid state would not recover allowance already spent. With legal actions built into the update rule, each committed state retains the score invariant and the entire write history remains inside the prescribed budget.''',
r'''我们用读取整数首脉冲时刻 $x$ 的分类器明确这一执行问题，其带符号整数权重行为 $W_c$。保持 $\mathbf1^\top W_c=0$ 可得 $W_c^\top(x+a\mathbf1)=W_c^\top x$，使类别得分依赖编码后的相对时间关系，并对共同加性平移保持不变。保持该性质的最小非零单位修改是 $e_i-e_j$，即同行一个坐标加一、另一个减一。我们将这种转移作为逻辑提交单位，在提交前检查坐标边界和剩余预算。这一顺序在训练过程中有直接作用：若先发生非法写入，再进行修正，修正本身也会消耗写入，而最终有效的状态无法追回已经支出的额度。将合法动作直接纳入更新规则，便能让每个提交后的状态保持得分不变性，并使整段写入历史始终处于规定预算内。'''),
26: (
r'''Consider a class row with six coordinates whose current signal ranks coordinates $1,2,3,4,5,6$. With two pairs available, the executor proposes $(1,5)$ and $(2,6)$, adding one at each first endpoint and subtracting one at each second endpoint. When both pairs are admissible, four writes direct the update toward the preferred coordinates and preserve the row sum exactly. The same check applies to every later pair, so the learner can use a long sequence of batches while retaining an explicit account of its remaining allowance. Saving and resuming a partially completed batch continues from the next uncommitted pair. These execution rules make budget control part of the learning process.''',
r'''考虑六坐标类别行，当批信号依次将坐标排为 $1,2,3,4,5,6$。在可用配额为两对时，执行器提出 $(1,5)$ 和 $(2,6)$，各对首端加一、末端减一。当两对均可提交时，四次写入使更新朝向优先坐标，并精确保持行和。同样的检查适用于后续每个配对，因此学习器可以连续处理多个批次，同时明确记录剩余额度。对尚未完成的批次保存并恢复后，执行从下一个未提交配对继续。这些执行规则让预算控制成为学习过程的一部分。'''),
28: (
r'''Integer training and memory-based update rules offer useful neighbouring ideas. NITRO-D develops integer-only training \citep{NITRO25}; error feedback retains information across compressed updates, including in constrained optimisation \citep{EF19,SAFE25}. Work on resistive devices also studies residual learning under non-ideal pulse responses \citep{AIMC26}. TC-CRP focuses these ideas on selecting and executing legal unit transfers under a specified write allowance. Its training-cost measure $J$ counts committed coordinate modifications; sample exposure and elapsed computation time are reported separately. This gives a precise resource axis on which to compare how update policies use the same allowance.''',
r'''整数训练和记忆更新规则提供了相邻思路。NITRO-D 研究纯整数训练 \citep{NITRO25}；误差反馈在压缩更新之间保存信息，也已用于受约束优化 \citep{EF19,SAFE25}。阻性器件研究还考察非理想脉冲响应下的残差学习 \citep{AIMC26}。TC-CRP 将这些思路集中于给定写入额度下的合法单位转移选择与执行。其训练成本指标 $J$ 统计已提交的坐标修改，样本暴露量和计算耗时另行报告。由此可以沿明确的资源轴，比较不同更新策略如何使用同一份额度。'''),
30: (
r'''TC-CRP assigns separate roles to learning and execution. On samples where the true class fails to beat its strongest competitor, class-discriminative votes add the input to the true-class row and subtract it from the competing row. The executor ranks coordinates within each active row and proposes at most $k$ transfers, each implemented by one increment and one decrement. Thus each active row changes at most $2k$ coordinates per batch while the ledger controls the run-wide total. When no pair is blocked and the batch is fully admitted, ranked selection maximises per-row linear alignment with its priority signal over the prescribed unit-action set. The mechanism combines a directly controlled write count with a principled choice of the coordinates receiving those writes.''',
r'''TC-CRP 让学习与执行各司其职。对于真实类别未胜过最强竞争类别的样本，类别判别投票向真实类别行增加输入，并从竞争类别行减去输入。执行器在各活跃行内排列坐标，提出至多 $k$ 个转移，每个转移由一次加一和一次减一实现。因此，每个活跃行每批至多修改 $2k$ 个坐标，账本同时控制全程总量。当没有配对受边界阻塞且预算容纳整批动作时，排序选择在规定的单位动作集合上最大化与优先级信号的逐行线性对齐。该机制将直接可控的写入次数与有原则依据的坐标选择结合起来。'''),
32: (
r'''The same executor also supports learning from historical signals. CUM carries accumulated centred demand across batches; H2 additionally subtracts committed actions so that later priorities reflect both accumulated demand and execution history (Section~\ref{sec:rules}). These variants change how the limited write allowance is allocated over time while retaining the same integer, row-balance and budget guarantees. We evaluate their contribution alongside the memoryless default A, separating the value of directional selection, the effect of carrying history and the effect of execution subtraction (Section~\ref{sec:exp}).''',
r'''同一执行器还支持利用历史信号学习。CUM 跨批携带累计中心化需求；H2 进一步扣除已提交动作，使后续优先级同时反映累计需求和执行历史（第~\ref{sec:rules} 节）。这些变体改变有限写入额度在时间上的分配方式，同时保持相同的整数、行平衡和预算保证。我们将其与无记忆默认规则 A 一起评价，分别检验方向选择、保留历史与执行扣除的作用（第~\ref{sec:exp} 节）。'''),
34: (
r'''Our contributions address three parts of learning under a limited write allowance. \textbf{Controllable modification cost:} we define training as a sequence of counted unit transfers and enforce the cumulative budget at every complete commit (Section~\ref{sec:setup}). \textbf{Feasible and directed execution:} paired updates preserve the parameter constraints throughout training, and ranked selection has an exact per-row alignment objective under full unobstructed execution (Section~\ref{sec:theory}). \textbf{Mechanism-level evidence:} matched-write experiments show the value of directional selection against the specified random control, while memory comparisons identify how historical priorities change action sequences and classification across tasks (Section~\ref{sec:exp}). Together these contributions make the cost, legality and selection of parameter modifications explicit parts of a supervised learning rule.''',
r'''本文的贡献对应有限写入额度下学习的三个环节。\textbf{可控的修改成本：}将训练定义为逐次计费的单位转移序列，并在每次完整提交时落实累计预算（第~\ref{sec:setup} 节）。\textbf{合法且有方向的执行：}成对更新在整个训练过程中保持参数约束，排序选择在完整且无阻塞执行时具有精确的逐行对齐目标（第~\ref{sec:theory} 节）。\textbf{机制层面的实验证据：}配平写入次数的实验展示方向选择相对指定随机对照的价值，记忆比较则识别历史优先级如何改变动作序列及不同任务上的分类表现（第~\ref{sec:exp} 节）。这些贡献将参数修改的成本、合法性与选择明确纳入同一监督学习规则。'''),
48: (
r'''TC-CRP brings class-discriminative votes and historical priorities into one explicitly budgeted action sequence. The executor preserves feasibility at every complete commit and gives each selected transfer a known write cost. Ranked selection supplies an exact per-row objective under full unobstructed execution, and shared-vote experiments isolate how execution subtraction changes the trajectory. This organisation connects learning signals to the actions a constrained parameter store is allowed to execute, while letting the experiments identify which choices improve classification.''',
r'''TC-CRP 将类别判别投票与历史优先级纳入具有明确预算的动作序列。执行器在每次完整提交时保持可行性，并让每个选中转移具有已知的写入成本。排序选择在完整且无阻塞执行时提供精确的逐行目标，共享投票实验则单独识别执行扣除如何改变轨迹。这一组织方式将学习信号与受限参数存储允许执行的动作相连，并由实验识别哪些选择能改善分类。'''),
181: (
r'''TC-CRP makes the write allowance an operational part of supervised learning. Each accepted pair changes two integer coordinates, preserves their row sum and has a known cost in the cumulative ledger. Bounding and budget checks precede commitment, so every completed update keeps the model inside its execution constraints. Ranked selection then directs the available transfers according to the learning signal, with an exact per-row alignment result under full unobstructed execution.''',
r'''TC-CRP 使写入额度成为监督学习中可直接执行的要求。每个获准配对改变两个整数坐标、保持所在行的和，并在累计账本中具有已知成本。边界与预算检查先于提交，因此每次完成的更新都让模型保持在执行约束内。排序选择进一步按照学习信号分配可用转移，在完整且无阻塞执行时具有精确的逐行对齐结果。'''),
183: (
r'''The experiments connect this execution mechanism to learning outcomes. Directional ranking improves accuracy against RAND at equal $J$, supporting the use of the learning signal to allocate limited writes. Cumulative memory and execution subtraction retain the same feasible actions while changing their future priorities. Shared-vote experiments verify that subtraction changes trajectories, and fixed-budget classification comparisons measure the resulting task-dependent effects. These results give a concrete framework for studying how a restricted sequence of parameter writes can support learning.''',
r'''实验将这一执行机制与学习结果联系起来。在相同 $J$ 下，方向排序相对 RAND 提高准确率，支持利用学习信号分配有限写入。累积记忆与执行扣除保持相同的可行动作，同时改变其后续优先级。共享投票实验验证了扣除会改变轨迹，固定预算分类比较则测量了随任务变化的效果。这些结果为研究受限参数写入序列如何支持学习提供了具体框架。'''),
185: (
r'''\textbf{Scope and outlook.} The established cost guarantee concerns logical unit writes; the current implementation also performs scoring, voting and sorting, and no hardware energy or general speed advantage has been measured. Signed row balance is a modelling choice for the encoded-input score invariant, and a logical pair does not establish physical atomicity on a device. Bound blocking and budget prefixes retain feasibility but delimit the alignment optimum. The primary intervals do not establish consistent additional accuracy gains from execution subtraction, and calibration diagnostics show that closer target tracking need not improve classification. The present first-event linear readout and small event-seed set motivate further work on richer representations, broader task coverage, hardware measurement and selectors that adapt to binding bounds and remaining budgets.''',
r'''\textbf{适用范围与展望。}已建立的成本保证针对逻辑单位写入；当前实现还执行打分、投票和排序，尚未测得硬件能耗或普遍速度优势。带符号行平衡是为编码输入得分不变性作出的建模选择，逻辑配对也不代表器件上的物理原子提交。边界阻塞和预算前缀保留可行性，但限定了对齐最优性质。主要统计区间尚未确立执行扣除带来一致的额外精度收益，标定诊断也表明更接近目标未必改善分类。当前首事件线性读出和较少的事件种子支持后续进一步研究更丰富的表示、更广的任务覆盖、硬件测量，以及适应有效边界和剩余预算的选择器。'''),
187: (
r'''The central outcome is a learning rule in which the permitted cost of parameter modification is explicit and enforceable throughout training. TC-CRP specifies the legal action, accounts for every committed write and uses supervised priorities to choose where that allowance goes. This provides a basis for developing learners whose adaptation must operate within a prescribed write budget.''',
r'''本文的核心结果是一种在整个训练过程中都能明确规定并落实参数修改成本的学习规则。TC-CRP 定义合法动作，记录每次已提交写入，并用监督优先级决定额度的去向。这为开发必须在规定写入预算内完成适应的学习器提供了基础。'''),
}

old = EN.read_text(encoding='utf-8')
old_sha = hashlib.sha256(EN.read_bytes()).hexdigest()
assert old_sha == '62ab8e4ac96b898854df4338a83ff71bc21bff78cc8616dcc194809a15c1475a'
lines = old.splitlines()
translations = dict((int(n), txt) for n, txt in
                    (line.split('\t', 1) for line in TSV.read_text(encoding='utf-8').splitlines()))
backup = OUT / 'before'
assert not backup.exists(), 'Revision already started; do not rerun.'
files = ['draft.en2027/main_en.tex', 'draft.en2027/main_en.pdf', 'draft.en2027/reading_copy_en.md',
         'draft.en2027/README.md', 'draft.cn2027/main_zh.tex', 'draft.cn2027/main_zh.pdf',
         'draft.cn2027/draft_zh.md', 'draft.cn2027/abstract_zh.txt', 'draft.cn2027/README.md',
         'draft.cn2027/provenance/paragraphs.tsv', 'draft.cn2027/provenance/build_sync.py',
         'draft.cn2027/provenance/source_alignment.json']
for rel in files:
    target = backup / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / rel, target)
record = []
for n, (en, zh) in changes.items():
    assert n in translations
    assert '\n' not in en and '\n' not in zh
    record.append(dict(line=n, old_en=lines[n-1], new_en=en,
                       old_zh=translations[n], new_zh=zh))
    lines[n-1] = en
    translations[n] = zh
new = '\n'.join(lines) + '\n'
for env in ('equation', 'tabular'):
    pattern = r'\\begin\{' + env + r'\}.*?\\end\{' + env + r'\}'
    assert re.findall(pattern, old, re.S) == re.findall(pattern, new, re.S)
for command in ('label', 'citep'):
    pattern = r'\\' + command + r'\{[^}]+\}'
    assert re.findall(pattern, old) == re.findall(pattern, new)
assert len(lines) == len(old.splitlines())
EN.write_text(new, encoding='utf-8')
TSV.write_text('\n'.join(f'{n}\t{txt}' for n, txt in sorted(translations.items())) + '\n', encoding='utf-8')
new_sha = hashlib.sha256(EN.read_bytes()).hexdigest()
script = BUILD.read_text(encoding='utf-8')
assert old_sha in script
BUILD.write_text(script.replace(old_sha, new_sha), encoding='utf-8')
(OUT / 'changes.json').write_text(json.dumps(dict(before_sha256=old_sha, after_sha256=new_sha,
    changed_paragraphs=record, checks=dict(equations_unchanged=True, tables_unchanged=True,
    labels_unchanged=True, citation_sequence_unchanged=True, line_count_unchanged=True),
    training=0, model_evaluation=0, gpu_seconds=0), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(dict(changed_paragraphs=len(changes), after_sha256=new_sha)))
