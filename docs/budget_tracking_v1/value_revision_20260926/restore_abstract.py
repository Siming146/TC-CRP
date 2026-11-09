from pathlib import Path
import hashlib, json, shutil

root = Path(__file__).resolve().parents[3]
out = Path(__file__).resolve().parent / 'abstract_style_restore'
out.mkdir(exist_ok=True)
en_path = root / 'draft.en2027/main_en.tex'
old = en_path.read_text(encoding='utf-8')
en = r'''Learning in the physical world relies on finite material resources: biological synapses have bounded capacity, and their changes are constrained by the units that constitute them. Programmable synaptic devices face corresponding limits in conductance range and write endurance, with each parameter change requiring programming operations. These constraints motivate learning rules that turn desired changes into useful actions within a finite write allowance. We introduce TC-CRP, which converts class-discriminative learning signals into budget-constrained, zero-sum integer weight transfers. Votes identify coordinates worth modifying, and an executor realises their priorities as paired $\pm1$ updates. Each pair costs two unit writes; a batch quota and a cumulative ledger control parameter modification throughout training. Complete-pair commits preserve integer weights, exact row balance and coordinate bounds, making the write allowance enforceable as learning proceeds. With full unobstructed execution, ranked selection maximises per-row alignment with the learning signal over the prescribed unit-action set, providing a principled basis for allocating limited writes. Because coordinates are bounded and the budget is spent across batches, a batch's proposed changes may require decisions about what to carry forward. Historical accumulation and execution subtraction let later priorities reflect past signals while retaining the same legal actions. At matched write counts on the two primary image tasks, directional selection outperforms a random-coordinate control. TC-CRP thus connects controllable parameter-modification cost with supervised learning and provides a framework for examining how update selection and historical memory use a limited write allowance.'''
zh = r'''物理世界中的学习依托有限的物质资源：生物突触的容量有界，其变化也受到组成单元的限制。可编程突触器件同样面临电导范围与写入耐久度的约束，每次参数改变都需要具体的编程操作。这些限制促使我们研究如何在有限的写入额度内，将期望的参数变化转化为有用的学习动作。为此，我们提出 TC-CRP，将类别判别学习信号转化为预算受限的零和整数权重转移：投票识别值得修改的坐标，执行器将其优先级实现为成对的 $\pm1$ 更新。每个配对支出两次单位写入，批次配额与累计账本共同控制整个训练过程中的参数修改。每次完整配对提交都保持整数权重、精确行平衡与坐标边界，使写入额度在学习过程中得到落实。在完整且无阻塞执行时，排序选择在规定的单位动作集上最大化与学习信号的逐行对齐，为有限写入的分配提供依据。由于坐标有界、预算逐批支出，一批提出的变化还可能带来哪些需求应留待后续处理的决策。历史累积与执行扣除使后续优先级能够参考过去的信号，同时保持相同的合法动作。在配平写入次数的两项主要图像任务上，方向选择优于随机坐标对照。TC-CRP 由此将可控的参数修改成本与监督学习连接起来，为研究更新选择与历史记忆如何利用有限写入额度提供了框架。'''
paths = ['draft.en2027/main_en.tex', 'draft.en2027/main_en.pdf', 'draft.cn2027/main_zh.tex', 'draft.cn2027/main_zh.pdf', 'draft.cn2027/provenance/paragraphs.tsv', 'draft.cn2027/provenance/build_sync.py']
for name in paths:
    dest = out / 'before' / name
    assert not dest.exists()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / name, dest)
lines = old.splitlines()
old_abstract = lines[18]
assert lines[17] == r'\begin{abstract}' and lines[19] == r'\end{abstract}'
lines[18] = en
new = '\n'.join(lines) + '\n'
assert old.splitlines()[:18] == new.splitlines()[:18]
assert old.splitlines()[19:] == new.splitlines()[19:]
en_path.write_text(new, encoding='utf-8')
tsv = root / 'draft.cn2027/provenance/paragraphs.tsv'
rows = tsv.read_text(encoding='utf-8').splitlines()
rows = ['19\t' + zh if x.startswith('19\t') else x for x in rows]
tsv.write_text('\n'.join(rows) + '\n', encoding='utf-8')
sha = hashlib.sha256(en_path.read_bytes()).hexdigest()
builder = root / 'draft.cn2027/provenance/build_sync.py'
builder.write_text(builder.read_text(encoding='utf-8').replace(hashlib.sha256(old.encode()).hexdigest(), sha), encoding='utf-8')
preference = ('**2026-09-26 用户明确的摘要写作偏好（后续每次修改均须遵守）：**保留原版摘要的语气和因果递进：'
              '先写物理世界／生物突触的容量和组成单元限制，再写实际可编程突触器件的对应约束，'
              '由此引出学习问题、方法机制、性质及价值，最后回到研究问题。'
              '强化优点、低成本或贡献时，应在这条叙述线上调整；不得自行改为预算定义、执行器或贡献清单开场。'
              '中英文摘要同步；只有用户明确要求改变结构时才改变。最新稿以 `draft.en2027`／`draft.cn2027` 为准。')
for name in ['AGENTS.md', 'docs/research_context.md']:
    p = root / name
    content = p.read_text(encoding='utf-8')
    title, rest = content.split('\n', 1)
    p.write_text(title + '\n\n> ' + preference + '\n' + rest, encoding='utf-8')
for name in ['draft.en2027/README.md', 'draft.cn2027/README.md']:
    p = root / name
    content = p.read_text(encoding='utf-8')
    title, rest = content.split('\n', 1)
    p.write_text(title + '\n\n**2026-09-26 摘要风格更正：**按用户要求恢复“物理世界的限制 → 实际器件的对应问题 → 学习问题与方法价值”的原版叙述顺序。其余正文沿用本日价值修订版。该偏好已写入根 AGENTS.md 与长期研究记忆。\n' + rest, encoding='utf-8')
(out / 'changes.json').write_text(json.dumps(dict(old_en=old_abstract,new_en=en,new_zh=zh,source_sha256=sha,only_abstract_changed=True,new_training=0),ensure_ascii=False,indent=2),encoding='utf-8')
print('Abstract restored; style preference recorded; words:',len(en.split()))
