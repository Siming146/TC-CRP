from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
P=ROOT/'docs/budget_tracking_v1/english_draft_v1'
v=json.loads((OUT/'revision_validation.json').read_text())
def write(p,s):p.write_text(s,encoding='utf8')
write(P/'README.md',f'''# TC-CRP 英文匿名稿：审计后的 claim 修订版

2026-09-23。当前版本以 `main_en.tex` 与 `output/pdf/tc_crp_iclr2027_en.pdf` 为准。原 route-B 版保存在 `pre_claim_revision_20260923/`，原匿名包保留于 `anonymous_code/`；这些旧版本不能作为当前结论入口。

标题：**TC-CRP: Learning with Zero-Sum Unit Updates under a Modification Budget**。

正文仍为 9 页，全文 {v['pages']} 页，18 条引用。PDF SHA256：`{v['pdf_sha256']}`。源码 SHA256：`{v['source_sha256']}`。官方样式哈希一致，未缩改模板、边距或字体来压页数。正文 §5.8 与附录 H 新增标定机制证据。

## 当前贡献与界限

- 定义并核实合法单位动作、条件性排序最优与记忆恒等式；不宣称分类收敛。
- 固定 J 与共享投票分别检验预测结果和执行差异；原始同时区间未确认记忆改善，单独新种子结果和 CIFAR-10 排序反转各自保留。
- 单列 S-CUM/S-H2 标定扩展：行方向保留不保证跨类间隔或时间累积方向保留；固定流跟踪优势不代替闭环分类证据，负向确认完整呈现。
- RAND 仅为指定随机策略；E1 采用累计记忆；E3 完整网格纠错；H1 非配对比较不支持约束因果代价；E5 预算修改与早期尝试披露完整已知范围。

详见 [改动与交接](../claim_reframing_20260923/revision_handoff.md)、[完整贡献挖掘](../claim_reframing_20260923/REPORT.md)、[复核结果](pre_submission_review.md)。本次新增训练、投票、模型评价与 GPU 为 0；十份标定原始输入哈希复核一致。

## 文件与复现范围

`qa_claim_revision/` 保存全部 22 页渲染与文本。`pre_submission_review.md` 为当前核查，`discussion_revision_plan.md` 为未来可选计划。

当前匿名补充：`anonymous_code_claim_revision/tc_crp_evidence.zip`，{v['package_files']} 个条目，SHA256 `{v['package_sha256']}`。逐文件清单核对与已知身份路径扫描通过；独立解压副本上 10/10 合成 CPU 检查通过，见该目录 `verify_report.json`。

**该包不是完整训练复现包。** 原冻结训练驱动会拒绝匿名移植后的数据加载器哈希；本次保留闸门，未以绕过校验修饰复现状态。数据、检查点和预测未打包，汇总只能支持数值汇总核对，不能单独重新计算精度。此限制已写入论文可复现性声明与包内 README。完整便携复现仍是待办，不应把旧审稿记录的“0 MAJOR”当作当前结论。

中文稿未同步本轮科学纠错；其内容不能视为与当前英文稿完全一致。没有进行投稿、公开上传或作者署名补全。

## 编译

在本目录用已有 TeX Live 执行 `pdflatex main_en.tex`、`bibtex main_en`、再执行两次 `pdflatex main_en.tex`。核对日志、页数和渲染后复制到 `output/pdf/tc_crp_iclr2027_en.pdf`。构建脚本与检查记录在 `../claim_reframing_20260923/`；不要重复运行一次性归档脚本 `revise_manuscript.py`。
''')
write(P/'pre_submission_review.md',f'''# Claim 修订后核查

2026-09-23。对象为 PDF `{v['pdf_sha256']}`，22 页、正文结束于第 9 页。此前两轮核查保存在 `pre_claim_revision_20260923/`，其“0 MAJOR”不代表当前完整复现验收。

## 已修正

方法身份、随机对照外推、E3 错值与遗漏、H1 因果归因、E5 预算历史及 AI 声明均已修正。新标定附录保留负结果，不将观察性诊断包装为长期退化的因果解释。初等排序间隙条件不声称首创或常见成立。

## 五维检查

| 维度 | 结果 |
|---|---|
| 宏观逻辑 | 核心 A/CUM/H2、单独标定扩展、历史探索分开；贡献是受约束机制研究。是否达到目标会议的新颖性门槛仍需学术判断 |
| 写作细节 | 可行性、跟踪、精度与成本均限定；原同时区间、独立新种子描述性区间不混用 |
| 英文与引用 | 清除算法身份与因果表述错误；18 条引用，修正 arXiv/发表场合与 ENERGY v6；本轮引用复核不是独立全文复审 |
| LaTeX | 正文 9 页，官方样式哈希一致；0 overfull、0 未定义引用、0 缺字、0 PDF 问号占位；附录 A–H |
| 图表 | 两幅既有矢量图保留；全部页面渲染检查，首页、E3 完整表、标定两表大图检查，无可见裁切重叠；E3 表完整 18 行 |

## 剩余问题

- **MAJOR（复现材料）**：匿名包能运行 10 项合成检查并提供汇总证据，不能直接重跑冻结训练或全部状态诊断。可移植加载器与历史源码哈希不一致；数据、检查点、预测不随包。已如实披露，尚未技术解决。下一轮应单独建立可移植的发布协议与所需输入清单，不改写原冻结身份、不自动训练。
- **MINOR（文献核验覆盖）**：新增近邻已有五条独立核验；整稿扩展核验因代理额度中断后由主代理一手来源自核。DVS 页码沿用旧条目，本轮机构页面未展示页码。见 `../claim_reframing_20260923/citation_revision_check.md`。
- **MINOR（版本一致性）**：中文稿和历史报告尚未同步本轮纠错，英文稿为当前写作入口。

本轮没有发现其他未修复的 CRITICAL 表述或排版错误；这不是科学正确性或录用保证。作者仍需审阅全部提交材料。没有投稿。

## 验证范围

十份原始标定 JSON 哈希与改稿前一致；旧源稿/PDF/参考文献/文档有归档；新版包 63 条目清单核对无不一致，已知机器身份路径无命中。CPU 合成检查在 zip 的独立解压副本中 10/10 通过。未新增训练、数据集投票或模型评价。更早 144 个最终 route-B 保存预测的复算属于前序审计，本轮没有重复跑模型。
''')
write(P/'discussion_revision_plan.md','''# 后续修订方案（尚未执行）

2026-09-23。以当前 claim 修订版为基线；旧“只改版位、数字不动”的方案被取代，因为本次审计发现了必须更正的算法身份、数值与账本解释。此前未实际投稿，本文不是已发生的 rebuttal，也没有自动排程。

1. 优先解决匿名发布的完整复现路径：单独建立可移植发布协议，明确与历史冻结源码的映射、输入下载与身份校验，不重写历史协议，不绕过闸门，不自动启动训练。
2. 作者审阅贡献力度。若保留当前研究定位，把重点放在信号—动作—分类的区分及正负证据，不把累积/扣除本身包装成原创，不称真实硬件能效优势。
3. 根据实际评审问题安排表格位置；温度实验必须标明累计记忆，紧容量必须保留两任务完整结果，标定几何与负向确认一起呈现。
4. 中文稿应按本版纠错同步，不能从旧中文摘要恢复过强身份表述。
5. 投稿/讨论期页数与日程在实际操作前重新核对官方页面。此文件不授权上传或新实验。

可用的改动说明（描述本次修订，不冒充已发出的公开评论）：

> We revised the claims to separate constrained unit-update execution, historical memory, and classification outcomes. We corrected the identity of the temperature rule, the binding-bound summary, and the interpretation of the unpaired reference and budget revisions. We added separately identified calibration diagnostics together with their negative closed-loop confirmation. No new training or model evaluation was performed for this revision. The supplementary release documents its reproducibility limitations explicitly.
''')
note='''> **2026-09-23 最新：审计后的 claim 收紧已写入英文稿。** 当前入口为 [修订交接](docs/budget_tracking_v1/claim_reframing_20260923/revision_handoff.md) 与 [英文稿说明](docs/budget_tracking_v1/english_draft_v1/README.md)。正文 9 页、全文 22 页，PDF 哈希前缀 `470afc7f53f89d4e`；A 保持默认，标定扩展单列，负向确认保留。E1 是累计记忆 TAU，不是 A 到 RAND 的插值；RAND 仅支持优于指定随机策略；E3 完整网格已纠错；H1 不识别约束因果代价；E5 早期至少八次尝试未包含于最终 144 格/2882 秒，不能再称完整总账。新匿名补充 10/10 合成检查通过，但完整训练复现仍受发布加载器/历史哈希不一致及缺少输入限制，已披露，不能再引用旧“0 MAJOR”结论。未新增训练、投票、模型评价或 GPU，未投稿。下方相反表述为历史状态，不是当前 claim。

'''
for rel in ['AGENTS.md','docs/budget_tracking_v1/NEXT.md']:
    path=ROOT/rel;s=path.read_text(encoding='utf-8-sig');pos=s.find('\n')+1
    n=note if rel=='AGENTS.md' else note.replace('](docs/budget_tracking_v1/','](')
    if '最新：审计后的 claim 收紧已写入英文稿' not in s:write(path,s[:pos]+'\n'+n+s[pos:])
path=ROOT/'docs/research_context.md';s=path.read_text(encoding='utf-8-sig')
if 'claim 修订落地记录' not in s:
    write(path,s+'\n\n## 2026-09-23 claim 修订落地记录\n\n用户委托后完成英文稿审计纠错与标定机制证据写入；依据为 `budget_tracking_v1/claim_reframing_20260923/revision_handoff.md`。事实：正文 9 页、全文 22 页，A 默认不变，新增训练/模型评价/GPU 为 0。E1 是累计记忆 TAU；E3 两任务完整网格与差值已修；E5 最终单元账本不等于含早期尝试的总账；H1 比较不支持因果约束代价。推导：标定几何反例和排序间隙充分条件，不认证新颖性。贡献定位：受约束执行机制研究，跟踪与分类分开，闭环负结果保留。完整训练便携复现尚未解决，匿名包仅合成检查与证据补充已验收。旧“0 MAJOR”、方向必需与两份稿科学内容一致的说法已不适用。未授权投稿或新增实验。\n')
check=P/'anonymous_code_claim_revision/verification_copy/tc_crp_evidence/runs/budget_tracking_v1/route_b_experiments_20260923/checks/synthetic_checks.json'
report={'zip_sha256':v['package_sha256'],'manifest_mismatches':v['package_manifest_mismatches'],'known_identity_path_findings':v['package_identity_findings'],'synthetic_checks':'10 / 10','exit_code':0,'check_record_sha256':hashlib.sha256(check.read_bytes()).hexdigest(),'initial_attempt':'system python3 lacked torch; reran with existing PyTorch environment; no installation or training','scope':'Synthetic CPU and summary supplement only; not full training reproduction.'}
write(P/'anonymous_code_claim_revision/verify_report.json',json.dumps(report,indent=2))
print('Updated manuscript handoff, review, navigation and verification report.')
