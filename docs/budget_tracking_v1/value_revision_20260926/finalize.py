from pathlib import Path
import json

root = Path(__file__).resolve().parents[3]
out = Path(__file__).resolve().parent
validation = json.loads((out / 'validation.json').read_text(encoding='utf-8'))
validation['visual_review'] = {
    'all_pages_contact_sheets_reviewed': True,
    'en_pages': 22,
    'zh_pages': 18,
    'first_two_pages_and_conclusion_opening_reviewed_at_full_size': True,
    'clipping_or_overlap_observed': False,
}
(out / 'validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

for folder in ('draft.en2027', 'draft.cn2027'):
    path = root / folder / 'README.md'
    text = path.read_text(encoding='utf-8')
    first, rest = text.split('\n', 1)
    note = ('\n\n**2026-09-26 当前版：**按用户要求重写摘要、引言贡献段与结论等 13 个双语段落，'
            '以前置的方法价值组织叙述：控制累计参数写入成本、在每次提交前落实约束、'
            '依据监督信号分配有限写入。详细适用范围集中到结论末尾“适用范围与展望”。'
            '成本指逻辑单位写入次数；实验数字、公式、表格、引用和结论保持不变。'
            '中英文 PDF 与阅读版已同步。当前权威源码位于交付目录 `draft.en2027`／`draft.cn2027`，'
            '`docs` 下的旧稿保持历史状态。'
            '[修订及核查记录](../docs/budget_tracking_v1/value_revision_20260926/README.md)。\n')
    assert '2026-09-26 当前版' not in text
    path.write_text(first + note + rest.replace('2026-09-25 当前版', '2026-09-25 历史版', 1), encoding='utf-8')

report = '''# 2026-09-26 方法价值叙述修订

## 交付入口

- [英文 PDF](../../../draft.en2027/main_en.pdf)：22 页，正文结束于第 9 页。
- [中文 PDF](../../../draft.cn2027/main_zh.pdf)：18 页，正文结束于第 7 页。
- 英文权威源码：`draft.en2027/main_en.tex`；中文译文表：`draft.cn2027/provenance/paragraphs.tsv`。
- 中英文阅读版及中文独立摘要已同步。`docs/budget_tracking_v1/english_draft_v1` 等旧稿未覆盖。

## 修改内容

按用户要求修改 13 个双语段落（英文源码行号 19、22、24、26、28、30、32、34、48、181、183、185、187）。摘要、引言与结论首先说明研究问题和方法价值：在有限写入额度内分配监督学习动作；每个配对明确支出两次逻辑单位写入；通过提交前的边界和预算检查保持状态可行，兑现全过程写入预算；通过方向排序选择获得写入的坐标。零行和对编码输入共同加性平移的得分不变性与写入控制的关系也在引言中解释。

“每步合法”的实际意义在于：已发生的写入会消耗额度，即使后续把权重改回，支出也不会退回；因此最终权重可行不足以保证执行历史满足预算。把检查放在提交之前，可以让每个已提交状态与累计写入同时受控。

低成本价值具体落在可控的逻辑参数修改次数上；每个活跃行每批最多改变 2k 个坐标。未增加硬件能耗降低或普遍训练提速的结论。引言保留一句成本定义，正式命题仍保留成立条件；详细限制集中到末尾“适用范围与展望”。

## 保持不变

- 所有展示公式、21 个表格块、标签、引用顺序与实验数值保持原样，见 `changes.json`。
- 未新增训练、模型评价、GPU 调用或参考文献。
- 先前 `main_results_table_20260926` 中的统一结果表仍为独立候选材料，本轮未将 N-MNIST/CIFAR10-DVS 新数据并入论文 PDF。

## 核查

- 中英文重新编译；0 溢出框、0 缺字、0 未解决引用、0 未稳定标签警告。
- 逐页联系表检查了全部 22/18 页；首页、第二页、结论起始页另作放大检查，未观察到裁切或重叠。
- 本次 13 段的双语公式、引用及交叉引用一致；自动对齐检查发现的 21 项均来自未修改段落，未将其误报为全稿零问题。
- 旧流水线图的标准 Helvetica 字体仍未嵌入，与本轮备份一致；本轮未新增未嵌入字体。
- 完整机器回执和哈希：`validation.json`。修改前源码及 PDF：`before/`；逐段前后对照：`changes.json`。
'''
(out / 'README.md').write_text(report, encoding='utf-8')
print('Updated delivery READMEs and revision report.')
