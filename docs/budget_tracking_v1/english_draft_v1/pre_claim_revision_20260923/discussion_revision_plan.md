# 公开讨论期修订方案与 pdfdiff 说明（english_draft_v1）

日期：2026-09-23。适用阶段：ICLR 2027 公开讨论期 **11-05 至 11-18**。本文件是操作方案，不是已经执行的改动；初稿（v1）保持冻结。

## 一、规则依据（决定方案形状的那一条）

ICLR 2027 官方作者指南写明：**投稿时正文不超过 9 页；进入讨论/rebuttal 阶段以及 camera-ready 时，页数上限提高到 10 页，以便加入新结果与讨论**；参考文献与附录不设上限；AI 使用声明不计页数。见 [ICLR 2027 Author Guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)。

这条规则直接决定了修订的主线：v1 为了守住 9 页，把同特征近邻表、真实事件补充整节移进了附录。讨论期有 10 页可用，**这些证据可以名正言顺地回到正文**，而且不需要任何新实验。

## 二、修订目标

第一，用多出来的一页把 v1 里"被迫藏起来"的证据放回读者视线内，尤其是真实事件这唯一一条非图像证据。第二，把评审最可能追问的容量问题在正文里直接答掉（v1 只在附录给了紧容量网格）。第三，逐条回应评审意见，但不改变任何结论的强度。

原则不变：**只做展示层改动，任何数字、区间、限定与结论文字都不改**；不新增实验；不把"区间排除零"写成"显著优于"。

## 三、具体修订清单（按优先级）

| 优先级 | 改动 | 依据 | 页数代价 | 风险 |
|---|---|---|---|---|
| P0 | 把真实事件补充（两表 + 图 2 + 三段说明）从附录恢复回 §5.5 正文 | v1 已写好的内容，只是版位 | ≈0.9 页 | 低；恢复原文即可 |
| P0 | 在正文 §5.7 增加紧容量表（E3：B_w ∈ {16,64,256} 的丢弃率、精度、max\|W\|） | `records/e3_tight_bound/summary.json` | ≈0.35 页 | 低；数值已在附录中核对 |
| P1 | 把温度插值图 `e1_temperature_spectrum.pdf` 放进正文 §5.7 | `analysis/e1_temperature_spectrum.csv` | ≈0.3 页 | 低；需重新生成 PDF 以统一字号 |
| P1 | 摘要与引言补一句"五个新种子上 CUM−A 的区间排除零"的准确表述 | E4 | 0（替换冗长句） | 中；必须保留"H2−CUM 仍跨零" |
| P2 | 相关工作再加半段，讨论与本工作最接近的整数训练工作差异 | 已有 4 条文献 | ≈0.2 页 | 低 |
| P2 | 若评审要求，把同特征近邻面板表也放回正文 | v1 内容 | ≈0.25 页 | 低 |

页数预算：P0 两项 ≈1.25 页，加上 P1 图 ≈0.3 页，已超过可用的 1 页。因此**必须二选一或压缩**：推荐先放真实事件（唯一非图像证据）+ 紧容量表，把温度谱图留在附录；如果评审明确要求温度谱，再用同特征面板表换出。

## 四、pdfdiff 说明文本（可直接粘贴到公开评论）

```text
Revision summary (v2). This revision is presentational: no number, interval, table entry
or claim from the submitted version has been changed, and no new experiment was run.

1. The real-event supplement (DVS128 Gesture: two tables and one figure) returns to the
   main text as Section 5.5. It had been moved to the appendix in the submitted version to
   comply with the 9-page submission limit. The three descriptive 95% paired intervals all
   still cross zero, so the statement of the result is unchanged.
2. Table N (tight weight bound, B_w in {16, 64, 256}) is promoted from the appendix to the
   main text, because it answers the question of whether the feasibility argument survives
   a bound that actually binds. All 54 cells reach the budget with exact zero row sums, and
   the pre-registered expectation that subtraction helps more under saturation is not
   supported (H2 - CUM: +0.05, -0.96 and +0.76 pp).
3. The appendix keeps the temperature interpolation, the CIFAR-10 reversal, the five fresh
   seeds and the relaxed-constraint reference, together with the reachability ceiling of the
   extended budget axis.
4. The main text is 10 pages, within the limit that applies during the discussion phase.
   The references, the appendices and the three statements are unchanged except for the
   renumbering caused by item 1 and 2.

All values can be checked against the per-cell ledgers and summaries in the released code
package (MANIFEST.sha256 covers every file).
```

## 五、评审追问 → 证据映射（回复时按此查表，避免临时找数）

| 评审可能追问 | 证据位置（v1 附录） | 可写结论 | 不可写 |
|---|---|---|---|
| 坐标选择为什么用排序，而不是任意选择？ | 附录 E 温度插值；RAND 对照（正文表 4） | 方向信息有很宽的充分区间；纯随机远低于三臂 | 不能写"排序是最优选择"，只能写所测设置中方向信息足够 |
| 记忆方法真的比 A 好吗？ | 等 J 主对照（正文表 1、2）；E4 新种子 | 五次新种子上 CUM−A 区间排除零；预定同时区间仍未确认 | 不能写"显著改善"或"已确认优于 A" |
| 为什么 H2（扣除已执行部分）没有更好？ | 主对照、事件补充、E3、E4 三次跨零 | 方向在三次独立数据上都不稳定，未解决 | 不能写"扣除无效"或"两者等效" |
| 权重上限从未生效，这个约束有意义吗？ | 附录 E 紧容量网格；正文 §5.7 审计 | 上限真正生效时可行性与零和仍保持；饱和假设未被支持 | 不能写"紧容量下性能相当" |
| 只在 MNIST/Fashion-MNIST 上验证？ | 附录 E CIFAR-10；真实事件补充 | CIFAR-10 上排序反转，说明优势依赖任务 | 不能写"方法普遍有效" |
| 约束付出多少代价？ | 附录 E 约束代价参照（H1） | 约 2.9 / 6.6 pp 的方向性参照 | 不能当作配对检验或上界 |
| 与强基线比如何？ | 附录同特征面板 | 两个参照方法都更高，且协议不同不可直接归因 | 不能写"有竞争力"或"优于基线" |
| 能耗优势？ | 无 | 不作任何能效/时延主张；`J` 只计写事件 | 任何能耗数字 |

## 六、操作步骤

1. 冻结 v1：记录 `main_en.tex` 与 PDF 的 SHA256（v1 为 `91dace5416803097` / `7d2cedfed60f24ee`），修订期间不覆盖 v1。
2. 新建修订副本（建议 `main_en_v2.tex`），从 v1 复制，避免改动初稿。
3. 按第三节清单搬版位；搬动时逐字复制，不改写句子。
4. 重编译（pdflatex ×2 + bibtex）并检查：正文 ≤10 页、`Overfull` 0、未定义引用 0、`??` 0、浮动体全部被引用、匿名与行号保持。
5. 生成 `qa/` 逐页渲染并目视核对每一处搬动。
6. 把 v2 的 PDF、pdfdiff 说明（第四节文本）与哈希记录一并归档；在公开评论中贴说明文本，并逐条回复评审（用第五节的表）。
7. 更新 `AGENTS.md`、`NEXT.md` 与 `README.md` 的版本记录。

## 七、触发条件（什么情况下做最小修订）

如果评审意见集中在理论部分或写作层面，而没有追问容量、事件或跨任务泛化，则只做 P0 中的真实事件恢复与一句话回应，其余保持 v1 版位不动。理由是：**大搬家会引入新的排版与编号错误，而修订期最贵的资源是注意力**；附录里的证据已经存在，评审可以读到，只是不如正文显眼。

## 八、明确边界

- 讨论期不允许跑新实验（本轮额度已在 9 月用完，且用户未批准 9/25 之后的任何新训练）。
- 修订不得改变任何结论强度；不得把"区间排除零"升级为"显著改善"，不得把三次跨零写成"扣除无效"。
- 本文件只是方案：截至 2026-09-23，v2 尚未创建，公开讨论期尚未开始。
