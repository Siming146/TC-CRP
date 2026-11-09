"""Prepare a manuscript table from existing test receipts; no model evaluation."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUNS = ROOT / 'snn_cuda/runs/budget_tracking_v1'
ARMS = ('A', 'CUM', 'H2')
sources = {}


def read(path):
    raw = path.read_bytes()
    sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def stats(values):
    assert len(values) >= 2 and all(0 <= x <= 1 for x in values)
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                n=len(values), accuracies=values)


def receipts(name, dataset, run, seeds):
    arms = {}
    budgets = set()
    for arm in ARMS:
        values = []
        for seed in seeds:
            obj = read(RUNS / run / arm / dataset / f'seed_{seed}/test.json')
            metric = obj['metrics']
            assert abs(metric['accuracy'] - metric['correct'] / metric['n']) < 1e-12
            budgets.add(obj['J'])
            values.append(metric['accuracy'])
        arms[arm] = stats(values)
    assert len(budgets) == 1
    return dict(dataset=name, seeds=len(seeds), J=budgets.pop(), arms=arms)


def summary(name, run):
    obj = read(RUNS / run / 'summary.json')
    assert obj['complete']
    arms = {}
    for arm in ARMS:
        entry = obj['methods'][arm]
        arms[arm] = stats(entry['accuracies'])
        assert abs(arms[arm]['mean'] - entry['mean']) < 1e-12
        assert abs(arms[arm]['sample_sd'] - entry['sample_sd']) < 1e-12
    assert len({v['n'] for v in arms.values()}) == 1
    return dict(dataset=name, seeds=arms['A']['n'], J=obj['J'], arms=arms)


def display(item, latex=False):
    if item is None:
        return '---' if latex else '—'
    sign = r'\pm' if latex else '±'
    text = f"{100*item['mean']:.2f} {sign} {100*item['sample_sd']:.2f}"
    return '$' + text + '$' if latex else text


rows = [
    receipts('MNIST', 'mnist', 'equal_j_v1_20260922', [101, 211, 307, 401, 503]),
    receipts('Fashion-MNIST', 'fmnist', 'equal_j_v1_20260922', [101, 211, 307, 401, 503]),
    receipts('CIFAR-10', 'cifar10', 'route_b_experiments_20260923/e2_cifar10', [101, 211, 307]),
    summary('DVS128 Gesture', 'events_minimal_v2_20260922'),
    summary('N-MNIST', 'nmnist_full_20260926'),
    summary('CIFAR10-DVS', 'cifar10dvs_full_20260925'),
]
ext = read(RUNS / 'cifar10dvs_target70_test_cpu_20260926/summary.json')
values = [ext['rows'][str(seed)]['accuracy'] for seed in (101, 211, 307)]
ext_stats = stats(values)
assert abs(ext_stats['mean'] - ext['mean_accuracy']) < 1e-12
assert abs(ext_stats['sample_sd'] - ext['sample_sd_accuracy']) < 1e-12
extension = dict(dataset='CIFAR10-DVS (extension)', seeds=3, J=None,
                 head_epochs=20, shared_frontend_seeds=1,
                 actual_J=[ext['rows'][str(seed)]['J'] for seed in (101, 211, 307)],
                 arms={'A': ext_stats, 'CUM': None, 'H2': None})
all_rows = rows + [extension]

intro = '''# 正文统一结果表

## 实验设置补充文字

我们在 MNIST、Fashion-MNIST、CIFAR-10、DVS128 Gesture、N-MNIST 和 CIFAR10-DVS 上评价 A、CUM 与 H2。同一数据集的三种方法采用相同输入编码，并在相同累计修改预算下比较测试准确率。CIFAR10-DVS 扩展设置采用完整事件体的监督卷积前端和受限 A 分类头，三个分类头种子共享同一个冻结前端。

## 测试准确率（%，均值 ± 样本标准差）

| 数据集 | 种子数 | A | CUM | H2 |
|---|---:|---:|---:|---:|
'''
lines = []
for row in all_rows:
    name = row['dataset'].replace(' (extension)', '（扩展设置）')
    lines.append('| ' + ' | '.join([name, str(row['seeds'])] +
                 [display(row['arms'][a]) for a in ARMS]) + ' |')
notes = '''

“—”表示尚未开展该设置下的对应实验。各数据集分别使用冻结协议；MNIST、Fashion-MNIST 和 CIFAR-10 的终点为 J=12,748,800，DVS128 Gesture 为 J=168,960，N-MNIST 为 J=14,407,680，CIFAR10-DVS 为 J=2,181,120。扩展设置固定训练分类头 20 轮，三个种子的实际 J 分别为 890,624、787,968 和 740,608，不属于等 J 三臂对照。相同 J 配平的是权重单位修改次数，不保证相同样本遍历次数或计算成本。

## 正文结果描述

表中汇总了六个数据集上的三种更新规则。N-MNIST 上，CUM 和 H2 的平均测试准确率分别为 87.07% 和 87.82%，较 A 提高 10.17 和 10.92 个百分点；原首事件 CIFAR10-DVS 上，三个方法的均值则在 18.02% 至 18.60% 之间。在 CIFAR-10 上，A 的均值高于两个记忆变体。不同任务上的变化说明，历史累积带来的分类收益依赖任务和输入表示；H2 相对 CUM 的额外收益尚未建立跨任务一致性。CIFAR10-DVS 扩展设置中的 A 达到 70.13%，该结果用于展示扩展设置的表现。

## 实验设置或附录中保留的协议说明

- MNIST/Fashion-MNIST 使用原五种子的固定终点测试结果，而非此前最佳验证准确率。它们的主要多重比较判定保持不变。
- 事件任务的种子只改变训练顺序；扩展设置的标准差不包含前端训练随机性。各行来自各自独立协议，不计算跨数据集平均准确率或统一显著性标记。
- N-MNIST 是项目后续补充实验。测试输入在训练前已完成固定编码；训练结束后才首次用测试集评价模型。其描述性区间不替代原主要分析。
- CIFAR10-DVS 的历史测试结果参与过开发路线选择，扩展设置属于开发性结果。原等 J 试验未达到预定终点后，另以固定 20 轮完成分类头确认和测试；该变更需要披露。

## 文件状态

本表是可插入正文的汇总稿，未改动既有英文/中文主稿、PDF、实验协议或原始结果。数据从保存的测试回执与汇总计算，来源哈希及未舍入数值见 sources.json。表中 CUM/H2 的空值没有用旧表示上的结果填补。新增训练、模型评价和 GPU 调用均为 0。此前核查中尚未找到 N-MNIST 单独 GPU 额度批准凭据；该留痕问题仍需核实。
'''
(OUT / 'table_zh.md').write_text(intro + '\n'.join(lines) + notes, encoding='utf-8')

tex = [r'\begin{table}[t]',
       r'\caption{Test accuracy (\%, mean $\pm$ sample standard deviation). Each row follows its dataset-specific protocol. The extension is reported separately from the fixed-$J$ comparisons; a dash denotes an experiment not performed.}',
       r'\label{tab:all-datasets}', r'\centering', r'\setlength{\tabcolsep}{4pt}',
       r'\begin{tabular}{lcccc}', r'\toprule',
       r'Dataset & Seeds & A & CUM & H2 \\', r'\midrule']
for row in all_rows:
    if row is extension:
        tex.append(r'\midrule')
    tex.append(' & '.join([row['dataset'], str(row['seeds'])] +
               [display(row['arms'][a], True) for a in ARMS]) + r' \\')
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
(OUT / 'table_en.tex').write_text('\n'.join(tex), encoding='utf-8')
(OUT / 'setup_en.tex').write_text(
    'We evaluate A, CUM and H2 on MNIST, Fashion-MNIST, CIFAR-10, DVS128 Gesture, '
    'N-MNIST and CIFAR10-DVS. Within each dataset, the three rules use the same '
    'input encoding and cumulative modification budget. The CIFAR10-DVS extension '
    'uses a supervised convolutional frontend on full-event volumes and a constrained '
    'A classifier, with three classifier-order seeds sharing one frozen frontend.\n\n'
    'The fixed endpoints are $J=12{,}748{,}800$ for the three image tasks, '
    '$J=168{,}960$ for DVS128 Gesture, $J=14{,}407{,}680$ for N-MNIST and '
    '$J=2{,}181{,}120$ for the first-event CIFAR10-DVS comparison. The extension '
    'instead uses 20 classifier epochs, with actual budgets of 890,624, 787,968 '
    'and 740,608. Its standard deviation excludes frontend-training variability. '
    'The extension followed a failed budget-reachability attempt and is a '
    'development result: historical CIFAR10-DVS test results informed the choice '
    'of representation. N-MNIST is a later supplementary experiment; its fixed '
    'test encoding was prepared before fitting, while model test evaluation '
    'followed completion of all training cells. The original primary statistical '
    'analysis is retained. Equal modification budgets do not equalize sample '
    'exposure or total computation.\n', encoding='utf-8')
(OUT / 'sources.json').write_text(json.dumps(dict(
    scope='existing test receipts only; no training or model evaluation',
    rows=all_rows, source_sha256=sources), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(dict(rows=len(all_rows), complete_three_arm_rows=len(rows),
                     missing_cells=2, source_files=len(sources),
                     outputs=['table_zh.md', 'table_en.tex', 'setup_en.tex', 'sources.json'])))
