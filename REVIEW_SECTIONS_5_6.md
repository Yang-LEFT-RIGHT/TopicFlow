# TopicFlow 第 5、6 节与附录审阅建议

本文是对实验章节的内部模拟审稿，基于仓库 `a699eea` 的预测和第 5、6 节及附录。仅就所见实验论证，初评倾向 Weak Reject，接近 Borderline。最值得保留的是同一批候选下的受控比较，以及对边界 F1 下降的如实报告。最值得补强的问题是，**如果每篇文章保留的边界数量相同，TopicFlow 能否选出更好的位置？**

复算表明，答案是肯定的。相对保留全部候选，TopicFlow 提高了整体章节划分的一致性，但牺牲了部分边界 F1。固定每篇文章的预测阶段数后，TopicFlow 在 ARI 和 F1 上均优于均匀筛选。建议用这两个互补结论串联 6.1 和 6.2。

下文的测试集统计与等数量对照是基于已有预测的补充分析，尚未写入论文或替换仓库结果。文末附可复现代码。

## 一、定稿前优先处理

### 1. 将主比较和置信区间放在同一测试集上（5.3、6.1、附录 A.2）

当前 6.1 报告 1,700 篇测试文章的结果，6.2 的置信区间则来自含 300 篇开发文章的全量语料。后者包含选择阶段代价的文章，不能直接解释为测试集效应的区间。建议把测试集区间移到 6.1，保留全量比较作为补充。

| 测试集指标 | 全部候选 | TopicFlow | 配对差值及 95% 区间 |
|---|---:|---:|---:|
| 阶段 ARI ↑ | 0.5961 | 0.6104 | +0.0143 [0.0080, 0.0204] |
| 边界 F1（±1）↑ | 0.7429 | 0.7342 | −0.0087 [−0.0139, −0.0038] |
| 窗口计数不一致比例 ↓ | 0.3688 | 0.3491 | −0.0197 [−0.0257, −0.0136] |
| 窗口计数绝对误差 ↓ | 0.4115 | 0.3816 | −0.0299 [−0.0371, −0.0224] |
| 篇内阶段数绝对误差 ↓ | 1.3647 | 1.1706 | −0.1941 [−0.2335, −0.1547] |

按文章 ID 排序，两端均从原始边界重算，用未舍入差值做 5,000 次文章级配对 bootstrap（种子 0，百分位法）。区间反映固定模型、候选和主题空间时的文章间变异，不覆盖重新训练或生成的波动。表内均值分别舍入，差值可能与直接相减相差末位。

建议英文表述

> On the 1,700 test articles, filtering the same LLM proposals improved stage ARI by 0.0143 (95% paired bootstrap CI [0.0080, 0.0204]) and reduced boundary F1 at a tolerance of one unit by 0.0087 (95% CI [−0.0139, −0.0038]). Both window-based errors decreased.

### 2. 分开检验阶段数量和边界位置（6.2）

先从全量语料的粒度差异过渡到逐篇误差，再明确切回测试集。测试集仅 686 篇的边界发生变化，其中阶段数绝对误差减小 443 篇、增大 210 篇、持平 33 篇。全部 1,700 篇中，误差不超过一个阶段的文章从 1,070 篇增至 1,186 篇。建议用这组数字说明筛选在哪里有帮助、在哪里付出了代价。

随后固定每篇文章中 TopicFlow 实际保留的内部边界数 $r$，从该文的零样本候选中枚举所有大小为 $r$ 的子集。全测试集合计 6,006 个子集。先在篇内取均值，再跨文章平均，避免候选多的文章权重过大。

| 选择方式 | 阶段 ARI ↑ | 边界 F1（±1）↑ | 篇均阶段数 |
|---|---:|---:|---:|
| 保留全部候选 | 0.5961 | 0.7429 | 5.26 |
| 等数量均匀选择 | 0.5785 | 0.7111 | 4.72 |
| 等数量、偏好长度均衡 | 0.5881 | 0.7105 | 4.72 |
| TopicFlow | 0.6104 | 0.7342 | 4.72 |

长度均衡对照最大化各阶段长度的乘积，等价于最大化对数长度之和。使用整数乘积避免浮点并列误差，多个最优解取边界元组字典序最小者。两项对照都借用了 TopicFlow 的预测段数，属于条件分析，建议另列表格，不纳入端到端系统排名。

相对等数量均匀选择，TopicFlow 的 ARI 增加 0.0319 [0.0264, 0.0375]，F1 增加 0.0231 [0.0187, 0.0277]。该分析支持边界位置选择有贡献，尚不能区分主题卡、HMM 和其他模块各自的作用。

> At the same predicted stage count per article, TopicFlow achieved higher ARI and boundary F1 than uniform selection from the same proposals. Retaining every proposal still gave the highest boundary F1.

### 3. 明确 BERTopic 选型依据和全量比较范围（5.1、6.1、附录 A.3）

这里的测试标签指 Wikipedia 的真实章节边界、章节归属和由此得到的章节数。共享主题空间使用全部文章的无标签文本，属于转导式设置。使用参考章节计算 ARI 或 F1 后再选配置，会让参考答案参与选型。单纯在配置已定后计算指标属于评价。

现稿将 USE + 300 的选择归因于 ARI 与 NPMI 的综合表现。45 组配置覆盖全量 2,000 篇，若据此选型，就包含了测试标签信息。**请按原始实验记录核实当时的决定依据。**

- 若事先仅依据 NPMI 选型，说明选型规则及 ARI、F1 的事后评价用途。NPMI 恰好最高本身不足以证明当时只用了它。
- 若用过全量 ARI 或 F1，或无法确认原始依据，保留透明披露并将全量结果限定为探索性比较。若需要严格的泛化排名，应在开发集按相同预算重新选型和调参，再统一评价测试集。单独重报已选配置的测试子集分数无法消除选型影响。

三种统计解码方法共用代价 $10-4d_i$，但输入分数尺度和稀疏度不同。9.67 与 2.74 的篇均阶段数只描述当前 BERTopic*、TopicGPT* 适配流程，不能直接归因于原生模型。

> In the exploratory full-corpus comparison, TopicFlow-Stat outperformed both direct segmentation methods and both adapted topic models across all four metrics under the configurations in Appendix A.

## 二、指标、消融与案例

| 位置 | 具体建议 |
|---|---|
| 第 3 节与 5.3 | 核对 [metrics.py](topicflow/metrics.py) 的窗口约定。令 $n$ 为单元数、$s$ 为参考章节数，$k=\max(1,\mathrm{round}(n/(2s)))$。切片含起点位置，共 $k+1$ 个指示值。Mismatch 衡量边界数量不等的比例，Count error 衡量数量绝对差的均值。保留描述性命名，避免直接套用标准 Pk 定义。 |
| 表 2 与附录 | 建议用 Window mismatch、Window count MAE，区分窗口误差和整篇阶段数 MAE。统一小数位。F1 按参考边界顺序匹配最近的未用预测，再按篇平均。参考 [4,5]、预测 [3,4] 时贪心只能匹配一对，可补最大匹配检查。容差为零的测试 F1 从 0.6661 降至 0.6508，方向一致。 |
| 6.3 | 现有模块消融主要针对 TopicFlow-Stat。若要论证完整模型中主题卡和 HMM 各自必要，应固定 LLM 候选，分别移除卡片得分、序列平滑，并说明阶段代价是否重调。未补实验时建议标题用 *Sensitivity and Ablation Analyses*，明确消融对象。 |
| 表 3C | 用 *Unit order within articles*。6.05 是在乱序输入上解码得到的篇均阶段数。先赋阶段编号，再将编号随单元映射回原位。顺序无关对照用于自检。因候选也重新生成，降幅反映整条流程的顺序敏感性。 |
| 6.4 与图 2 | Baird（39570）删掉了错误起点 9 和正确起点 16，保留了错误起点 13，候选中缺少 20。阶段数绝对误差均为 1，ARI 从 0.4421 升至 0.6099，F1 从 0.6667 降至 0.5714。这一例能解释 6.1 的权衡。图注注明颜色只区分相邻阶段，避免暗示跨行主题对应。 |
| 6.4 主题词与新闻 | 区分 1,017 个卡片词项的词面核验与标题重叠分数 0.0954，后者不表示准确率。新闻案例的 71/80 仅描述抽查样本。核实裁判型号、随机种子和分层结果，说明高支持度 40 条及其余关系中随机抽取的 40 条。若声称分段促进抽取，还需有无分段的匹配对照。 |
| 排版 | 缩短第 5 节目标罗列，避免 TopicFlow-Stat 跨页断开，把表 3 移近 6.3。 |

## 三、与现有仓库的衔接

- [评分修复 PR #1](https://github.com/Yang-LEFT-RIGHT/TopicFlow/pull/1) 将原序与乱序的分段 ARI 统一为阶段编号。当前主分支归档的适配基线和乱序结果仍是旧口径。修正后全量 BERTopic*、TopicGPT* 的 ARI 分别为 0.2467、0.2178，TextTiling 的篇均阶段数为 3.6445。复核使用重新编码的 BGE 向量，旧口径指标复现到归档精度。配置网格的解码前主题 ARI 仍需单独标注。
- 乱序实验用同一批存档候选复算，ARI 为 0.6127 → 0.1272，F1 为 0.7380 → 0.4849。更新 README 和论文时请同步核对。
- [接口配置](topicflow/config.py) 记录的是 `deepseek-flash`。原序候选、乱序候选和主题卡应分别核对实际调用日志。缺少快照证据时保留别名和能核实的日期。两套备选稿不构成双版本对照实验。

## 四、复现测试集诊断

在仓库根目录以 Python 和 NumPy 运行下列代码。只读取存档，调用 [配对重采样函数](scripts/bootstrap_hybrid.py)，无需 API 密钥、BGE 缓存或重新训练。该片段只覆盖上述测试集分析，不重算全量基线和乱序实验。

输出的四行依次对应全部候选、TopicFlow、均匀选择、长度均衡。各列为阶段 ARI、F1±1、窗口不一致比例、窗口计数绝对误差、阶段数绝对误差、阶段数、精确 F1，末列为阶段数误差不超过 1 的文章数。

<details>
<summary>展开复算代码</summary>

```python
from itertools import combinations
from math import prod
from collections import defaultdict
import json
import numpy as np
from scripts.bootstrap_hybrid import boot
from topicflow import metrics as m

def rows(path):
    with open(path, encoding="utf-8") as f:
        yield from map(json.loads, f)

docs = {r["doc_id"]: r for r in rows("data/a2000/docs.jsonl")}
base = {r["doc_id"]: sorted(r["boundaries"])
        for r in rows("out_zero_shot/test_notitle.jsonl")}
ours = defaultdict(list)
for r in rows("out_hybrid_final/stages.jsonl"):
    if r["stage"] > 1:
        ours[r["doc_id"]].append(r["stage"])

runs = []
total = 0
for i in sorted(base):
    n = docs[i]["n_seg"]
    gold = m.gold_partition(docs[i], n)
    gb = m.gold_boundaries(docs[i]["gold_sections"])
    def score(p):
        lab = np.cumsum(np.isin(np.arange(1, n + 1), p))
        return np.array([m.ari(lab, gold), m.boundary_f1(p, gb, n),
                         m.pk(p, gb, n), m.windowdiff(p, gb, n),
                         abs(len(p) - len(gb)), len(p) + 1,
                         m.boundary_f1(p, gb, n, tol=0)])
    def balance(p):
        ends = (1,) + p + (n + 1,)
        return prod(b - a for a, b in zip(ends, ends[1:]))
    kept = sorted(ours[i])
    assert set(kept) <= set(base[i])
    subsets = list(combinations(base[i], len(kept)))
    total += len(subsets)
    runs.append([score(base[i]), score(kept),
                 np.mean([score(p) for p in subsets], axis=0),
                 score(max(subsets, key=balance))])

assert (len(runs), total) == (1700, 6006)
full, chosen, uniform, balanced = np.array(runs).transpose(1, 0, 2)
for x in (full, chosen, uniform, balanced):
    print(x.mean(axis=0), sum(x[:, 4] <= 1))
for x in (full, uniform):
    for diff in (chosen - x).T[:5 if x is full else 2]:
        ci = boot(diff, B=5000, seed=0)
        print(ci['mean'], ci['ci95'])
changed = full[:, 5] != chosen[:, 5]
delta = (chosen - full)[changed, 4]
print(changed.sum(), (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum())
```

</details>
