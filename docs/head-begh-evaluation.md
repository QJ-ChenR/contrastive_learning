# DNA head 在 B/E/G/H 上的 GCF 聚类评价

2026-11-26。本次固定 `runs/dna_head_s42/best.pt` 的第18轮投影头，在已有 B/E/G/H 全长 DNA 特征上完成了 frozen/head 配对比较。**16组配对中，head 的 V-measure 在13组提高、1组持平、2组下降；ARI 在14组提高、1组持平、1组下降。** 这支持化学监督投影对部分 GCF 结构有迁移收益，但效果依赖数据集和预处理，不能称为普遍改善。

主结果保存在 [`runs/dna_head_begh_s42_v1/`](../runs/dna_head_begh_s42_v1/)。32个条件全部完成，16个 frozen 条件与历史参考的样本、距离、聚类成员和指标均匹配，距离最大误差为0。**独立审计也已通过**，详细记录见 [`audit.json`](../runs/dna_head_begh_s42_v1/audit.json)。

独立脚本核验421条源记录、538个来源哈希、179个主结果产物哈希及13个源码哈希；重算全部32个条件，16次average与16次HDBSCAN拟合均与保存成员一致，H/C/V/ARI/AMI最大误差为0。以独立FP64矩阵运算重建head输出，最大绝对误差为 `2.8699640991503017e-7`；距离重算最大误差约 `9.99e-16`。这些验证确认当前结果可复核，不代替多seed或新数据上的泛化验证。

![Frozen 与 head 的 V、ARI 和 HDBSCAN 噪声对比](../runs/dna_head_begh_s42_v1/figures/comparison.png)

可分享的矢量图：[`comparison.svg`](../runs/dna_head_begh_s42_v1/figures/comparison.svg)。图中 centered 指各评估数据集自身均值中心化；它与 raw 是分别报告的条件。

## 固定输入与比较方式

| 数据集 | BGC数 | 真实GCF数 | 输入队列 |
| --- | ---: | ---: | --- |
| B / Divergent | 39 | 23 | `BGC_retrieve/data/processed/pilot_be_v1/` |
| E / MIBiG_BS1 | 281 | 90 | 同上 |
| G / Planomonospora | 11 | 3 | `BGC_retrieve/data/processed/pilot_gh_reconstructed_v1/` |
| H / Reclassification | 90 | 10 | 同上 |

全部421个样本保留，按稳定 sample ID 对齐，不合并四个数据集的家族标签空间。H 的 UOC915 仍保留两条已知 aSDomain 注释缺口和 `needs_review/retain` 状态；这是已有蛋白注释限制，没有据此排除 DNA 样本。G/H provenance 中的 annotation context 描述整个准备快照，不应把 H 的缺口解释为 G 也存在该缺口。

模型选择在本轮开始前已经固定：head 由114个化学验证查询对908条训练图库的 nDCG@10 选中第18轮，没有使用 B/E/G/H 的 GCF 标签再挑 epoch 或训练参数。其权重 SHA256 为 `b677a8006bc59d53002e698883c25ba8ef7d0cb6b04e3487cd72abc1ec0f1b67`。

已有冻结导出与 head 所用的 backbone 权重、原始配置、tokenizer、特殊 token、全长策略、精度和 attention 后端匹配。内容 token 池化包括 UNK、排除特殊 token，原方向单次全序列编码，未额外截断。因此直接对已有768维单位向量应用训练好的无 bias `768→256` 线性层并 L2 归一化；没有重跑 encoder 或训练。CPU逐行FP32计算重建1022条已保存 train/validation 投影向量，最大绝对误差为 `3.6135315895080566e-7`，低于预设 `1e-5` 容差。历史导出和当前训练的归约/归一化计算次序存在浮点差别，不能据此声称 GPU 与 CPU 逐位相同。

本轮也核对了421个外部样本与既有同源隔离快照的 ID 和 GBK 哈希，并检查含外部样本的连通组未进入内部 train/validation/test。这支持**当前固定 DNA 同源规则下的隔离**；不证明消除了远缘蛋白同源、化学骨架关联或 backbone 预训练暴露。

每个数据集固定四组对照，合计16组 frozen/head 配对、32个条件：

- **raw + average**：原单位向量 cosine 距离，SciPy average/UPGMA。
- **centered + average**：各数据集、各模型对最终单位向量减均值，再L2，然后使用相同聚类规则。
- **raw + HDBSCAN** 和 **centered + HDBSCAN**：与对应 average 条件使用同一距离。

Average 扫描全部不同合并高度及0，选择预测簇数最接近真实 GCF 数的切点，并列取较小阈值。它不按最大 V 选切点，但**使用了真实家族数量，是标签辅助诊断**。全部16个 average 条件都达到各数据集真实K。不同表示不强行使用同一数值阈值，因为其距离尺度会改变。

HDBSCAN 固定 sklearn 的 `min_cluster_size=2, min_samples=2, cluster_selection_method=eom`，其中 `min_samples` 包含自身；使用 precomputed cosine、brute、`alpha=1`、`epsilon=0`、`allow_single_cluster=False`、单线程。所有原生 `cluster_id=-1` 保留，仅计算全样本指标时把每个噪声点分别作为独立评价单例；不把所有噪声合成一个家族，也不删除噪声。

中心化均值来自**每个完整无标签评估队列**，属于转导分析。head 是先应用投影和最终L2，再在256维输出上中心化；不是先中心化768维输入再送入head。新增样本的独立检索部署需要固定训练/参考均值，不能把本轮重估评估均值的方式直接当成部署评价。

## 全部配对结果

下表同一行使用相同数据集、预处理和聚类方法。Δ是 `head−frozen` 的绝对差，不是相对百分比。HDBSCAN 的 V/ARI 均包含全部样本并使用上述噪声单例规则。

| 数据集 | 预处理 | 聚类 | frozen V | head V | ΔV | frozen ARI | head ARI | ΔARI |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | raw | Average | 0.7679 | 0.8185 | +0.0505 | -0.0059 | 0.2116 | +0.2174 |
| B | centered | Average | 0.7741 | 0.8383 | +0.0642 | 0.0237 | 0.1939 | +0.1701 |
| E | raw | Average | 0.7553 | 0.7854 | +0.0301 | 0.1590 | 0.1909 | +0.0319 |
| E | centered | Average | 0.7653 | 0.7826 | +0.0174 | 0.1761 | 0.1786 | +0.0025 |
| G | raw | Average | 0.2741 | 0.2741 | 0.0000 | 0.0042 | 0.0042 | 0.0000 |
| G | centered | Average | 0.2741 | 0.6785 | +0.4044 | 0.0042 | 0.4228 | +0.4186 |
| H | raw | Average | 0.5521 | 0.6295 | +0.0774 | 0.3000 | 0.3649 | +0.0649 |
| H | centered | Average | 0.5928 | 0.5563 | -0.0365 | 0.3602 | 0.2945 | -0.0656 |
| B | raw | HDBSCAN | 0.6361 | 0.7870 | +0.1509 | 0.0445 | 0.2435 | +0.1990 |
| B | centered | HDBSCAN | 0.5873 | 0.7965 | +0.2092 | 0.0478 | 0.1508 | +0.1030 |
| E | raw | HDBSCAN | 0.8494 | 0.8575 | +0.0081 | 0.2286 | 0.2545 | +0.0259 |
| E | centered | HDBSCAN | 0.8522 | 0.8603 | +0.0081 | 0.2388 | 0.2573 | +0.0185 |
| G | raw | HDBSCAN | 0.3723 | 0.5122 | +0.1399 | -0.0711 | 0.0889 | +0.1601 |
| G | centered | HDBSCAN | 0.5378 | 0.5371 | -0.0007 | 0.1239 | 0.1495 | +0.0256 |
| H | raw | HDBSCAN | 0.7114 | 0.7203 | +0.0090 | 0.2252 | 0.2815 | +0.0562 |
| H | centered | HDBSCAN | 0.6926 | 0.7316 | +0.0390 | 0.2245 | 0.3073 | +0.0828 |

完整精度及 H/C、簇数、覆盖见 [`comparison.tsv`](../runs/dna_head_begh_s42_v1/comparison.tsv) 和 [`metrics.tsv`](../runs/dna_head_begh_s42_v1/metrics.tsv)。

**raw average 下，B/E/H 的 V 与 ARI 同时改善，G持平。** 这条结果不依赖额外中心化，也没有 HDBSCAN 噪声处理的影响；但其切树仍利用真实GCF数量。B 的 frozen ARI接近0，head升至0.2116，说明不仅是原来已较高的V小幅变化。

**中心化不能视为对head普遍有利。** G centered average 的V从0.2741升至0.6785，然而G只有11个样本、3个GCF，raw average完全持平。H则相反：raw average改善，但centered average的V和ARI同时下降。对于head自身，H average的V从raw 0.6295降到centered 0.5563。因此应分别报告训练和中心化的效果，不能用head-centered对frozen-raw归因于训练。

**E的提升方向一致、幅度较小。** 四个条件V/ARI均提高，但centered average的ARI仅+0.0025，HDBSCAN的V均约+0.0081。这是当前配置上的局部收益，不应解释为已经解决GCF恢复。

16个条件重复使用四个数据集，并非16次独立重复实验。13/16是描述性的方向计数，不是成功概率或显著性检验。当前仅seed42，没有在本轮GCF条件下比较随机初始化head，因此不能将全部变化严格分解成监督训练与降维的独立因果贡献。

## HDBSCAN 的覆盖与单例效应

| 数据集 | 预处理 | 噪声数 frozen→head | 噪声比例 frozen→head | 原生簇数 frozen→head | 评价簇数 frozen→head |
| --- | --- | ---: | ---: | ---: | ---: |
| B | raw | 5→7 | 12.8%→17.9% | 7→10 | 12→17 |
| B | centered | 1→7 | 2.6%→17.9% | 8→12 | 9→19 |
| E | raw | 108→97 | 38.4%→34.5% | 56→61 | 164→158 |
| E | centered | 103→93 | 36.7%→33.1% | 59→65 | 162→158 |
| G | raw | 3→2 | 27.3%→18.2% | 3→4 | 6→6 |
| G | centered | 1→0 | 9.1%→0.0% | 5→5 | 6→5 |
| H | raw | 18→15 | 20.0%→16.7% | 26→24 | 44→39 |
| H | centered | 15→16 | 16.7%→17.8% | 25→22 | 40→38 |

B的HDBSCAN提升较大，但同时拒绝归类更多样本，尤其centered从1条噪声增至7条；全样本ARI也提高，所以不能仅把提升解释为噪声增多，也不能忽略覆盖代价。`assigned_*` 指标对应的子集随模型改变，不能把两个不同子集的分数当作同队列改善证明。

E的两种条件在V/ARI提高时噪声都减少；H raw也如此。H centered噪声增加1条，但原生簇数25→22、评价簇数40→38，整体并非单纯增加评价簇数。G centered HDBSCAN则是V微降0.000687、ARI提高0.025591、噪声1→0；其完整方向应一起呈现。

[`singleton_baselines.tsv`](../runs/dna_head_begh_s42_v1/singleton_baselines.tsv) 给出“每个样本一个簇”的退化参照：B/E/G/H的V分别为 **0.8872/0.8637/0.5865/0.6383**，ARI均为0。这些较高V说明小簇与单例可使V看起来不错；不应以最大V作为唯一目标。H的head HDBSCAN仍有22–24个原生簇，而真实GCF为10，家族拆分依然明显。

## 复现与文件

入口为 [`scripts/evaluate_head_begh.py`](../scripts/evaluate_head_begh.py)。分两阶段使用已有CPU环境，避免修改共享GPU训练环境。必须给两个阶段传相同的新输出目录；已存在的结果目录会拒绝覆盖。以下命令从本项目根目录执行，示例使用尚未创建的 `v2`：

```bash
OPENBLAS_NUM_THREADS=1 /tmp/bgc-server-compat/bin/python -B \
  scripts/evaluate_head_begh.py export-head \
  --run-dir runs/dna_head_s42 \
  --benchmark-root /home/qiju/projects/BGC_retrieve \
  --output runs/dna_head_begh_s42_v2

OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/evaluate_head_begh.py cluster \
  --run-dir runs/dna_head_s42 \
  --benchmark-root /home/qiju/projects/BGC_retrieve \
  --output runs/dna_head_begh_s42_v2

OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/audit_head_begh.py --output runs/dna_head_begh_s42_v2

OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/plot_head_begh.py --run-dir runs/dna_head_begh_s42_v2
```

两个 `/tmp` 解释器是本机环境路径，迁移到其他机器时需替换，并保留相应依赖与输入快照。实际投影环境为Python3.11.11、PyTorch2.6.0+cpu、NumPy2.2.4；聚类环境为NumPy2.5.3、SciPy1.18.1、scikit-learn1.9.1、Biopython1.88，版本与源码哈希均保存在输出。绘图只读取已保存结果并核对 `comparison.tsv` 哈希，不重新拟合聚类。

| 文件 | 用途 |
| --- | --- |
| `protocol.json` | 固定数据集、模型、预处理、切树、HDBSCAN及噪声策略 |
| `head_checkpoint.json`、`head_weight.npy` | 固定权重、来源身份、CPU投影重建误差 |
| `projected/<dataset>/embeddings.npz` | 对齐ID的256维head输出 |
| `<dataset>/<frozen或head>/<raw或centered_only>/` | ID/标签、单位向量、距离、中心化均值和聚类产物 |
| 上述目录的 `average/` | 完整linkage、全部切点计数、所选成员及指标 |
| 上述目录的 `hdbscan/` | 原生与评价标签、噪声、membership strength及指标 |
| `reference_checks.json` | 16个历史frozen条件的复现检查 |
| `audit.json` | 独立源码/数据/产物核验、重建投影、重算聚类与指标 |
| `metadata.json` | 数据、源码、产物哈希、环境版本及完成状态 |
| `metrics.tsv`、`comparison.tsv` | 32个条件和16组配对差值 |
| `singleton_baselines.tsv` | 完整队列全单例退化参照 |
| `figures/comparison.png`、`comparison.svg` | 可分享静态图；由独立绘图脚本从结果表生成 |

本次没有更改 `BGC_retrieve` 的源特征、标签、旧结果或正在运行的LoRA。它回答的是固定化学监督head在既有GCF基准上的迁移表现；化学相似性、GCF一致性和完整功能泛化仍是不同证据。B/E/G/H此前已被多次检查，backbone预训练暴露未知，不能将此轮结果称为从未查看的独立盲测。
