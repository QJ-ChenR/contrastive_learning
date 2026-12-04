# ESM2 冻结特征与产物监督 head

本模块在 `contrastive_learning` 内实现独立的 ESM2 实验分支。复用现有 BGC 划分、连续产物相似度、三元组采样与检索指标；`dna_training/` 原有实现和旧实验产物不改动。入口为 `python -B scripts/train_esm_head.py`，也可用 `python -B -m esm_training`。

代码、合成数据测试、真实输入准备与正式服务器运行是不同状态。本文末尾记录本次已执行的验证；真实 650M 编码和正式 head 成绩以对应输出目录为准。

## 固定研究问题与四组对照

主问题：冻结 ESM2 的 BGC 向量，经过连续产物监督训练的线性投影，能否改善化学结构相似性检索？

| 片段内部池化 | frozen | head | 角色 |
| --- | --- | --- | --- |
| BOS | 1280 维 | 1280→256，无 bias | 衔接既有作者输入与检索基线 |
| 残基 mean | 1280 维 | 1280→256，无 bias | 预先规定的主比较 |

两条路线均保持 BGC 级等 token 均值＋L2；head 输入为这个单位向量，输出再做 L2。`initial.pt` 与初始验证结果记录同一随机投影未训练时的成绩，作为压缩／随机投影参照。

旧 BOS 来自 BGC-MAC/MAP 作者公开实现 `EvoCatalysis/BGC_annotation` 的 `data_preparation/esm2_emb_cal.py`：第33层 `t[i,0,:]`。BGC 级均值为后续独立检索表示方案；不能把它叫作原作者 MAC 的 attention 聚合。[作者代码](https://github.com/EvoCatalysis/BGC_annotation/blob/d6119811d9c1bab2ea45ef77fc5d20dfb6fc3361/data_preparation/esm2_emb_cal.py#L60-L77)。ESM 作者推荐排除 BOS/EOS 的残基均值，并说明预训练没有 BOS 专门监督；这构成比较池化的依据，不预先断言本队列哪种更好。[ESM 文档](https://github.com/Biohub/esm-archive#compute-embeddings-in-bulk-from-fasta)。

## 输入与完整性

- 内部沿用 `dna_homology_split_v1` 的 train 908、validation 114、test 113，split seed42 不变。训练 seed 另设，不重划数据。
- 用 `BGC_annotation/data_preparation/feature_inputs.py::parse_bgc` 解析全部 CDS：有可用 aSDomain 则取域，无域则用完整 translation。有域 CDS 的域外残基不加入；不是 core-only，也不新增 Pfam 搜索。
- ESM2 为现有 `esm2_t33_650M_UR50D.pt`、第33层、1280维；默认要求权重 SHA256 为 `ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c`。
- 每个原始 token 按最多1021 aa不重叠分窗、完整覆盖。窗口 BOS／残基 mean 分别按窗口残基数加权，合回一个原始 token；然后 BGC 内所有 token 等权均值，最后 L2。无逐 token L2，不因长蛋白窗口多而额外加权。
- 同一次冻结 ESM2 前向同时得到 BOS 与残基 mean。mean 排除 BOS/EOS/PAD。运行使用 eval、关闭梯度、FP32；不下载权重、不截断、不静默跳过失败样本。
- 输入包完整保存 token 序列、稳定 ID、源 GBK/DNA 哈希、划分与化学矩阵身份、解析源码哈希和版本。服务器可直接读包内 token，无需访问本地 GBK 绝对路径。
- 可同时加入 B/E/G/H 421 条，复用既有 DNA 隔离和修复后 G/H 输入核验，保留注释缺口。带 `--benchmark-root` 的准备固定使用现有 v1 划分；自定义 split/matrix 目前只支持内部队列。
- `exact_input_overlap` 检查完整 token 序列多重集（忽略顺序、保留重复次数）。内部不同集合之间或内部与外部完全相同则标记 `training_ready=false`；保留全部样本，训练拒绝此缓存。此检查不是蛋白近同源搜索。

## 本地准备

在当前项目根目录执行；准备只需 NumPy、Biopython，无需 PyTorch、ESM 权重或 GPU。

```bash
python -B scripts/train_esm_head.py prepare \
  --encoder-project ../BGC_annotation \
  --benchmark-root ../BGC_retrieve \
  --output data/processed/esm_inputs_v1

python -B scripts/train_esm_head.py check-inputs \
  --inputs data/processed/esm_inputs_v1
```

输出 `manifest.tsv`、`tokens.jsonl`、`metadata.json`，已有目录不覆盖。`metadata.json` 最后写入，含准备源码、版本、来源及两个产物的哈希；源数据和既有训练快照保持原样。整包迁移到服务器即可。

## 服务器冻结提取

复用此前成功的 BGC 特征提取环境及 BGC_annotation checkout；新增依赖仅列在 `requirements-esm.txt`。先查看安装计划，再按需安装，不以此替换服务器已有 Torch/CUDA：

```bash
python -m pip install --dry-run -r requirements-esm.txt
python -m pip install -r requirements-esm.txt
```

先对训练集中短／中／长及最长 token 所在 BGC 做实际前向核验。probe 将双池化实现与原 `FrozenESM2.encode` 的两种独立计算比较，并检查保存重载：

```bash
python -B scripts/train_esm_head.py probe \
  --inputs data/processed/esm_inputs_v1 \
  --encoder-project ../BGC_annotation \
  --checkpoint ../BGC_annotation/data/esm2_t33_650M_UR50D.pt \
  --trusted-input --device cuda --batch-size 8 \
  --output runs/esm_probe_v1

python -B scripts/train_esm_head.py export-features \
  --inputs data/processed/esm_inputs_v1 \
  --encoder-project ../BGC_annotation \
  --checkpoint ../BGC_annotation/data/esm2_t33_650M_UR50D.pt \
  --trusted-input --device cuda --batch-size 8 \
  --output data/embeddings/esm_dual_v1

python -B scripts/train_esm_head.py check-features \
  --features data/embeddings/esm_dual_v1
```

其中 checkpoint 和 encoder-project 按服务器真实路径替换，内容哈希保持一致。`--trusted-input` 用于加载来源已确认的原 ESM 权重格式。显存不足可减小窗口 batch-size；输入内容和窗口策略不变，实际配置被记录。

缓存含 `bos.npy`、`mean.npy`、`manifest.tsv`、`metadata.json`。两路都按同一 ID 行序保存 FP32 单位向量；包含完整内部／外部输入时各为1556×1280。缓存核验同时检查两路，训练只读取选定一路。原 B/E/G/H BOS 汇总不能转换成残基 mean；本入口统一重新导出，旧结果仍作为独立历史参照。

## head 训练与模型选择

训练不加载 ESM2 或 DNA backbone，仅需 Torch、NumPy及现有划分／矩阵。冻结提取可以在 GPU 服务器完成，然后将小型缓存回传本地 CPU 训练。配置路径相对于 `--project-root`（默认本项目），输入包的原始来源路径仅作来源记录。

默认协议：无 bias 1280→256、FP32、AdamW lr=1e-4、weight_decay=0.01、max_grad_norm=1；每次更新8个三元组，最多20 epoch、warmup5%、patience4、min_delta=1e-4。

损失与 DNA 相同：`[(cos(a,b)-cos(a,c))-(S_ab-S_ac)]²`。每轮所有训练 BGC 各做一次锚点，一半 top10+随机候选，一半不同排名四分位候选；相同训练 seed 使用相同三元组。所有908个训练 BGC参与，包括没有 `S>0.65` 邻居的样本。0.65只用于辅助 Recall与覆盖，不参与loss或选模。

```bash
python -B scripts/train_esm_head.py audit --config configs/esm_head_margin_mse.json

python -B scripts/train_esm_head.py train --config configs/esm_head_margin_mse.json --pooling mean --mode frozen
python -B scripts/train_esm_head.py train --config configs/esm_head_margin_mse.json --pooling mean --mode head
python -B scripts/train_esm_head.py train --config configs/esm_head_margin_mse.json --pooling bos --mode frozen
python -B scripts/train_esm_head.py train --config configs/esm_head_margin_mse.json --pooling bos --mode head
```

默认 run 名为 `runs/esm_<pooling>_<mode>_s<seed>/`。初轮seed42；重复实验预先固定42/43/44，只对head增加seed43/44，frozen无需按seed重复编码。报告全部种子，不选择最佳seed；若声称优于DNA需补相同种子和样本口径的DNA比较。

只以 validation114→train908 的连续化学 nDCG@10（gain=S）选 checkpoint。Spearman及Recall@10为辅助，Recall注明有效查询数。保存初始验证、逐epoch曲线、best/last/initial checkpoint、逐query指标和top10。测试关系不进入训练／选模，B/E/G/H标签也不进入采样或loss。

epoch边界恢复示例：

```bash
python -B scripts/train_esm_head.py train --config configs/esm_head_margin_mse.json --stop-after-epochs 2
python -B scripts/train_esm_head.py train --output-dir runs/esm_mean_head_s42 --resume
```

恢复核对配置、cohort、特征缓存、模型、训练源码及依赖身份；不把新参数追加到旧run。已有完整run也不会被默认覆盖。

## 显式测试与外部 GCF 评价

方案固定后显式运行测试。已有20条内部test的探索性人工材料必须在结论中披露，不能把这个test称为从未查看：

```bash
python -B scripts/train_esm_head.py evaluate \
  --run-dir runs/esm_mean_head_s42 --split test
python -B scripts/train_esm_head.py evaluate \
  --run-dir runs/esm_mean_frozen_s42 --split test
```

固定内部选中的checkpoint后，导出与缓存完整ID对齐的最终向量。导出同时核验模型、两层pooling、分窗和输入来源；不接受另一种pooling或来源不符的缓存。

若保存的run包含服务器绝对路径，`evaluate`和`export-head`可用`--project-root`重新定位配置中相对路径的split／matrix，用`--feature-dir`定位原训练缓存；`export-head --features`则是要投影的目标缓存。默认配置使用相对split／matrix路径；自定义配置中的绝对split／matrix路径不会被`--project-root`重定位。内容身份仍须一致。恢复和评估校验原Python／NumPy／Torch版本，跨环境迁移需使用同一数值环境；建议先把冻结缓存回传，再在本地训练与评价。

```bash
python -B scripts/train_esm_head.py export-head \
  --run-dir runs/esm_mean_head_s42 \
  --features data/embeddings/esm_dual_v1 \
  --output runs/esm_mean_head_export_s42

python -B scripts/train_esm_head.py cluster-begh \
  --features data/embeddings/esm_dual_v1 \
  --head-export runs/esm_mean_head_export_s42 \
  --benchmark-root ../BGC_retrieve \
  --output runs/esm_mean_begh_s42
```

聚类入口在已有 BGC_retrieve 数值环境运行，可与训练环境分开；无需Torch。复用该仓库的 Average、HDBSCAN 2/2/EOM 与评分实现，并记录源码及版本。每种pooling／seed都评价4数据集×2表示×2预处理×2聚类器，共32条件，写出完整成员、指标、切点、距离矩阵及16行配对差值。BOS用对应run和新输出目录重复。

Average按真实GCF数选切点是标签辅助诊断；centered从完整评估队列估计均值，是转导分析；HDBSCAN保留原生噪声标记，评分时每条噪声为独立单例。同时看V、ARI、噪声和全单例参照，不依据外部结果重选epoch、seed或配置。

## 解释边界

首轮目标是固定表示上训练head的收益。两种pooling的frozen/head分别配对，不能用mean-head对BOS-frozen的变化单独证明训练有效。线性head无法恢复BGC均值已经丢失的顺序信息。相同256维输出也不意味着ESM与DNA投影参数量相等。

当前隔离依赖既有DNA规则与新增完全相同蛋白输入检查；蛋白近同源、化学骨架、物种/GC与预训练暴露尚未全面隔离。G/H注释缺口保持可见。化学检索提高不自动等于GCF聚类提高。

## 本次验证状态

2026-12-04（Europe/Paris）：

- 已生成并重读核验真实输入包 [`esm_inputs_v1`](../data/processed/esm_inputs_v1/metadata.json)：train908、validation114、test113、外部421，共1556条与57,344个原始token；核验1572个来源文件，输入包约63.6 MB。无阻断训练的跨集合完全相同蛋白输入；11组完全相同token多重集均在外部集合内部，全部保留。`training_ready=true`只针对输入完整性和本次完全重复检查。
- 完整项目测试217项通过，其中新增ESM测试44项。包括真实随机初始化tiny ESM2对照、双池化及长序列权重、真实CPU head权重更新、两pooling×两模式、epoch0控制、精确恢复、显式test、迁移与污染拒绝、并发run锁、命令行全流程。小型合成外部队列跑通全部32条件，独立重算HDBSCAN的V/ARI与噪声单例处理，并核对样本到完整缓存的行映射。
- 本次测试使用临时环境 `/tmp/esm-head-tests`：CPU Torch2.6.0、NumPy2.5.3、Biopython1.88、fair-esm2.0.0；外部聚类依赖为SciPy1.18.1、scikit-learn1.9.1。环境仅用于本地验证，不代表服务器CUDA环境已复现。
- 尚未执行真实650M的服务器probe、正式双池化特征提取或产物监督head训练；尚无ESM2 head检索／聚类提升结论。下一步为上述服务器probe和冻结导出。

验证命令：

```bash
python -B -m unittest discover -s tests -v
python -B scripts/train_esm_head.py check-inputs --inputs data/processed/esm_inputs_v1
```
