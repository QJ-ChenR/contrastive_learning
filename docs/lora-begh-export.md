# 将已训练的 DNA LoRA 导出为 B/E/G/H 向量

入口为 [`scripts/export_lora_begh.py`](../scripts/export_lora_begh.py)，分为本地准备输入、服务器推理、本地核验三个阶段。本轮只导出后续聚类需要的**最终256维单位向量**，不训练、不中心化、不拟合聚类、不计算新的 V-measure。

导出使用 `runs/dna_lora_fast_s42/best.pt`：该运行由化学验证 nDCG@10 选中第18轮，训练完成20轮。实际运行时脚本会重新核对保存记录，不按本页文字强行指定epoch。LoRA必须从原始DNA重新编码；不能只把LoRA的投影矩阵乘到旧frozen向量上，因为adapter已经改变了backbone表示。

本机没有执行这421条真实DNA的GPU推理。服务器实际加载、验证样本重现和外部向量导出是否成功，以新目录中的 `preflight.json`、`metadata.json` 和回传核验结果为准。

本地已通过19项输入包测试、10项真实小型ModernBERT+PEFT LoRA导出测试及20项已有模型测试，均未跳过。测试环境为独立的CPU环境，不改变服务器训练环境。`runs/dna_begh_inputs_v1/` 已准备完成（约20.7 MB），421条ID、GCF标签及GBK来源与既有head评估逐项一致，训练队列指纹也与LoRA运行一致。

## 1. 固定队列与输入包

当前脚本固定使用此前frozen/head评估的 **B/E/G/H，共421条BGC**：

| 数据集目录 | BGC数 | GCF数 |
| --- | ---: | ---: |
| `Dataset_B_Divergent` | 39 | 23 |
| `Dataset_E_MIBiG_BS1` | 281 | 90 |
| `Dataset_G_Planomonospora` | 11 | 3 |
| `Dataset_H_Reclassification` | 90 | 10 |

H使用已恢复注释的prepared队列，保留UOC915及其两条待复核aSDomain注释，不因注释问题或序列长度删除样本。输入保持GenBank原方向、完整大写DNA及模糊碱基，不反向互补、不切窗、不截断。

在本机项目根目录执行以下命令；只需NumPy和Biopython，不加载Torch或模型。已有同名完整包时直接使用，重新准备应换一个新目录，脚本不会覆盖已有输出。

```bash
/home/qiju/miniforge3/envs/BGC/bin/python -B \
  scripts/export_lora_begh.py prepare-inputs \
  --benchmark-root /home/qiju/projects/BGC_retrieve \
  --output runs/dna_begh_inputs_v1
```

准备阶段核对B/E与重建后G/H的prepared队列、原始标签、GBK与DNA哈希、既有同源隔离记录，并核验这些外部连接组未进入内部train/validation/test。没有重新搜索同源关系，也没有改变已有划分。完整目录为：

```text
runs/dna_begh_inputs_v1/
├── metadata.json
├── manifest.tsv
└── dna/
    └── <sample_id>.txt        # 共421条完整DNA
```

`manifest.tsv`保存稳定sample ID、数据集、GCF标签、GBK/DNA哈希、DNA长度、相对序列路径及隔离组身份。`metadata.json`记录输入策略、队列指纹、来源与包内文件哈希，并最后写入完成状态。整个目录一起复制到服务器；包内序列按相对路径读取，历史本机绝对路径仅用于追溯。

## 2. 在训练服务器导出

服务器需要以下现有内容：

- 当前项目代码及新的 `dna_training/external_inputs.py`、`dna_training/external_export.py`、`scripts/export_lora_begh.py`。
- 上一步的完整 `runs/dna_begh_inputs_v1/`。
- 完整LoRA训练目录。读取文件包括 `best.pt`、`config.json`、`run.json`、`summary.json`、`history.json`、`token_lengths.tsv`、`validation/embeddings.npz`；**不要求 `last.pt`，也不修复或重写best**。
- 原始ModernBERT完整backbone权重及原tokenizer/config。`best.pt`只包含可训练的adapter/head等状态，不能单独替代原始backbone。
- 此次训练使用的 `data/processed/dna_homology_split_v1/`、原化学矩阵及原BGC GenBank输入。导出会核验训练队列身份，并读取少量validation DNA做重载检查；保留训练时的 `data/` 布局即可。

激活训练成功时使用的环境，从服务器项目根目录执行：

```bash
conda activate dna_training

python -B scripts/export_lora_begh.py export \
  --run-dir runs/dna_lora_fast_s42 \
  --inputs runs/dna_begh_inputs_v1 \
  --output runs/dna_lora_begh_s42_v1
```

如果实际成功环境名称不同，使用那个环境；本步骤不要求更换已有Torch/FlashAttention二进制，依赖说明见[服务器环境指南](server-environment.md)。输入包中的B/E/G/H标签只作身份核验，不用于选择模型或推理。

默认沿用训练配置中的原权重位置、精度和attention后端。若只搬迁了权重或项目，可显式指定新位置：

```bash
python -B scripts/export_lora_begh.py export \
  --run-dir runs/dna_lora_fast_s42 \
  --inputs runs/dna_begh_inputs_v1 \
  --output runs/dna_lora_begh_s42_v1 \
  --project-root /path/to/contrastive_learning \
  --checkpoint /path/to/checkpoint-13920 \
  --device cuda:0
```

`--tokenizer-path DIR`和`--config-path FILE_OR_DIR`仅在原tokenizer/config另存时使用。路径可以变化，内容身份必须一致。没有切换dtype/backend、跳过重载检查或仅导出子集的选项；不要用同一输出目录启动两次。需要重跑时换新输出目录。

导出器按以下顺序校验与推理：

1. 只读加载 `best.pt`，核对已完成的LoRA模式、summary/history、`min_delta`选择轨迹、训练signature和最佳epoch。
2. 检查内嵌 `best_validation` 的epoch、模型权重/身份哈希、ID、FP32向量与导出的validation向量一致，并用保存向量确认所选化学验证主指标。
3. 加载原始backbone与同一checkpoint的adapter/head，逐项核对加载后的权重，确认实际LoRA目标层、活动adapter及未禁用/未合并状态。
4. 按保存token长度选择validation最短、中位、最长样本；若存在UNK，再加入首条含UNK的validation样本，重复ID合并。重新核对DNA与分词记录，执行实际forward，与保存向量比较。
5. 在eval、无梯度状态下编码全部421条外部DNA；按数据集及稳定ID顺序保存最终 `LoRA backbone → 内容均值 → L2 → 该checkpoint的head → L2` 向量。
6. 检查输入包和训练文件未变化、adapter/head权重未变化，完成产物哈希记录和核验后返回结果。

重载检查默认要求**每条向量的最大绝对误差≤`1e-4`**，不是平均误差。容差由 `--preflight-atol`显式记录；通常保留默认值。超过容差应先核对权重、tokenizer、环境和计算后端，不应仅为通过检查而增大容差。CPU测试不能替代这一步真实服务器检查。

若加载、重现、分词、OOM或任意样本编码失败，程序终止，不静默跳过、改窗口或过滤长序列。已创建的部分输出保留失败记录，不能当作完整导出；修正原因后使用新目录重跑。当前没有中途续导出功能。

## 3. 回传后在本机核验

将服务器新生成的整个 `runs/dna_lora_begh_s42_v1/` 复制回本机。`verify`只需NumPy，不加载Torch、服务器模型或服务器路径，也不会运行聚类：

```bash
/home/qiju/miniforge3/envs/BGC/bin/python -B \
  scripts/export_lora_begh.py verify \
  --output runs/dna_lora_begh_s42_v1 \
  --inputs runs/dna_begh_inputs_v1 \
  --head-reference runs/dna_head_begh_s42_v1
```

`--inputs`将回传样本表与原始DNA包绑定；`--head-reference`另外核对旧head的ID、GCF标签、原GBK字节来源和向量ID顺序。后者核验的是相同源GBK身份，不会重新加载旧head模型。只验证一个已搬迁的输出包时可省略这两个参数，但与原输入和旧head的交叉核对也会相应省略。

核验检查四个数据集完整计数、无重复/缺失ID、标签/输入身份、产物哈希、完整单窗口DNA语义、token长度及四份向量的 `(N,256)` 形状、FP32、有限值和单位范数。`status=passed`表示导出文件及这些关联检查通过，不表示V-measure已改善。

输出文件如下：

| 文件 | 内容 |
| --- | --- |
| `projected/<dataset>/embeddings.npz` | `ids`与`embeddings`；每一行严格对应ID，FP32最终256维单位向量 |
| `samples.tsv` | 原输入manifest，包括ID、GCF标签、DNA/GBK哈希及源序列路径 |
| `token_lengths.tsv` | 外部DNA完整token数、UNK/模糊碱基、DNA长度与哈希 |
| `preflight.json` | 少量validation样本的真实重载forward误差及阈值 |
| `checkpoint.json` | 最佳epoch、原权重/adapter/head身份、训练与推理设置、环境与源码 |
| `input_metadata.json` | 原输入包的metadata，绑定队列和同源隔离记录 |
| `metadata.json` | 全部421条的最终完成状态、向量协议及所有产物哈希 |
| `failure.json` | 若推理阶段失败，记录异常；存在时不能通过核验 |

`samples.tsv`的DNA文件相对路径指向**原输入包**，输出目录不重复复制421条DNA。`metadata.json`记录 `centering_applied=false`、`clustering_performed=false`。完整包的四份向量可这样读取：

```python
import numpy as np

path = "runs/dna_lora_begh_s42_v1/projected/Dataset_B_Divergent/embeddings.npz"
with np.load(path, allow_pickle=False) as data:
    ids = data["ids"]
    embeddings = data["embeddings"]  # (39, 256)，顺序对应ids
```

后续按原协议聚类时，应在同数据集、同预处理、同clusterer下主要比较 **LoRA−head**，frozen作为原始参考；不得按B/E/G/H结果重新挑LoRA epoch。本轮没有导出768维中间表示，也没有新增聚类条件或聚类结论。

2026-12-04更新：服务器回传及同协议三路聚类已完成，结果、限制和复现命令见 [DNA frozen/head/LoRA 的 B/E/G/H 比较](dna-threeway-begh-evaluation.md)。该独立比较保留全部48个条件，以同条件 LoRA−head 为主对比。
