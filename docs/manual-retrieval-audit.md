# 内部 test 20 条 BGC 的 head / LoRA 人工近邻核验

查询范围已由用户确认：现有内部 **test 113 条中随机抽 20 条**；候选范围为 **train 908 + validation 114 + B/E/G/H 421 = 1443 条**。两种模型使用完全相同的查询和候选 ID。入口为 `scripts/manual_retrieval_audit.py`。

当前阶段已完成服务器查询向量回传与本地检索。**20条内部test查询分别在1443条候选中取得head与LoRA的top-3**，共120条匹配、20份逐例材料和97个不同BGC的GBK副本。请从 [逐例材料目录](../data/audit/test20_head_lora_s42_v1/report/README.md) 开始，在 [人工评判表](../data/audit/test20_head_lora_s42_v1/report/review.tsv) 填写判断。

2026-12-04：固定输入包与约5.68 MB的服务器传输包已生成，入口为 [本地核验目录](../data/audit/test20_head_lora_s42_v1/README.md)。准备阶段47个输入文件、2445个来源文件哈希和压缩包字节已核验，28项新增测试通过。本次两种模型的实际回传向量、checkpoint与输入身份核验通过；各4条validation重载forward误差均为0。全部120条实际排名独立重算一致，最大余弦差小于1.23e-15；121个报告文件哈希和201个本地链接均通过检查，见 [结果核验记录](../data/audit/test20_head_lora_s42_v1/result_verification.json)。下文保留复现流程，已有输出不会覆盖。

## 固定抽样与候选池

本地使用现有NumPy/Biopython环境：

```bash
/home/qiju/miniforge3/envs/BGC/bin/python -B scripts/manual_retrieval_audit.py prepare
```

默认新建 `data/audit/test20_head_lora_s42_v1/inputs/`。已有目录不覆盖，也不重新随机选择样本。抽样定义为 `numpy.default_rng(42).choice(sorted(test_ids), 20, replace=False)`，保留抽取顺序；样本不按检索分数或产物标签筛选。该步骤核对既有划分、训练队列指纹、checkpoint与已导出向量来源。

| 输入文件 | 用途 |
| --- | --- |
| `queries.tsv` | 20条查询ID、顺序、内部test身份、来源、产物、物种和原GBK路径 |
| `query_gbk/`、`query_dna/` | 20条原GBK副本及完整原方向DNA |
| `gallery.tsv` | 1443条候选及来源信息 |
| `gallery_head.npz`、`gallery_lora.npz` | 每种模型1443×256最终FP32单位向量，按相同ID排序 |
| `dna_duplicates.tsv` | 候选中的相同DNA或反向互补副本；保留来源记录 |
| `catalog.json`、`source_sha256.json` | 查询和候选的可追溯元数据、原始来源文件哈希 |
| `protocol.json` | 固定抽样、checkpoint、检索规则、输入文件哈希及完成状态 |

原始256维空间内计算余弦相似度，不使用聚类阶段的中心化向量或UMAP。计算时转FP64并重新归一化；同分时按稳定ID升序。每条查询分别在head和LoRA中检索，排除自身ID及相同canonical DNA（包含反向互补），不把候选间跨来源重复记录删除。候选池目前有12对canonical DNA副本，1443条记录对应1431种canonical DNA；在结果中标注重复组大小。

## 服务器只导出20条查询

本地准备阶段另生成 `data/audit/test20_head_lora_s42_v1/server_bundle.zip`，包含输入包及三个新脚本。将它传到训练服务器，**在已有项目根目录**解压；使用此前训练及LoRA外部导出成功的环境。现有 `dna_training/external_export.py` 等项目依赖代码需要已同步。

```bash
unzip -n /path/to/server_bundle.zip
python -B scripts/manual_retrieval_audit.py export-queries \
  --inputs data/audit/test20_head_lora_s42_v1/inputs \
  --head-run runs/dna_head_s42 \
  --lora-run runs/dna_lora_fast_s42 \
  --project-root . \
  --output data/audit/test20_head_lora_s42_v1/query_vectors
```

保留原训练 `data/` 目录、两种训练run，以及原始ModernBERT完整backbone。旧head运行还需要 `base_features.npz/json`，用于重建并验证旧的validation向量；LoRA使用checkpoint内嵌的最佳验证快照。两种运行都读取 `best.pt`、`config.json`、`run.json`、`summary.json`、`history.json`、`token_lengths.tsv`、`validation/embeddings.npz`。

如果原始backbone目录位置变了，增加 `--backbone /path/to/checkpoint-13920`；此目录需同时包含原权重、config和tokenizer，其内容哈希仍须匹配。默认保留保存配置中的精度和attention后端；可用 `--device cuda:0` 指定GPU。

服务器会逐个加载head和LoRA的最佳checkpoint（当前均epoch18）。先核对完整模型身份、已有验证向量与当前候选池的一致性，再选validation最短/中位/最长及含UNK样本做真实forward，要求最大绝对误差≤1e-4。之后只编码固定20条test DNA；每条完整单窗口，不截断。LoRA启用原adapter并使用它自己的投影head。

不恢复优化器、不训练、不改已有run，也不重新编码1443条候选。输出每种模型 `20×256` 的 `head.npz` / `lora.npz`，以及token记录、preflight、checkpoint身份和文件哈希。只有两种导出都成功才写入完整 `metadata.json`。若失败，保留报错与部分目录，修正问题后换新 `--output` 路径重跑。

## 回传并生成120条匹配记录

将服务器生成的整个 `query_vectors/` 复制回本地同一路径，再运行：

```bash
/home/qiju/miniforge3/envs/BGC/bin/python -B scripts/manual_retrieval_audit.py build \
  --inputs data/audit/test20_head_lora_s42_v1/inputs \
  --query-export data/audit/test20_head_lora_s42_v1/query_vectors \
  --output data/audit/test20_head_lora_s42_v1/report
```

脚本核对查询导出与输入协议、两种模型checkpoint、preflight、ID、文件哈希、256维单位向量后，生成：

- `README.md`：20个查询入口与阅读说明。
- `matches.tsv`：120条固定排名与余弦分数。
- `review.tsv`：包含查询/匹配两端来源和注释、留空人工判断字段。
- `cases/01_<BGCID>.md` 等20份逐例材料：head和LoRA各top-3，链接对应GBK。
- `gbk/`：实际涉及的查询和匹配GBK副本，核对原文件哈希。
- `excluded_self_aliases.tsv`、`metadata.json`：自匹配排除与本次结果来源记录。

检索的余弦值不是产物Tanimoto分数，也不直接等于生物学相似性。人工表保留产物、GenBank预测类型和GCF三个不同字段；未知信息留空。NPAtlas/MIBiG来源和训练划分状态便于核查训练暴露；跨模型的分数数值不作为统一标尺。20条样本用于逐例检查，不据此宣称总体性能提升，也不用于重新选择checkpoint。
