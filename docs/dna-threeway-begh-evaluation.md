# DNA frozen、head 与 LoRA 在 B/E/G/H 上的 GCF 聚类比较

2026-12-04。固定化学验证集选出的 head 与 LoRA 第18轮 checkpoint，对同一421条 B/E/G/H 全长 DNA 完成三路比较。**LoRA 没有普遍优于 head：16组匹配条件中，V-measure 为10升、2平、4降，ARI 为8升、2平、6降。** 相对 frozen，LoRA 的 V 和 ARI 均为13升、3降；这不能替代与 head 的直接比较。

最容易解释的 raw Average 条件下，LoRA 相对 head 在 **B、G提高，在E、H下降**，且四个数据集的 V 与 ARI 方向一致。H 的 V 从0.6295降至0.5318、ARI从0.3649降至0.2644；G 的大幅提升来自仅11个样本的队列。不能据总体胜数或选取某一种聚类条件宣称 LoRA 更好。

主产物为 [`runs/dna_threeway_begh_s42_v1/`](../runs/dna_threeway_begh_s42_v1/)。48个条件已完成，旧 frozen/head 的32个条件全部重算，样本、几何、成员与指标复现一致，几何与指标最大误差均为0；记录见 [`reference_checks.json`](../runs/dna_threeway_begh_s42_v1/reference_checks.json)。**独立审计已通过**，详见 [`audit.json`](../runs/dna_threeway_begh_s42_v1/audit.json)。

独立脚本核验1159个来源哈希、20个源码哈希和258个主结果产物哈希；24次Average和24次HDBSCAN重新拟合均与保存成员一致，核对5052条成员记录、2526个切点、16行对照的960个值及4组单例参照。独立重算H/C/V/ARI/AMI最大误差为0，最终聚类向量重建误差为0，cosine距离最大误差约 `9.99e-16`。这里的向量重建从已导出的表示出发，未在本机重新执行LoRA backbone推理；服务器forward的证据边界见下文。

![三路 V、ARI 与 HDBSCAN 噪声对比](../runs/dna_threeway_begh_s42_v1/figures/comparison.png)

矢量图：[`comparison.svg`](../runs/dna_threeway_begh_s42_v1/figures/comparison.svg)。所有配对结果均保留，图表没有为每种表示挑选最有利的条件。

## 输入、模型与服务器回传核验

| 数据集 | BGC数 | 真实GCF数 |
| --- | ---: | ---: |
| B / Divergent | 39 | 23 |
| E / MIBiG_BS1 | 281 | 90 |
| G / Planomonospora | 11 | 3 |
| H / Reclassification | 90 | 10 |

四个数据集分别评价，不合并其标签空间；三路按同一稳定ID顺序对齐，全部421条均保留。H 的 UOC915 仍保留已有两条 aSDomain 注释缺口及 `needs_review/retain` 状态，没有据此排除 DNA 样本。

- **frozen**：历史冻结 backbone 的768维单位向量。
- **head**：冻结 backbone 后，使用化学监督训练的无 bias `768→256` 线性层及L2；复用已审计的 [`dna_head_begh_s42_v1`](../runs/dna_head_begh_s42_v1/) 输出。
- **LoRA**：服务器实际加载原始 backbone 和 `dna_lora_fast_s42/best.pt` 的 adapter/head，重新编码全部421条完整DNA，输出最终256维FP32单位向量；不能用旧 frozen 向量仅乘一个head来代替。

head 和 LoRA 都按内部化学验证的 `validation_vs_train_gallery_ndcg@10_gain_S` 选中第18轮，本轮未使用 B/E/G/H GCF 结果重选 epoch、训练参数或模型。两者同时改变了各自训练所得的 head，因而 LoRA−head 是两条训练流程的比较，不能解读为固定同一投影头后的 adapter 单独因果效应。

回传包 [`dna_lora_begh_s42_v1`](../runs/dna_lora_begh_s42_v1/) 已通过输入包、旧head队列、ID、标签、源GBK/DNA身份、文件哈希与向量检查；256维向量最大单位范数误差为 `8.643829740861975e-8`。服务器按最短/中位/最长及首条含UNK的validation样本检查实际forward，4条最大绝对误差均为0，预设阈值为 `1e-4`。这验证了所选4条的重载一致性，不能说所有421条都与另一次独立推理逐位一致。检查记录见 [`input_checks.json`](../runs/dna_threeway_begh_s42_v1/input_checks.json) 和 [`preflight.json`](../runs/dna_lora_begh_s42_v1/preflight.json)。

服务器沿用训练的 BF16、FlashAttention 2 与完整单窗口DNA策略，保存输出为FP32；推理阶段含preflight记录为4371.086秒，约72分51秒。本次本地聚类阶段记录约1.43秒。这是不同工作阶段的运行记录，含时范围不同，不构成模型吞吐或加速基准。

## 固定比较协议

每个数据集使用三种表示 × 两种预处理 × 两个聚类器，共48个条件、16组匹配比较。主比较为 **同数据集、同预处理、同聚类规则下的 LoRA−head**；LoRA−frozen 和 head−frozen 为补充。原始精度及全部 H/C、AMI、簇数与覆盖见 [`comparison.tsv`](../runs/dna_threeway_begh_s42_v1/comparison.tsv) 和 [`metrics.tsv`](../runs/dna_threeway_begh_s42_v1/metrics.tsv)。

**Average** 在对应 cosine 距离上做 average-linkage/UPGMA，扫描全部不同合并高度及0，选择簇数最接近真实GCF数的切点，并列取更小阈值。全部24个 Average 条件都达到真实K。切点没有按最大V选取，但用到了真实家族数量，因此是 **label-informed、匹配家族数量的诊断**，不代表独立选定部署阈值后的表现。不同表示沿用相同选择规则，不强求相同数值阈值。

**HDBSCAN** 固定 sklearn 的 `min_cluster_size=2, min_samples=2, cluster_selection_method=eom`，其中 `min_samples` 包含自身；固定 `metric=precomputed, algorithm=brute, alpha=1, cluster_selection_epsilon=0, allow_single_cluster=False, n_jobs=1`。保留原生 `cluster_id=-1`；全样本评分时每条噪声分别成为独立单例，不删除、不合并为一个“噪声家族”。

**centered** 是对每个完整无标签评估数据集、每种表示的最终单位向量分别减自身均值，再逐行L2；head与LoRA都在最终256维输出上中心化。没有PCA、白化或重新过滤样本。均值来自待评价队列，因此属于 **转导分析**；部署时需要固定训练/参考均值。raw和centered分别报告，不能将 LoRA-centered 对 head-raw 的差异归因于训练。

## 全部16组 V-measure 比较

下表Δ为绝对分数差 `LoRA−head`，不是相对百分比；显示四位小数，完整精度保存在TSV。

| 数据集 | 预处理 | 聚类 | frozen V | head V | LoRA V | Δ LoRA−head |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| B | raw | Average | 0.7679 | 0.8185 | 0.8303 | +0.0118 |
| B | centered | Average | 0.7741 | 0.8383 | 0.8402 | +0.0019 |
| E | raw | Average | 0.7553 | 0.7854 | 0.7764 | -0.0090 |
| E | centered | Average | 0.7653 | 0.7826 | 0.7721 | -0.0105 |
| G | raw | Average | 0.2741 | 0.2741 | 0.6785 | +0.4044 |
| G | centered | Average | 0.2741 | 0.6785 | 0.6785 | 0.0000 |
| H | raw | Average | 0.5521 | 0.6295 | 0.5318 | -0.0978 |
| H | centered | Average | 0.5928 | 0.5563 | 0.5724 | +0.0162 |
| B | raw | HDBSCAN | 0.6361 | 0.7870 | 0.8037 | +0.0167 |
| B | centered | HDBSCAN | 0.5873 | 0.7965 | 0.8168 | +0.0203 |
| E | raw | HDBSCAN | 0.8494 | 0.8575 | 0.8598 | +0.0022 |
| E | centered | HDBSCAN | 0.8522 | 0.8603 | 0.8663 | +0.0060 |
| G | raw | HDBSCAN | 0.3723 | 0.5122 | 0.5371 | +0.0249 |
| G | centered | HDBSCAN | 0.5378 | 0.5371 | 0.5371 | 0.0000 |
| H | raw | HDBSCAN | 0.7114 | 0.7203 | 0.7408 | +0.0204 |
| H | centered | HDBSCAN | 0.6926 | 0.7316 | 0.7103 | -0.0213 |

## 全部16组 ARI 比较

ARI提供经随机一致性校正的配对聚类评价，应与V共同判断。

| 数据集 | 预处理 | 聚类 | frozen ARI | head ARI | LoRA ARI | Δ LoRA−head |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| B | raw | Average | -0.0059 | 0.2116 | 0.2488 | +0.0372 |
| B | centered | Average | 0.0237 | 0.1939 | 0.2266 | +0.0328 |
| E | raw | Average | 0.1590 | 0.1909 | 0.1660 | -0.0249 |
| E | centered | Average | 0.1761 | 0.1786 | 0.1569 | -0.0217 |
| G | raw | Average | 0.0042 | 0.0042 | 0.4228 | +0.4186 |
| G | centered | Average | 0.0042 | 0.4228 | 0.4228 | 0.0000 |
| H | raw | Average | 0.3000 | 0.3649 | 0.2644 | -0.1004 |
| H | centered | Average | 0.3602 | 0.2945 | 0.2882 | -0.0063 |
| B | raw | HDBSCAN | 0.0445 | 0.2435 | 0.2370 | -0.0066 |
| B | centered | HDBSCAN | 0.0478 | 0.1508 | 0.2488 | +0.0980 |
| E | raw | HDBSCAN | 0.2286 | 0.2545 | 0.2722 | +0.0177 |
| E | centered | HDBSCAN | 0.2388 | 0.2573 | 0.3078 | +0.0506 |
| G | raw | HDBSCAN | -0.0711 | 0.0889 | 0.1495 | +0.0606 |
| G | centered | HDBSCAN | 0.1239 | 0.1495 | 0.1495 | 0.0000 |
| H | raw | HDBSCAN | 0.2252 | 0.2815 | 0.3375 | +0.0560 |
| H | centered | HDBSCAN | 0.2245 | 0.3073 | 0.2415 | -0.0658 |

raw Average 同时避免了评估均值重估和 HDBSCAN 噪声处理，因而适合作为本次结果的主要解读入口；它仍有上述真实K辅助切树限制。各数据集的主要差异如下。

- **B**：两个Average条件的V和ARI均高于head，raw的ΔV为+0.0118、ΔARI为+0.0372。HDBSCAN两条件V也提高，但raw的ARI反而从0.2435降至0.2370，且噪声7→10；不能将四种V提升统一称为聚类全面改善。
- **E**：Average两种预处理的V和ARI均下降，raw的ΔV为−0.0090、ΔARI为−0.0249，centered的ΔV为−0.0105、ΔARI为−0.0217；HDBSCAN则V、ARI与归类覆盖同时提高。LoRA的收益依赖密度聚类规则，不能用HDBSCAN结果覆盖Average退化。centered Average 的LoRA ARI 0.1569也低于frozen的0.1761。
- **G**：raw Average从0.2741升至0.6785、ARI从0.0042升至0.4228；centered Average与head持平。raw HDBSCAN改善并消除噪声，centered HDBSCAN与head持平。G只有11条、3个GCF，少量成员变化即可造成较大分数跳变，不能把其幅度当作稳定的大规模收益。
- **H**：raw Average 的V和ARI均明显低于head，也低于frozen。centered Average 的V略升，但ARI略降；raw HDBSCAN两项提高，centered HDBSCAN两项下降。H对表示、中心化及聚类规则的依赖最明显，不能据raw HDBSCAN单项结果宣称其家族结构普遍改善。

## H/C 与家族混合、拆分

同质性（homogeneity，H）衡量一个预测簇是否混合不同真实家族；完整性（completeness，C）衡量同一真实家族是否被拆到多个预测簇。V是二者的调和平均。H/C只能描述这些聚合性质，不足以单独定位具体成员如何错分；V、H、C提高也不保证ARI提高。

raw Average 的拆解如下：

| 数据集 | head 同质性 H | LoRA 同质性 H | head 完整性 C | LoRA 完整性 C |
| --- | ---: | ---: | ---: | ---: |
| B | 0.8182 | 0.8298 | 0.8187 | 0.8308 |
| E | 0.7426 | 0.7252 | 0.8334 | 0.8354 |
| G | 0.2621 | 0.6925 | 0.2873 | 0.6649 |
| H | 0.5336 | 0.4426 | 0.7676 | 0.6659 |

B和G的H/C同时提高，说明不只是牺牲一项换另一项。E的同质性0.7426→0.7252下降而完整性0.8334→0.8354略升，提示跨家族混合增加、家族分散略缓解的权衡，不能仅按固定K判断恢复更好。H的H/C同时下降，意味着混合与拆分两方面都更差，不能简单归因为“只合并更多”或“只拆分更多”。

数据集H的centered Average同质性在LoRA下为0.4781、完整性为0.7131，均高于head的0.4690/0.6834，因此V提高；ARI仍从0.2945降至0.2882，显示两类指标对成员配对的权重不同。B raw HDBSCAN也出现V升、ARI降，需与噪声变化一并阅读。

H raw HDBSCAN 的LoRA H达到0.9708，但C仅0.5989：较纯的密度簇仍把真实家族拆散。其22个原生簇加17个噪声单例，共39个评价簇，远多于10个真实GCF；高V不能解读成接近完整恢复家族。

## HDBSCAN 噪声、覆盖与单例参照

所有条件 `coverage=1` 表示421条输入均参与各自队列的全样本评价；它不是“所有样本都归入密度簇”。下表的已归类比例是 `assigned_fraction=1−noise_fraction`。原生簇数不包含噪声，评价簇数额外包含每条噪声的独立单例。

| 数据集 | 预处理 | 噪声数 frozen→head→LoRA | 已归类比例 frozen→head→LoRA | 原生簇数 frozen→head→LoRA | 评价簇数 frozen→head→LoRA |
| --- | --- | ---: | ---: | ---: | ---: |
| B | raw | 5→7→10 | 87.2%→82.1%→74.4% | 7→10→9 | 12→17→19 |
| B | centered | 1→7→8 | 97.4%→82.1%→79.5% | 8→12→11 | 9→19→19 |
| E | raw | 108→97→90 | 61.6%→65.5%→68.0% | 56→61→65 | 164→158→155 |
| E | centered | 103→93→88 | 63.3%→66.9%→68.7% | 59→65→66 | 162→158→154 |
| G | raw | 3→2→0 | 72.7%→81.8%→100.0% | 3→4→5 | 6→6→5 |
| G | centered | 1→0→0 | 90.9%→100.0%→100.0% | 5→5→5 | 6→5→5 |
| H | raw | 18→15→17 | 80.0%→83.3%→81.1% | 26→24→22 | 44→39→39 |
| H | centered | 15→16→15 | 83.3%→82.2%→83.3% | 25→22→26 | 40→38→41 |

B在LoRA下更多样本未被归类，raw覆盖从82.1%降至74.4%，centered从82.1%降至79.5%；其V增益应连同更多拒绝归类及单例评分一并解读。E两条件噪声减少，raw从97降至90，centered从93降至88，V和ARI的增益同时伴随覆盖改善。G raw从2条噪声降至0。H raw虽V/ARI提高，但噪声15→17；H centered虽噪声16→15略降，V/ARI仍退化，原生簇数22→26、评价簇数38→41，C从0.5914降至0.5660，符合家族分散增加的表现。

`assigned_*` 指标只评价各条件自身被归类的子集；不同模型的子集会变化，不能把这些分数直接当作固定同队列的改善证据。此处主表统一使用全样本指标。

[`singleton_baselines.tsv`](../runs/dna_threeway_begh_s42_v1/singleton_baselines.tsv) 中“每个样本独立成簇”的V，在B/E/G/H分别为 **0.8872/0.8637/0.5865/0.6383**，ARI均为0。这些较高V提醒我们注意小簇和单例效应；例如E raw HDBSCAN的LoRA V为0.8598，仍接近该退化参照，而ARI为0.2722。因此不能用最大V作为唯一模型选择依据，也不能忽略这里ARI相对head的同步改善。

## 结论边界

此次结果支持LoRA在若干固定GCF诊断条件上的迁移收益，同时给出了明确反例；它**不支持LoRA普遍优于较便宜的head方案**。化学验证nDCG提高，也不保证外部GCF聚类提高：训练目标与GCF标签衡量的关系不同。

目前只有seed42；16个设置重复使用同四个数据集，属于相关条件，不是16次独立实验。10/16的V改善只作方向描述，没有据此估计成功概率、显著性或泛化置信区间。当前比较未增加随机head、相同head冻结下的adapter消融或多seed，不能拆分降维、化学监督、head再训练与backbone适配各自的因果贡献。

外部样本按既有DNA同源连通组与内部train/validation/test隔离，支持当前固定规则下的隔离；不证明远缘蛋白同源、化学骨架关联、物种/GC背景等混杂已消除。backbone预训练暴露仍未知。GCF一致性也不等同于产物或功能相同；这些结果不替代独立的产物检索与生物学验证。

## 复现命令与产物

本轮没有重新训练；LoRA的真实服务器推理已完成，完整导出流程见[LoRA外部向量导出](lora-begh-export.md)。下面只使用已回传的最终向量进行本地比较与审计，不加载GPU模型。

原聚类栈固定为 NumPy 2.5.3、SciPy 1.18.1、scikit-learn 1.9.1、Biopython 1.88；脚本核验历史源码哈希和版本。当前本机使用 `/tmp/gh-clustering/bin/python`。已有v1不覆盖，完整复跑改用新目录v2：

```bash
OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/compare_dna_begh.py \
  --lora-export runs/dna_lora_begh_s42_v1 \
  --inputs runs/dna_begh_inputs_v1 \
  --head-reference runs/dna_head_begh_s42_v1 \
  --benchmark-root /home/qiju/projects/BGC_retrieve \
  --output runs/dna_threeway_begh_s42_v2

OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/audit_dna_begh.py --run-dir runs/dna_threeway_begh_s42_v2

OPENBLAS_NUM_THREADS=1 /tmp/gh-clustering/bin/python -B \
  scripts/plot_dna_begh.py --run-dir runs/dna_threeway_begh_s42_v2
```

只审计或重画现有结果时，将后两条命令的路径改为 `runs/dna_threeway_begh_s42_v1`。绘图仅读取已保存结果，不重新聚类。独立审计成功后写入单独的 `audit.json`，不改主结果及其metadata。

| 文件 | 用途 |
| --- | --- |
| `protocol.json` | 固定比较规则、主对比、模型选择与解释边界 |
| `input_checks.json` | 回传向量及421条输入核验、服务器preflight |
| `metrics.tsv` | 48个条件的完整指标 |
| `comparison.tsv` | 16组配对的三路指标及全部差值 |
| `reference_checks.json` | 旧32个条件的几何、成员和指标复现记录 |
| `singleton_baselines.tsv` | 全单例退化参照 |
| `<dataset>/<mode>/<condition>/` | 向量、距离、均值（若适用）、样本与聚类成员/切树 |
| `metadata.json` | 完成状态、输入/源码/产物哈希、版本与计时 |
| `audit.json` | 已通过的独立审计结果 |
| `figures/comparison.png`、`comparison.svg` | 全部条件的可分享静态图 |
