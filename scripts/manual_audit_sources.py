"""Verified provenance and Chinese review cards for the manual retrieval audit.

This module reads existing sources only. It does not sample queries, run models,
rank candidates, or assign a biological-similarity verdict.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
from urllib.parse import quote

from dna_training.data import file_sha256, load_cohort
from dna_training.external_inputs import DATASETS, MATRIX_PATH, SPLIT_DIR, load_inputs


_DNA = frozenset("ACGTRYSWKMBDHVN")
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
_MIBIG_ID = re.compile(r"BGC\d{7}\Z")
_BENCHMARK_MANIFEST = "data/processed/benchmark_manifest_v1"
_EXTERNAL_INPUTS = "runs/dna_begh_inputs_v1"
_PRODUCT_FIELDS = (
    "product_id", "compound_name", "smiles", "inchi", "inchikey",
    "molecular_formula", "molecular_weight", "npatlas_url", "source_line",
    "formula_consistency_status", "issue_codes_json",
)
_MANUAL_FIELDS = (
    "manual_product_similarity", "manual_domain_architecture_similarity",
    "manual_sequence_similarity", "manual_overall_similarity",
    "manual_evidence", "manual_notes", "reviewer", "reviewed_at",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _resolve(root, value):
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


class _Sources:
    def __init__(self):
        self.hashes = {}

    def _record(self, path, digest, expected=None):
        key = str(path.resolve())
        _require(expected is None or digest == expected, f"Source hash mismatch: {path}")
        _require(key not in self.hashes or self.hashes[key] == digest,
                 f"Source changed while building catalog: {path}")
        self.hashes[key] = digest

    def verify(self, path, expected=None):
        path = Path(path).resolve()
        self._record(path, file_sha256(path), expected)

    def read(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        self._record(path, sha256(raw).hexdigest(), expected)
        return raw

    def json(self, path, expected=None):
        return json.loads(self.read(path, expected).decode("utf-8"))

    def tsv(self, path, expected=None):
        reader = csv.DictReader(StringIO(self.read(path, expected).decode("utf-8")),
                                delimiter="\t")
        fields = reader.fieldnames or []
        _require(fields and len(fields) == len(set(fields)), f"Invalid TSV header: {path}")
        rows = list(reader)
        _require(all(None not in row and None not in row.values() for row in rows),
                 f"Malformed TSV: {path}")
        return rows


def _product_catalog(root, sources, split_provenance, split_inputs):
    manifest = root / _BENCHMARK_MANIFEST
    _require(_resolve(root, split_provenance["manifest"]) == manifest.resolve(),
             "Split uses a different product manifest")
    declared = {_resolve(root, row["path"]): row["sha256"] for row in split_inputs}
    provenance_path = (manifest / "provenance.json").resolve()
    _require(provenance_path in declared, "Split does not bind product provenance")
    provenance = sources.json(provenance_path, declared[provenance_path])
    artifacts = provenance["artifacts_sha256"]
    rows = sources.tsv(manifest / "products.tsv", artifacts["products.tsv"])
    links_path = (manifest / "bgc_products.tsv").resolve()
    _require(links_path in declared and declared[links_path] == artifacts["bgc_products.tsv"],
             "Product associations disagree with the split snapshot")
    links = sources.tsv(links_path, artifacts["bgc_products.tsv"])
    inputs = sources.tsv(manifest / "input_files.tsv", artifacts["input_files.tsv"])
    product_inputs = [row for row in inputs if row["role"] == "products"]
    _require(len(product_inputs) == 1, "Expected one original NPAtlas product table")
    product_source = _resolve(root, product_inputs[0]["path"])
    sources.verify(product_source, product_inputs[0]["sha256"])
    products = {row["product_id"]: row for row in rows}
    _require(len(products) == len(rows), "Duplicate product IDs")
    result = defaultdict(list)
    seen = set()
    for link in links:
        key, product_id = link["bgc_id"], link["product_id"]
        _require((key, product_id) not in seen and product_id in products,
                 f"Invalid or repeated product association: {key}/{product_id}")
        seen.add((key, product_id))
        product = products[product_id]
        _require(link["source_line"] == product["source_line"]
                 and key in json.loads(product["mibig_ids_json"]),
                 f"Inconsistent original product association: {key}/{product_id}")
        result[key].append({name: product[name] for name in _PRODUCT_FIELDS})
    for values in result.values():
        values.sort(key=lambda product: product["product_id"])
    return result, str(product_source)


def _parse_gbk(path, expected, sources):
    from Bio import SeqIO
    from Bio.Seq import Seq

    raw = sources.read(path, expected["gbk_sha256"])
    records = list(SeqIO.parse(StringIO(raw.decode("utf-8")), "genbank"))
    key = expected.get("sample_id", expected.get("bgc_id", str(path)))
    _require(len(records) == 1, f"Expected one GenBank record: {key}")
    record = records[0]
    sequence = str(record.seq).upper()
    _require(record.id == expected["record_id"], f"GenBank record ID mismatch: {key}")
    _require(sequence and not set(sequence) - _DNA, f"Unsupported full DNA: {key}")
    _require(len(sequence) == int(expected["dna_length_bp"])
             and sha256(sequence.encode("ascii")).hexdigest() == expected["dna_sha256"],
             f"GenBank DNA identity mismatch: {key}")
    canonical = min(sequence, str(Seq(sequence).reverse_complement()))
    rc_hash = sha256(canonical.encode("ascii")).hexdigest()
    _require(not expected.get("dna_rc_canonical_sha256")
             or expected["dna_rc_canonical_sha256"] == rc_hash,
             f"Reverse-complement canonical DNA hash mismatch: {key}")
    types = sorted({value for feature in record.features
                    if feature.type in {"region", "protocluster", "cand_cluster"}
                    for value in feature.qualifiers.get("product", [])})
    return {
        "record_id": record.id,
        "record_description": record.description,
        "organism": record.annotations.get("organism", ""),
        "dna_length_bp": len(sequence),
        "dna_sha256": expected["dna_sha256"],
        "dna_rc_canonical_sha256": rc_hash,
        "gbk_sha256": expected["gbk_sha256"],
        "gbk_path": str(path.resolve()),
        "cds_count": sum(feature.type == "CDS" for feature in record.features),
        "predicted_bgc_types_json": _json(types),
    }


def _original_root(source_hashes, suffix):
    endings = [Path(path) for path in source_hashes if path.endswith("/" + suffix)]
    _require(len(endings) == 1, f"Cannot identify package source root: {suffix}")
    return endings[0].parents[len(Path(suffix).parts) - 1]


def build_catalog(project_root, benchmark_root):
    """Return 1,556 verified records and absolute-path source SHA-256 values.

    Internal IDs are the fixed 908/114/113 partitions. External IDs are the
    existing isolated B/E/G/H input package. Product links use internal BGC IDs
    or an exact external GenBank MIBiG accession; missing mappings stay empty.
    """
    root = Path(project_root).expanduser().resolve()
    benchmark = Path(benchmark_root).expanduser().resolve()
    sources = _Sources()
    cohort = load_cohort(root, SPLIT_DIR, MATRIX_PATH)
    _require(cohort.fingerprint["split_counts"] == {"train": 908, "validation": 114, "test": 113},
             "Manual audit expects the existing 908/114/113 cohort")
    split = root / SPLIT_DIR
    provenance = sources.json(split / "provenance.json", cohort.fingerprint["split_provenance_sha256"])
    for name, expected in cohort.fingerprint["split_artifacts_sha256"].items():
        sources.verify(split / name, expected)
    sources.verify(root / MATRIX_PATH, cohort.fingerprint["matrix_sha256"])
    split_inputs = sources.tsv(split / "input_files.tsv")
    products, product_source = _product_catalog(root, sources, provenance, split_inputs)

    catalog = {}
    for key in cohort.ids:
        row = cohort.records[key]
        values = products.get(key, [])
        _require(len(values) == int(row["product_count"])
                 and {value["product_id"] for value in values} == set(json.loads(row["product_ids_json"])),
                 f"Products disagree with the internal split manifest: {key}")
        path = _resolve(root, row["gbk_path"])
        record = _parse_gbk(path, row, sources)
        _require(record["organism"] == row["organism"], f"Organism changed from the source manifest: {key}")
        catalog[key] = {
            "sample_id": key, "source_collection": "MIBiG / NPAtlas benchmark",
            "split": row["split_status"], "dataset": "NPAtlas_bm_v1", "dataset_code": "",
            "original_bgc_id": key, **record,
            "raw_gbk_path": str(path), "raw_gbk_sha256": row["gbk_sha256"],
            "gcf_raw": "", "annotation_status": "", "annotation_complete": "",
            "homology_group_id": row["homology_group_id"],
            "products_json": _json(values), "product_linkage_basis": "benchmark_bgc_id",
            "product_source_path": product_source,
        }

    package = root / _EXTERNAL_INPUTS
    external, metadata = load_inputs(package)
    _require(metadata["training_cohort_fingerprint"] == cohort.fingerprint,
             "External package belongs to a different training cohort")
    _require(sources.json(package / "metadata.json") == metadata,
             "External package metadata changed after verification")
    for name, expected in metadata["artifact_sha256"].items():
        sources.verify(package / name, expected)
    declared_sources = metadata["source_sha256"]
    original_project = _original_root(declared_sources, SPLIT_DIR + "/provenance.json")
    original_benchmark = _original_root(declared_sources, "data/processed/pilot_be_v1/metadata.json")
    for original, expected in declared_sources.items():
        path = Path(original)
        if path.is_relative_to(original_project):
            actual = root / path.relative_to(original_project)
        elif path.is_relative_to(original_benchmark):
            actual = benchmark / path.relative_to(original_benchmark)
        else:
            raise ValueError(f"Unexpected source root in external package: {original}")
        sources.verify(actual, expected)

    prepared_by_id = {}
    for prepared_name in ("pilot_be_v1", "pilot_gh_reconstructed_v1"):
        prepared = benchmark / "data/processed" / prepared_name
        prepared_metadata = sources.json(prepared / "metadata.json")
        _require(prepared_metadata["status"] == "complete", "Prepared benchmark sources are incomplete")
        prepared_rows = sources.tsv(prepared / "cohort.tsv", prepared_metadata["artifact_sha256"]["cohort.tsv"])
        for row in prepared_rows:
            _require(row["sample_id"] not in prepared_by_id, "Duplicate prepared sample ID")
            prepared_by_id[row["sample_id"]] = (prepared, row)
    _require(set(prepared_by_id) == {row["sample_id"] for row in external},
             "Prepared benchmark coverage differs from the external package")
    groups = sources.tsv(split / "homology_groups.tsv")
    external_groups = {}
    for group in groups:
        for node in json.loads(group["external_ids_json"]):
            _require(node not in external_groups, f"Repeated external homology node: {node}")
            external_groups[node] = group

    for row in external:
        key = row["sample_id"]
        _require(key not in catalog, f"Internal/external ID collision: {key}")
        prepared, original = prepared_by_id[key]
        _require(all(row.get(name) == value for name, value in original.items()),
                 f"External manifest differs from its prepared source: {key}")
        group = external_groups[row["node_id"]]
        _require(group["group_id"] == row["homology_group_id"]
                 and group["split"] == row["homology_group_status"],
                 f"External homology group differs from the split: {key}")
        path = prepared / row["dataset"] / "inputs" / f"{key}.gbk"
        record = _parse_gbk(path, row, sources)
        raw_path = (benchmark / "data/raw/curated_datasets" / row["archive_relpath"]).resolve()
        raw_hash = row["raw_source_sha256"] or row["source_sha256"]
        sources.verify(raw_path, raw_hash)
        explicit_mibig = record["record_id"] if _MIBIG_ID.fullmatch(record["record_id"]) else ""
        values = products.get(explicit_mibig, [])
        code = next(code for code, dataset in DATASETS.items() if dataset == row["dataset"])
        catalog[key] = {
            "sample_id": key, "source_collection": f"B/E/G/H benchmark / {code}",
            "split": "external_evaluation", "dataset": row["dataset"], "dataset_code": code,
            "original_bgc_id": row["original_bgc_id"], **record,
            "raw_gbk_path": str(raw_path), "raw_gbk_sha256": raw_hash,
            "gcf_raw": row["gcf_raw"], "annotation_status": row["annotation_status"],
            "annotation_complete": row["annotation_complete"],
            "homology_group_id": row["homology_group_id"],
            "products_json": _json(values),
            "product_linkage_basis": "explicit_genbank_mibig_accession" if values else "",
            "product_source_path": product_source if values else "",
            "annotation_source_kind": row["source_kind"],
            "annotation_repair_count": row["repair_count"],
            "unresolved_asdomain_count": row["unresolved_asdomain_count"],
        }
    _require(len(catalog) == 1556, "Unexpected full manual-audit catalog size")
    return catalog, dict(sorted(sources.hashes.items()))


def _display(value):
    if isinstance(value, bool):
        return "是" if value else "否"
    text = str(value) if value is not None else ""
    return text.replace("|", "\\|").replace("\n", " ").replace("\r", " ") or "未提供"


def _card(record):
    key = record["sample_id"]
    products = json.loads(record["products_json"])
    types = json.loads(record["predicted_bgc_types_json"])
    lines = [
        f"- 来源：{_display(record['source_collection'])}；数据集：{_display(record['dataset'])}；划分：{_display(record['split'])}。",
        f"- 原始 BGC ID：`{record['original_bgc_id']}`；GenBank record：`{record['record_id']}`。",
        f"- 当前样本 ID：`{key}`；物种：{_display(record['organism'])}。",
        f"- DNA 长度：{record['dna_length_bp']:,} bp；CDS 数：{record['cds_count']}。",
        f"- GenBank 描述：{_display(record.get('record_description', ''))}。",
        f"- 预测 BGC 类型（region / protocluster / cand_cluster 的 product）：{_display(', '.join(types))}。",
        f"- GCF 原始标签：{_display(record['gcf_raw'])}；注释完整性状态：{_display(record['annotation_status'])}。",
        f"- 同源组：`{record['homology_group_id']}`。",
        f"- [打开本地 GenBank 副本](../gbk/{quote(key)}.gbk)。",
        f"- 提取向量对应的 GBK 来源：`{record['gbk_path']}`。",
        f"- 最初归档 GBK：`{record['raw_gbk_path']}`。",
    ]
    if record.get("annotation_source_kind"):
        lines.append(f"- 注释来源处理：{_display(record['annotation_source_kind'])}；"
                     f"记录的修复数：{_display(record.get('annotation_repair_count'))}；"
                     f"未解决 aSDomain 数：{_display(record.get('unresolved_asdomain_count'))}。")
    lines.append("")
    if not products:
        lines.append("本地产物表没有可明确关联的产物记录；不从 GCF 名称或预测类型推断产物。")
    else:
        basis = ("benchmark BGC ID" if record["product_linkage_basis"] == "benchmark_bgc_id"
                 else "GenBank record 中的精确 MIBiG accession")
        lines.append(f"已记录产物（依据 {basis} 关联；保留全部 {len(products)} 条）：")
        lines.append("")
        for product in products:
            label = f"{_display(product['product_id'])} — {_display(product['compound_name'])}"
            url = product["npatlas_url"]
            if url:
                # The URL is copied from the verified source table, never invented.
                label += f"（[NPAtlas 原数据链接](<{url}>)）"
            lines.extend([
                f"- {label}；分子式：{_display(product['molecular_formula'])}。",
                f"  SMILES：`{product['smiles']}`",
            ])
        lines.extend(["", f"产物来源：`{record['product_source_path']}`；"
                      "原表行标识和完整结构信息保存在 review.tsv 的 products_json 中。"])
    return lines


def write_review_packet(output, queries, matches, catalog, protocol):
    """Write new review files and exact GenBank copies; leave verdicts empty.

    ``queries`` is an ordered list of sample IDs. ``matches`` contains one row
    per query/model/rank, with head and lora ranks 1..3. The caller owns its main
    metadata and may place these files in an existing empty report directory.
    """
    output = Path(output).expanduser().resolve()
    queries, matches = list(queries), [dict(row) for row in matches]
    _require(queries and len(queries) == len(set(queries)), "Queries must be unique and nonempty")
    _require(all(key in catalog and _SAFE_ID.fullmatch(key) for key in queries), "Unknown or unsafe query ID")
    query_ranks = {key: index for index, key in enumerate(queries, 1)}
    by_query = defaultdict(list)
    slots = set()
    for row in matches:
        key, model, rank, hit = row["query_id"], row["model"], int(row["rank"]), row["match_id"]
        _require(key in query_ranks and model in {"head", "lora"} and rank in {1, 2, 3},
                 "Unexpected query/model/rank in matches")
        _require(hit in catalog and _SAFE_ID.fullmatch(hit) and hit != key, "Invalid match ID or self match")
        _require(int(row["query_rank"]) == query_ranks[key], "Query rank disagrees with query ordering")
        _require(math.isfinite(float(row["cosine_similarity"])), "Nonfinite cosine similarity")
        _require((key, model, rank) not in slots, "Repeated query/model/rank")
        slots.add((key, model, rank))
        by_query[key].append(row)
    _require(len(slots) == len(queries) * 6, "Expected head and lora top three for every query")
    for key in queries:
        for model in ("head", "lora"):
            _require(len({row["match_id"] for row in by_query[key] if row["model"] == model}) == 3,
                     f"Repeated match inside top three: {key}/{model}")
    paths = [output / "README.md", output / "review.tsv", output / "cases", output / "gbk"]
    _require(not any(path.exists() for path in paths), "Review files already exist; do not overwrite manual work")
    involved = set(queries) | {row["match_id"] for row in matches}
    # Validate all sources before any output; copy the very bytes that were verified.
    gbk_bytes = {}
    for key in sorted(involved):
        record = catalog[key]
        raw = Path(record["gbk_path"]).read_bytes()
        _require(sha256(raw).hexdigest() == record["gbk_sha256"], f"GenBank source changed: {key}")
        if record.get("raw_gbk_sha256"):
            _require(file_sha256(record["raw_gbk_path"]) == record["raw_gbk_sha256"],
                     f"Archived GenBank source changed: {key}")
        gbk_bytes[key] = raw
    output.mkdir(parents=True, exist_ok=True)
    (output / "cases").mkdir()
    (output / "gbk").mkdir()
    for key, raw in gbk_bytes.items():
        path = output / "gbk" / f"{key}.gbk"
        with path.open("xb") as handle:
            handle.write(raw)
        _require(file_sha256(path) == catalog[key]["gbk_sha256"], f"Copied GenBank hash mismatch: {key}")

    identity_fields = (
        "source_collection", "split", "dataset", "original_bgc_id", "record_id",
        "record_description", "organism", "dna_length_bp", "cds_count", "gcf_raw",
        "annotation_status", "annotation_complete", "annotation_source_kind",
        "annotation_repair_count", "unresolved_asdomain_count",
        "predicted_bgc_types_json", "products_json", "product_linkage_basis",
        "product_source_path", "gbk_path", "raw_gbk_path", "gbk_sha256", "raw_gbk_sha256",
        "dna_sha256", "dna_rc_canonical_sha256", "homology_group_id",
    )
    match_fields = ["query_rank", "query_id", "model", "rank", "match_id", "cosine_similarity"]
    match_fields += sorted(set().union(*(row.keys() for row in matches)) - set(match_fields) - set(_MANUAL_FIELDS))
    rows = []
    matches.sort(key=lambda row: (query_ranks[row["query_id"]], ("head", "lora").index(row["model"]), int(row["rank"])))
    for match in matches:
        row = {name: match.get(name, "") for name in match_fields}
        for prefix, key in (("query", match["query_id"]), ("match", match["match_id"])):
            row.update({f"{prefix}_{name}": catalog[key].get(name, "") for name in identity_fields})
            row[f"{prefix}_gbk_copy"] = f"gbk/{key}.gbk"
        row.update({name: "" for name in _MANUAL_FIELDS})
        rows.append(row)
    with (output / "review.tsv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    index = []
    for number, key in enumerate(queries, 1):
        filename = f"{number:02d}_{key}.md"
        index.append(f"{number}. [{key}](cases/{quote(filename)})")
        lines = [f"# {number:02d} · {key}", "", "[返回目录](../README.md) · [填写人工审阅表](../review.tsv)",
                 "", "## 查询 BGC", "", *_card(catalog[key])]
        for model in ("head", "lora"):
            lines.extend(["", f"## {model} 最近的三个匹配", ""])
            for match in sorted((row for row in by_query[key] if row["model"] == model), key=lambda row: int(row["rank"])):
                hit = match["match_id"]
                lines.extend([f"### {match['rank']}. {hit}", "",
                              f"余弦相似度：{float(match['cosine_similarity']):.8f}；"
                              f"与查询同源组相同：{_display(match.get('same_homology_group'))}；"
                              f"候选库同 DNA / 反向互补等价组大小：{_display(match.get('candidate_duplicate_group_size'))}。",
                              "", *_card(catalog[hit]), "",
                              "人工判断（待填写）：产物相似性；结构域/模块架构；序列证据；综合判断及依据。", ""])
        (output / "cases" / filename).write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    seed = protocol.get("seed", protocol.get("sampling_seed", "见上级 protocol.json"))
    gallery_count = protocol.get("gallery_count", protocol.get("candidate_count", 1443))
    readme = [
        "# head / LoRA 人工匹配审阅包", "",
        f"从内部 test 的 113 个 BGC 中随机抽取 {len(queries)} 个，抽样 seed：{seed}。"
        f"每个查询分别用 head 和 LoRA 特征检索候选库，保留各自最近的三个匹配，共 {len(matches)} 条审阅记录。",
        "",
        f"候选库为目前具有两种模型向量的 {gallery_count} 个样本：内部 train 908、validation 114 和 B/E/G/H 421。"
        "内部 test 不在候选库。使用余弦相似度；具体模型和向量来源以本审阅任务的 protocol / metadata 为准。",
        "",
        "检索时排除查询自身及与查询 DNA 完全相同或互为反向互补的其他记录。候选之间的 DNA 等价记录保留，"
        "并标出等价组大小；因此同一查询的三个最佳匹配可能包含同一 DNA 的不同来源记录。",
        "",
        "## 如何检查", "",
        "先打开下方病例页查看查询及两组匹配。每张卡片都列出来源数据集、原始 BGC ID、GenBank record、"
        "原始文件路径和可打开的本地 GBK 副本。副本与提取向量时对应的 GBK 字节完全相同；"
        "G/H 部分文件经过已有的坐标或注释修复，最初归档路径单独列出。",
        "",
        "在 [review.tsv](review.tsv) 填写人工评判列。产物、结构域/模块和序列相似性分别记录；"
        "可填写“相似 / 部分相似 / 不相似 / 证据不足”，综合判断也可使用同样的选项。"
        "manual_evidence 填支持判断的记录或文献，manual_notes 填备注；reviewer / reviewed_at 填审阅者及日期。"
        "所有人工评判默认留空。",
        "",
        "## 来源与解释范围", "",
        "- MIBiG / NPAtlas benchmark：内部 train / validation / test；产物信息来自已校验的本地 NPAtlas_bm_v1 原表与映射。",
        "- B/E/G/H benchmark：外部四个数据集；稳定 sample_id 与 original_bgc_id 同时保留。"
        "只有 GenBank record 明确匹配 MIBiG accession 时，才附加已有 NPAtlas 产物映射。",
        "- GCF 是原始家族标签；预测 BGC 类型来自 GenBank 的 region / protocluster / cand_cluster 注释；"
        "已记录产物单独列出。三者不视为同一种证据，GCF 名称不自动代表真实产物或功能。",
        "- 未提供物种、注释完整性状态或产物映射时保持未知。没有映射不代表没有产物。"
        "NPAtlas 链接逐字来自本地原表，本次未联网验证。",
        "- train 候选被用于模型训练，validation 候选参与模型选择；本包用于人工检查检索结果，"
        "不能直接替代独立的泛化性能评价。DNA 等价组大小和同源组字段仅作检查线索，不自动作为生物学结论。",
        "- 同一查询的 head / LoRA 相似度分别用于各自排序，数值大小不能直接充当两种方法效果优劣的证据。",
        "",
        f"包内共有 {len(involved)} 个不同样本的 GBK 副本。review.tsv 每行保留查询与匹配双方的来源、结构和哈希信息。",
        "", "## 病例目录", "", *index, "",
    ]
    (output / "README.md").write_text("\n".join(readme), encoding="utf-8")
