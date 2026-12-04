"""Configuration for frozen ESM2 vectors and product-supervised heads."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path


@dataclass
class TrainingConfig:
    project_root: str = str(Path(__file__).resolve().parents[1])
    split_dir: str = "data/processed/dna_homology_split_v1"
    matrix_path: str = "data/raw/BGC-clustering-benchmark/tanimoto_results/NPAtlas_bm_v1.tsv"
    feature_dir: str = "data/embeddings/esm_dual_v1"
    output_dir: str | None = None
    pooling: str = "mean"
    mode: str = "head"
    seed: int = 42
    device: str = "cpu"
    projection_dim: int = 256
    max_epochs: int = 20
    patience: int = 4
    min_delta: float = 0.0001
    triplets_per_update: int = 8
    head_lr: float = 0.0001
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    eval_k: int = 10

    def validate(self):
        if self.pooling not in {"mean", "bos"}:
            raise ValueError("pooling must be mean or bos")
        if self.mode not in {"frozen", "head"}:
            raise ValueError("ESM mode must be frozen or head")
        if not (self.device == "cpu" or self.device == "cuda" or self.device.startswith("cuda:")):
            raise ValueError("device must be cpu or cuda:N")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for key in ("projection_dim", "max_epochs", "patience", "triplets_per_update", "eval_k"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("head_lr", "max_grad_norm", "min_delta", "weight_decay", "warmup_ratio"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            if value < 0 or (key in {"head_lr", "max_grad_norm"} and value == 0):
                raise ValueError(f"Invalid {key}")
        if self.warmup_ratio >= 1:
            raise ValueError("warmup_ratio must be less than one")
        for key in ("project_root", "split_dir", "matrix_path", "feature_dir"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"{key} must be a nonempty path string")
        if self.output_dir is not None and (not isinstance(self.output_dir, str) or not self.output_dir):
            raise ValueError("output_dir must be null or a nonempty path string")
        return self

    def path(self, key):
        value = getattr(self, key)
        if key == "output_dir" and value is None:
            value = f"runs/esm_{self.pooling}_{self.mode}_s{self.seed}"
        path = Path(value).expanduser()
        return (path if path.is_absolute() else Path(self.project_root).expanduser() / path).resolve()

    def to_dict(self):
        return asdict(self)


def load_config(path=None, overrides=None):
    values = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("ESM training config must be a JSON object")
    values.update({key: value for key, value in (overrides or {}).items() if value is not None})
    unknown = set(values) - {item.name for item in fields(TrainingConfig)}
    if unknown:
        raise ValueError(f"Unknown ESM configuration keys: {sorted(unknown)}")
    config = TrainingConfig(**values)
    config.project_root = str(Path(config.project_root).expanduser().resolve())
    return config.validate()
