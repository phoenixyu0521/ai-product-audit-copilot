"""全局配置加载与路径定位。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "app_config.json"


def load_dotenv(env_path: Path | None = None) -> None:
    """轻量读取 .env 文件，不覆写已有环境变量。"""
    target = env_path or (PROJECT_ROOT / ".env")
    if not target.exists():
        return
    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    load_dotenv()
    path = config_path or DEFAULT_CONFIG_PATH
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if os.environ.get("AUDIT_DATASET_ROOT"):
        cfg["dataset_root"] = os.environ["AUDIT_DATASET_ROOT"]
    if os.environ.get("VLM_MODEL"):
        cfg.setdefault("vlm", {})["model"] = os.environ["VLM_MODEL"]
    if os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL"):
        cfg.setdefault("vlm", {})["has_api_key"] = True
    else:
        cfg.setdefault("vlm", {})["has_api_key"] = False
    return cfg


def get_dataset_paths(cfg: dict[str, Any] | None = None) -> dict[str, Path]:
    cfg = cfg or load_config()
    raw = cfg.get("dataset_root") or "data/o2_public"
    root = Path(raw)
    if not root.is_absolute():
        root = (PROJECT_ROOT / root).resolve()
    return {
        "root": root,
        "rules_dir": root / "01_规则包",
        "dev_dir": root / "03_公开开发集",
        "dev_inputs": root / "03_公开开发集" / "inputs" / "audit_inputs.jsonl",
        "dev_gold": root / "03_公开开发集" / "references" / "audit_gold.jsonl",
        "anno_dir": root / "03_公开开发集" / "标注样例",
        "anno_tasks": root / "03_公开开发集" / "标注样例" / "inputs" / "tasks.jsonl",
        "anno_targets": root / "03_公开开发集" / "标注样例" / "inputs" / "targets.jsonl",
        "anno_gold": root / "03_公开开发集" / "标注样例" / "references" / "annotation_gold.jsonl",
        "matrix_index": root / "03_公开开发集" / "矩阵教学索引.json",
    }
