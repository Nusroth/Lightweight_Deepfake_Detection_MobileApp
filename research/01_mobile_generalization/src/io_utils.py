from __future__ import annotations

import json
import os
import random
import shutil
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def project_dirs(project_root: str | Path) -> dict[str, Path]:
    root = Path(project_root)
    names = [
        "splits", "tfrecords", "manifests", "previews", "models",
        "logs", "results", "exports", "reports"
    ]
    out = {"root": root}
    for name in names:
        path = root / name
        path.mkdir(parents=True, exist_ok=True)
        out[name] = path
    return out


def ensure_extracted(zip_path: str | Path, runtime_data_dir: str | Path) -> Path:
    zip_path = Path(zip_path)
    runtime_data_dir = Path(runtime_data_dir)
    marker = runtime_data_dir / ".extraction_complete"
    if marker.exists() and any(runtime_data_dir.rglob("*.mp4")):
        return runtime_data_dir
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset ZIP not found: {zip_path}")
    if runtime_data_dir.exists():
        shutil.rmtree(runtime_data_dir)
    runtime_data_dir.mkdir(parents=True, exist_ok=True)
    local_zip = runtime_data_dir.parent / zip_path.name
    shutil.copy2(zip_path, local_zip)
    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(runtime_data_dir)
    local_zip.unlink(missing_ok=True)
    marker.write_text("ok", encoding="utf-8")
    return runtime_data_dir


def find_dataset_root(runtime_data_dir: str | Path) -> Path:
    root = Path(runtime_data_dir)
    candidates = [root] + [p for p in root.iterdir() if p.is_dir()]
    required = {"Celeb-real", "Celeb-synthesis", "YouTube-real"}
    for candidate in candidates:
        children = {p.name for p in candidate.iterdir() if p.is_dir()}
        if required.issubset(children):
            return candidate
    raise FileNotFoundError(
        f"Could not find Celeb-DF folders under {root}. Expected {sorted(required)}"
    )
