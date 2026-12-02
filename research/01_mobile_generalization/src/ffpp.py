from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def build_ffpp_index(ffpp_root: str | Path, compression: str = "c23") -> pd.DataFrame:
    """Build a binary FF++ index from an already downloaded/extracted dataset.

    Expected canonical folders include original_sequences and manipulated_sequences.
    This function does not download FF++; obtain it through the official repository terms.
    """
    root = Path(ffpp_root)
    rows: list[dict] = []
    for path in root.rglob("*"):
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        norm = str(path).replace("\\", "/")
        if f"/{compression}/videos/" not in norm:
            continue
        if "/original_sequences/" in norm:
            label, label_name, method = 0, "real", "original"
        elif "/manipulated_sequences/" in norm:
            label, label_name = 1, "fake"
            parts = norm.split("/manipulated_sequences/", 1)[1].split("/")
            method = parts[0]
        else:
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        rows.append({
            "video_key": f"ffpp::{rel}",
            "relative_path": rel,
            "filename": path.name,
            "source_folder": method,
            "primary_identity": path.stem.split("_")[0],
            "label": label,
            "label_name": label_name,
            "dataset": f"FFPP_{compression}",
            "method": method,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No FF++ {compression} videos found under {root}")
    return df


def load_official_pairs(split_json: str | Path) -> set[str]:
    pairs = json.loads(Path(split_json).read_text(encoding="utf-8"))
    ids: set[str] = set()
    for a, b in pairs:
        ids.add(str(a))
        ids.add(str(b))
    return ids


def filter_by_official_split(df: pd.DataFrame, split_json: str | Path) -> pd.DataFrame:
    ids = load_official_pairs(split_json)
    return df[df["primary_identity"].isin(ids)].reset_index(drop=True)
