from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
FOLDER_LABELS = {
    "Celeb-real": (0, "real"),
    "YouTube-real": (0, "real"),
    "Celeb-synthesis": (1, "fake"),
}


def _norm_relative(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _identity_from_filename(filename: str) -> str:
    match = re.search(r"(id\d+)", filename)
    return match.group(1) if match else Path(filename).stem


def build_celebdf_index(dataset_root: str | Path) -> pd.DataFrame:
    dataset_root = Path(dataset_root)
    rows: list[dict] = []
    for folder, (label, label_name) in FOLDER_LABELS.items():
        folder_path = dataset_root / folder
        if not folder_path.exists():
            raise FileNotFoundError(f"Missing required folder: {folder_path}")
        for video in sorted(folder_path.rglob("*")):
            if video.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            relative_path = _norm_relative(str(video.relative_to(dataset_root)))
            rows.append({
                "video_key": f"celebdf::{relative_path}",
                "relative_path": relative_path,
                "filename": video.name,
                "source_folder": folder,
                "primary_identity": _identity_from_filename(video.name),
                "label": label,
                "label_name": label_name,
                "dataset": "CelebDF",
            })
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No labeled videos found in Celeb-DF directory")
    return df


def locate_official_test_file(dataset_root: str | Path) -> Path:
    dataset_root = Path(dataset_root)
    matches = list(dataset_root.rglob("List_of_testing_videos.txt"))
    if not matches:
        raise FileNotFoundError("List_of_testing_videos.txt was not found")
    return matches[0]


def parse_official_test_paths(test_file: str | Path) -> set[str]:
    paths: set[str] = set()
    for line in Path(test_file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        token = line.split()[-1]
        paths.add(_norm_relative(token))
    if not paths:
        raise ValueError(f"No paths parsed from {test_file}")
    return paths


def make_celebdf_splits(
    df: pd.DataFrame,
    official_test_paths: set[str],
    val_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    is_test = df["relative_path"].isin(official_test_paths)
    test_df = df[is_test].copy()
    remaining = df[~is_test].copy()
    if test_df.empty:
        sample = sorted(list(official_test_paths))[:5]
        raise ValueError(
            "Official test paths did not match the extracted dataset. "
            f"Examples from test file: {sample}"
        )
    train_df, val_df = train_test_split(
        remaining,
        test_size=val_fraction,
        stratify=remaining["label"],
        random_state=seed,
    )
    return (
        train_df.sample(frac=1, random_state=seed).reset_index(drop=True),
        val_df.sample(frac=1, random_state=seed).reset_index(drop=True),
        test_df.sample(frac=1, random_state=seed).reset_index(drop=True),
    )


def make_quick_debug(df: pd.DataFrame, videos_per_class: int, seed: int) -> pd.DataFrame:
    chunks = []
    for label, group in df.groupby("label"):
        chunks.append(group.sample(min(videos_per_class, len(group)), random_state=seed + int(label)))
    return pd.concat(chunks, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)


def save_split_tables(
    all_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_dir: str | Path,
) -> None:
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    all_df.to_csv(split_dir / "celebdf_all.csv", index=False)
    train_df.to_csv(split_dir / "celebdf_train.csv", index=False)
    val_df.to_csv(split_dir / "celebdf_val.csv", index=False)
    test_df.to_csv(split_dir / "celebdf_test.csv", index=False)
