"""
Dataset discovery and loading.

The DataMites zip contains "directories with images of different traffic
signs". The exact layout can vary, so the loader is deliberately flexible:

* It searches data/raw/ recursively for image files.
* The class label of an image is the name of the folder it sits in.
* If a folder on the path is called train/training or test/testing/val, that
  folder decides which split the image belongs to (otherwise we split later).
* If an image sits directly in a split folder (GTSRB style "Test/00001.png")
  its label is looked up in any CSV found in the dataset that has a
  path/filename column and a class id column.
* If a CSV maps numeric class ids to readable names (e.g. labels.csv /
  signnames.csv with columns ClassId, Name) numeric folder names are replaced
  by the readable names.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

TRAIN_NAMES = {"train", "training", "train_set", "trainset"}
TEST_NAMES = {"test", "testing", "test_set", "testset", "val", "valid", "validation"}
GENERIC_NAMES = TRAIN_NAMES | TEST_NAMES | {"images", "image", "data", "dataset", "raw", "meta"}


# ----------------------------------------------------------------------------
# CSV helpers
# ----------------------------------------------------------------------------
def _find_col(columns, candidates):
    low = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        for key, original in low.items():
            if key == cand or key.replace("_", "") == cand:
                return original
    return None


def _read_csv_any(path: Path) -> pd.DataFrame | None:
    for sep in (",", ";", "\t"):
        try:
            df = pd.read_csv(path, sep=sep)
            if df.shape[1] >= 2:
                return df
        except Exception:  # noqa: BLE001 - any malformed CSV is skipped
            continue
    return None


def load_csv_metadata(root: Path):
    """Return (id_to_name, file_to_label) mappings found in CSV files."""
    id_to_name: dict[str, str] = {}
    file_to_label: dict[str, str] = {}
    for csv_path in root.rglob("*.csv"):
        df = _read_csv_any(csv_path)
        if df is None:
            continue
        id_col = _find_col(df.columns, ["classid", "class_id", "label", "class", "id"])
        name_col = _find_col(df.columns, ["name", "signname", "sign_name", "classname", "class_name", "description"])
        path_col = _find_col(df.columns, ["path", "filename", "file", "image", "imagepath", "image_path"])
        if id_col and name_col and not path_col:
            for cid, name in zip(df[id_col], df[name_col]):
                id_to_name[str(cid).strip()] = str(name).strip()
            log.info("Class-name mapping read from %s (%d classes)", csv_path.name, len(df))
        if id_col and path_col:
            for p, cid in zip(df[path_col], df[id_col]):
                file_to_label[Path(str(p)).name.lower()] = str(cid).strip()
            log.info("Per-file labels read from %s (%d rows)", csv_path.name, len(df))
    return id_to_name, file_to_label


# ----------------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------------
def discover_images(root: Path | str = config.RAW_DATA_DIR) -> pd.DataFrame:
    """Scan *root* and return a DataFrame with columns path, label, split."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    id_to_name, file_to_label = load_csv_metadata(root)
    rows, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in config.IMG_EXTENSIONS:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in p.parts):
            continue
        rel_parts = [x.lower() for x in p.relative_to(root).parts[:-1]]

        split = "unspecified"
        if any(x in TEST_NAMES for x in rel_parts):
            split = "test"
        elif any(x in TRAIN_NAMES for x in rel_parts):
            split = "train"

        parent = p.parent.name
        if parent.lower() in GENERIC_NAMES or p.parent == root:
            label = file_to_label.get(p.name.lower())
            if label is None:
                skipped += 1
                continue
        else:
            label = parent

        label = id_to_name.get(label.lstrip("0") or "0", id_to_name.get(label, label))
        rows.append({"path": str(p), "label": str(label), "split": split})

    if skipped:
        log.warning("%d images skipped: no class folder and no CSV label", skipped)
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(
            f"No labelled images found under {root}. Extract the dataset zip into data/raw/ "
            "so that each traffic-sign class has its own folder.")

    counts = df["label"].value_counts()
    rare = counts[counts < config.MIN_IMAGES_PER_CLASS].index
    if len(rare):
        log.warning("Dropping %d classes with < %d images: %s",
                    len(rare), config.MIN_IMAGES_PER_CLASS, list(rare))
        df = df[~df["label"].isin(rare)].reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# Image reading
# ----------------------------------------------------------------------------
def read_image(path: str | Path) -> np.ndarray | None:
    """Read an image as RGB uint8. Returns None for unreadable/corrupt files."""
    data = np.fromfile(str(path), dtype=np.uint8)   # works with non-ASCII paths
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def image_stats(df: pd.DataFrame, sample: int | None = None) -> pd.DataFrame:
    """Return width / height / channels / brightness per image (for EDA)."""
    sub = df if sample is None or len(df) <= sample else df.sample(sample, random_state=config.RANDOM_STATE)
    out = []
    for path, label in zip(sub["path"], sub["label"]):
        img = read_image(path)
        if img is None:
            out.append({"path": path, "label": label, "readable": False})
            continue
        h, w = img.shape[:2]
        out.append({"path": path, "label": label, "readable": True, "width": w, "height": h,
                    "aspect_ratio": w / h, "brightness": float(img.mean())})
    return pd.DataFrame(out)
