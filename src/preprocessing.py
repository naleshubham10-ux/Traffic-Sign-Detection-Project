"""
Image preprocessing, train/validation/test splitting and data augmentation.

Preprocessing pipeline for every image
--------------------------------------
1. Read as RGB (grayscale / RGBA converted to 3-channel RGB).
2. Resize to IMG_SIZE x IMG_SIZE with area interpolation (best for shrinking).
3. CLAHE on the luminance (Y) channel - evens out very dark / over-exposed
   photos, a common problem in traffic-sign images taken in sunlight or at night.
4. Pixel values are kept as uint8 here; scaling to [0, 1] is done by the models.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .data_loader import read_image

log = logging.getLogger(__name__)
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def preprocess_image(img: np.ndarray, size: int = config.IMG_SIZE,
                     use_clahe: bool = config.USE_CLAHE) -> np.ndarray:
    """Resize + contrast-normalise one RGB uint8 image."""
    interp = cv2.INTER_AREA if min(img.shape[:2]) > size else cv2.INTER_CUBIC
    img = cv2.resize(img, (size, size), interpolation=interp)
    if use_clahe:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        ycrcb[..., 0] = _clahe.apply(ycrcb[..., 0])
        img = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return img


def load_images(df: pd.DataFrame, size: int = config.IMG_SIZE):
    """Read + preprocess every image listed in *df*.

    Returns X (N, size, size, 3) uint8, y (N,) str, kept DataFrame.
    Unreadable files are dropped and reported.
    """
    images, keep = [], []
    for i, path in enumerate(df["path"]):
        img = read_image(path)
        if img is None:
            continue
        images.append(preprocess_image(img, size))
        keep.append(i)
    bad = len(df) - len(keep)
    if bad:
        log.warning("%d unreadable/corrupt images removed", bad)
    kept = df.iloc[keep].reset_index(drop=True)
    X = np.stack(images).astype(np.uint8)
    return X, kept["label"].to_numpy(), kept


def remove_duplicates(X: np.ndarray, y: np.ndarray, df: pd.DataFrame):
    """Drop exact duplicate images (same preprocessed pixels) to avoid leakage."""
    hashes = [hash(x.tobytes()) for x in X]
    mask = ~pd.Series(hashes).duplicated().to_numpy()
    n = int((~mask).sum())
    if n:
        log.info("Removed %d exact duplicate images", n)
    return X[mask], y[mask], df[mask].reset_index(drop=True), n


def split_data(X, y, df, test_size=config.TEST_SIZE, val_size=config.VAL_SIZE,
               seed=config.RANDOM_STATE):
    """Stratified train / val / test split.

    If the dataset already has a dedicated test folder it is respected,
    otherwise TEST_SIZE of the data is held out.
    """
    split = df["split"].to_numpy()
    has_test = (split == "test").sum() > 0 and (split != "test").sum() > 0
    if has_test:
        te = split == "test"
        X_tv, y_tv, X_te, y_te = X[~te], y[~te], X[te], y[te]
        # keep only test classes that exist in training
        known = np.isin(y_te, np.unique(y_tv))
        X_te, y_te = X_te[known], y_te[known]
        log.info("Using dataset's own test folder (%d images)", len(y_te))
    else:
        X_tv, X_te, y_tv, y_te = train_test_split(
            X, y, test_size=test_size, stratify=_safe_strat(y), random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tv, y_tv, test_size=val_size, stratify=_safe_strat(y_tv), random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def _safe_strat(y):
    """Stratify only if every class has at least 2 samples."""
    _, c = np.unique(y, return_counts=True)
    return y if c.min() >= 2 else None


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random rotation, scale, shift and brightness change (no flips)."""
    h, w = img.shape[:2]
    angle = rng.uniform(-config.MAX_ROTATION_DEG, config.MAX_ROTATION_DEG)
    scale = rng.uniform(*config.SCALE_RANGE)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[:, 2] += rng.uniform(-config.MAX_SHIFT_PX, config.MAX_SHIFT_PX, size=2)
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32) * rng.uniform(*config.BRIGHTNESS_RANGE)
    return np.clip(out, 0, 255).astype(np.uint8)


def balance_with_augmentation(X, y, target=config.AUGMENT_TARGET_PER_CLASS,
                              seed=config.RANDOM_STATE):
    """Augment minority classes up to *target* images each (training set only)."""
    rng = np.random.default_rng(seed)
    new_X, new_y = [X], [y]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        need = target - len(idx)
        if need <= 0:
            continue
        picks = rng.choice(idx, size=need, replace=True)
        new_X.append(np.stack([augment_image(X[i], rng) for i in picks]))
        new_y.append(np.full(need, cls, dtype=y.dtype))
    return np.concatenate(new_X), np.concatenate(new_y)
