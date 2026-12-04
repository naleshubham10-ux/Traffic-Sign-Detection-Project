"""
Hand-crafted feature extraction for the classical ML models.

Traffic signs are defined by two things: SHAPE (circle, triangle, octagon,
the pictogram inside) and COLOUR (red border, blue background, yellow...).
So each image is described by:

* HOG (Histogram of Oriented Gradients) on the grayscale image -> shape/edges
* HSV colour histogram                                         -> colour
* A small 16x16 grayscale thumbnail                            -> coarse layout

The extractor is an sklearn transformer, so the whole chain
(features -> scaling -> PCA -> classifier) is saved as ONE pipeline and can be
applied directly to preprocessed images at prediction time.
"""
from __future__ import annotations

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin

from . import config


def _features_one(img: np.ndarray, hog_params: dict, bins: int) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    f_hog = hog(gray, feature_vector=True, **hog_params)

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hists = []
    for ch, rng in zip(range(3), ((0, 180), (0, 256), (0, 256))):
        h = cv2.calcHist([hsv], [ch], None, [bins], list(rng)).ravel()
        hists.append(h / (h.sum() + 1e-6))
    f_col = np.concatenate(hists)

    f_thumb = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA).ravel() / 255.0
    return np.concatenate([f_hog, f_col, f_thumb]).astype(np.float32)


class ImageFeatureExtractor(BaseEstimator, TransformerMixin):
    """Flattened RGB images (N, S*S*3) -> feature matrix (N, F)."""

    def __init__(self, img_size: int = config.IMG_SIZE, hog_params: dict | None = None,
                 color_bins: int = config.COLOR_HIST_BINS, n_jobs: int = -1):
        self.img_size = img_size
        self.hog_params = hog_params
        self.color_bins = color_bins
        self.n_jobs = n_jobs

    def fit(self, X, y=None):  # noqa: D401 - stateless
        return self

    def transform(self, X):
        X = np.asarray(X)
        imgs = X.reshape(-1, self.img_size, self.img_size, 3).astype(np.uint8)
        params = self.hog_params or config.HOG_PARAMS
        feats = Parallel(n_jobs=self.n_jobs, batch_size=256)(
            delayed(_features_one)(im, params, self.color_bins) for im in imgs)
        return np.vstack(feats)


def flatten(X: np.ndarray) -> np.ndarray:
    """(N, S, S, 3) -> (N, S*S*3) - the input format of the ML pipelines."""
    return X.reshape(len(X), -1)
