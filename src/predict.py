"""
Predict the traffic sign in one or more images.

    python -m src.predict path/to/sign.png [more.png ...] [--top 3]

Uses whichever model train.py selected as final (CNN or classical ML).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from . import config
from .data_loader import read_image
from .features import flatten
from .preprocessing import preprocess_image


class TrafficSignPredictor:
    def __init__(self, models_dir: Path = config.MODELS_DIR, prefer: str | None = None):
        meta_path = Path(models_dir) / config.METADATA_PATH.name
        if not meta_path.exists():
            raise FileNotFoundError("No trained model found - run `python -m src.train` first.")
        self.meta = json.loads(meta_path.read_text())
        self.kind = prefer or self.meta["final_model"]
        self.size = self.meta["img_size"]
        self.use_clahe = self.meta.get("use_clahe", True)
        if self.kind == "cnn":
            import tensorflow as tf
            self.model = tf.keras.models.load_model(Path(models_dir) / config.CNN_MODEL_PATH.name)
            self.le = joblib.load(Path(models_dir) / config.LABEL_ENCODER_PATH.name)
            self.classes = list(self.le.classes_)
        else:
            self.model = joblib.load(Path(models_dir) / config.BEST_ML_MODEL_PATH.name)
            self.classes = list(self.model.classes_)

    def _prep(self, img_rgb: np.ndarray) -> np.ndarray:
        return preprocess_image(img_rgb, self.size, self.use_clahe)[None]

    def predict_array(self, img_rgb: np.ndarray, top: int = 3):
        x = self._prep(img_rgb)
        if self.kind == "cnn":
            proba = self.model.predict(x.astype(np.float32), verbose=0)[0]
        elif hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(flatten(x))[0]
        else:
            pred = self.model.predict(flatten(x))[0]
            proba = np.array([1.0 if c == pred else 0.0 for c in self.classes])
        order = np.argsort(proba)[::-1][:top]
        return [(str(self.classes[i]), float(proba[i])) for i in order]

    def predict_path(self, path, top: int = 3):
        img = read_image(path)
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        return self.predict_array(img, top)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Traffic sign prediction")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--model", choices=["cnn", "ml"], default=None,
                    help="force a model type (default: the one chosen during training)")
    args = ap.parse_args(argv)
    pred = TrafficSignPredictor(prefer=args.model)
    print(f"Model: {pred.meta['final_model_name'] if args.model is None else args.model}")
    for p in args.images:
        res = pred.predict_path(p, args.top)
        print(f"\n{p}")
        for rank, (label, prob) in enumerate(res, 1):
            print(f"  {rank}. {label:<35} {prob * 100:6.2f}%")


if __name__ == "__main__":
    main()
