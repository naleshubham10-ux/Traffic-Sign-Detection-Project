"""
End-to-end training script.

    python -m src.train                       # full run (ML models + CNN)
    python -m src.train --no-cnn              # classical ML only
    python -m src.train --data path/to/folder # custom dataset location

Steps
 1. Discover images + labels           6. Train & compare 6 ML models (validation set)
 2. Preprocess (resize 32x32, CLAHE)   7. Hyper-parameter tuning of the best ML model
 3. Remove corrupt / duplicate images  8. Train the CNN
 4. Stratified train/val/test split    9. Pick the final model, evaluate on the test set
 5. Augment minority classes (train)  10. Save model, label encoder, metadata, reports
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GridSearchCV, PredefinedSplit  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import LabelEncoder  # noqa: E402

from . import config  # noqa: E402
from .cnn_model import tf_available, train_cnn  # noqa: E402
from .data_loader import discover_images  # noqa: E402
from .evaluate import (compute_metrics, plot_confusion_matrix, plot_history,  # noqa: E402
                       plot_misclassified, report_df)
from .features import ImageFeatureExtractor, flatten  # noqa: E402
from .models import PARAM_GRIDS, get_models  # noqa: E402
from .preprocessing import (balance_with_augmentation, load_images,  # noqa: E402
                            remove_duplicates, split_data)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("train")


def compare_models(F_tr, y_tr, F_va, y_va) -> tuple[pd.DataFrame, dict]:
    rows, fitted = [], {}
    for name, model in get_models().items():
        t0 = time.time()
        model.fit(F_tr, y_tr)
        secs = time.time() - t0
        tr_acc = compute_metrics(y_tr, model.predict(F_tr))["accuracy"]
        m = compute_metrics(y_va, model.predict(F_va))
        rows.append({"model": name, "train_accuracy": tr_acc, "val_accuracy": m["accuracy"],
                     "val_precision": m["precision_macro"], "val_recall": m["recall_macro"],
                     "val_f1_macro": m["f1_macro"], "train_time_s": secs})
        fitted[name] = model
        log.info("%-22s val_acc=%.4f  f1=%.4f  (%.1fs)", name, m["accuracy"], m["f1_macro"], secs)
    df = pd.DataFrame(rows).sort_values("val_f1_macro", ascending=False).reset_index(drop=True)
    return df, fitted


def tune_model(name, F_tr, y_tr, F_va, y_va):
    """Grid search using the fixed validation set (PredefinedSplit).

    Ordinary k-fold CV would be leaky here because augmented copies of the same
    photo could land in both the training and the validation folds.
    """
    X = np.vstack([F_tr, F_va])
    y = np.concatenate([y_tr, y_va])
    fold = np.r_[np.full(len(y_tr), -1), np.zeros(len(y_va))]
    gs = GridSearchCV(get_models()[name], PARAM_GRIDS[name], cv=PredefinedSplit(fold),
                      scoring="f1_macro", n_jobs=-1, refit=False, verbose=0)
    gs.fit(X, y)
    log.info("Best params for %s: %s (val f1=%.4f)", name, gs.best_params_, gs.best_score_)
    best = get_models()[name].set_params(**gs.best_params_)
    best.fit(F_tr, y_tr)          # refit on training data only
    return best, gs.best_params_, pd.DataFrame(gs.cv_results_)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train traffic-sign classifiers")
    ap.add_argument("--data", default=str(config.RAW_DATA_DIR))
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.CNN_EPOCHS)
    args = ap.parse_args(argv)

    # 1-3 -------------------------------------------------------------------
    df = discover_images(args.data)
    log.info("Found %d images in %d classes", len(df), df["label"].nunique())
    X, y, df = load_images(df)
    X, y, df, n_dup = remove_duplicates(X, y, df)

    # 4-5 -------------------------------------------------------------------
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(X, y, df)
    log.info("Split -> train %d | val %d | test %d", len(y_tr), len(y_va), len(y_te))
    if config.AUGMENT:
        X_tr_aug, y_tr_aug = balance_with_augmentation(X_tr, y_tr)
        log.info("After augmentation: %d training images", len(y_tr_aug))
    else:
        X_tr_aug, y_tr_aug = X_tr, y_tr
    classes = sorted(np.unique(y))

    # 6 ---------------------------------------------------------------------
    extractor = ImageFeatureExtractor()
    F_tr = extractor.transform(flatten(X_tr_aug))
    F_va = extractor.transform(flatten(X_va))
    F_te = extractor.transform(flatten(X_te))
    log.info("Feature vector length: %d", F_tr.shape[1])
    comparison, fitted = compare_models(F_tr, y_tr_aug, F_va, y_va)

    # 7 ---------------------------------------------------------------------
    best_name = comparison.loc[0, "model"]
    best_params = {}
    best_ml = fitted[best_name]
    if not args.no_tune:
        best_ml, best_params, _ = tune_model(best_name, F_tr, y_tr_aug, F_va, y_va)
    ml_val = compute_metrics(y_va, best_ml.predict(F_va))
    ml_test_pred = best_ml.predict(F_te)
    ml_test = compute_metrics(y_te, ml_test_pred)
    log.info("Tuned %s -> val acc %.4f | TEST acc %.4f", best_name, ml_val["accuracy"], ml_test["accuracy"])

    full_ml = Pipeline([("features", extractor), ("model", best_ml)])
    joblib.dump(full_ml, config.BEST_ML_MODEL_PATH)

    rows = [{"model": f"{best_name} (tuned)", **{f"val_{k}": v for k, v in ml_val.items()},
             **{f"test_{k}": v for k, v in ml_test.items()}}]

    # 8 ---------------------------------------------------------------------
    le = LabelEncoder().fit(classes)
    joblib.dump(le, config.LABEL_ENCODER_PATH)
    cnn_val = cnn_test = None
    if not args.no_cnn and tf_available():
        model, hist = train_cnn(X_tr_aug, le.transform(y_tr_aug), X_va, le.transform(y_va),
                                len(classes), epochs=args.epochs)
        plot_history(hist, config.FIGURES_DIR / "cnn_training_history.png")
        cnn_val_pred = le.inverse_transform(model.predict(X_va.astype(np.float32), verbose=0).argmax(1))
        cnn_test_pred = le.inverse_transform(model.predict(X_te.astype(np.float32), verbose=0).argmax(1))
        cnn_val = compute_metrics(y_va, cnn_val_pred)
        cnn_test = compute_metrics(y_te, cnn_test_pred)
        model.save(config.CNN_MODEL_PATH)
        rows.append({"model": "CNN (deep learning)", **{f"val_{k}": v for k, v in cnn_val.items()},
                     **{f"test_{k}": v for k, v in cnn_test.items()}})
        log.info("CNN -> val acc %.4f | TEST acc %.4f", cnn_val["accuracy"], cnn_test["accuracy"])
    elif not args.no_cnn:
        log.warning("TensorFlow not installed - CNN skipped (pip install tensorflow)")

    # 9 ---------------------------------------------------------------------
    use_cnn = cnn_val is not None and cnn_val["f1_macro"] > ml_val["f1_macro"]
    final_name = "CNN (deep learning)" if use_cnn else f"{best_name} (tuned)"
    final_pred = cnn_test_pred if use_cnn else ml_test_pred
    final_test = cnn_test if use_cnn else ml_test
    log.info("FINAL MODEL: %s | test accuracy %.4f", final_name, final_test["accuracy"])

    # 10 --------------------------------------------------------------------
    comparison.to_csv(config.MODEL_COMPARISON_CSV, index=False)
    pd.DataFrame(rows).to_csv(config.REPORTS_DIR / "final_models_test_results.csv", index=False)
    report_df(y_te, final_pred, labels=classes).to_csv(config.REPORTS_DIR / "classification_report.csv")
    plot_confusion_matrix(y_te, final_pred, classes, f"Confusion matrix - {final_name}",
                          config.FIGURES_DIR / "confusion_matrix.png")
    plot_misclassified(X_te, y_te, final_pred, save_path=config.FIGURES_DIR / "misclassified.png")

    meta = {
        "project": "PRAICP-1002 Traffic Sign Detection",
        "author": "Keshav Waghmode, Sandip University, Nashik",
        "trained_on": datetime.now().isoformat(timespec="seconds"),
        "final_model": "cnn" if use_cnn else "ml",
        "final_model_name": final_name,
        "best_ml_model": best_name, "best_ml_params": {k: str(v) for k, v in best_params.items()},
        "img_size": config.IMG_SIZE, "use_clahe": config.USE_CLAHE,
        "classes": [str(c) for c in classes], "num_classes": len(classes),
        "n_images": int(len(y)), "duplicates_removed": int(n_dup),
        "split_sizes": {"train": int(len(y_tr)), "train_augmented": int(len(y_tr_aug)),
                        "val": int(len(y_va)), "test": int(len(y_te))},
        "test_metrics": {k: round(float(v), 4) for k, v in final_test.items()},
    }
    config.METADATA_PATH.write_text(json.dumps(meta, indent=2))
    log.info("Artefacts saved in %s and %s", config.MODELS_DIR, config.REPORTS_DIR)
    return meta


if __name__ == "__main__":
    main()
