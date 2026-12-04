# 🚦 Traffic Sign Detection — PRAICP-1002

**DataMites™ AI Capstone Project** · Computer Vision / Image Classification

**Author:** Keshav Waghmode · Sandip University, Nashik

---

## 1. Business case
Develop a machine-learning model that predicts **which traffic sign** is shown in an image.
Traffic-sign recognition is a core part of driver-assistance systems (ADAS) and self-driving cars, which must read speed limits, stop/yield signs and warnings under poor lighting, blur and different camera angles.

### Project goals
1. **Image preprocessing**
2. **ML model to predict the traffic sign**

### Dataset
Directories with images of different traffic signs, one folder per class (DataMites: `PRAICP-1002-TrafSignDetc.zip`).

---

## 2. Project structure
```
PRAICP-1002-TrafSignDetc/
├── notebooks/
│   └── PRAICP-1002_Traffic_Sign_Detection.ipynb   ← main notebook (EDA → model → report)
├── src/
│   ├── config.py          all settings (paths, image size, augmentation, model params)
│   ├── data_loader.py     finds images and labels in any folder layout
│   ├── preprocessing.py   resize, CLAHE, dedup, stratified split, augmentation
│   ├── features.py        HOG + HSV colour histogram + thumbnail features
│   ├── models.py          6 ML pipelines + hyper-parameter grids
│   ├── cnn_model.py       CNN (TensorFlow/Keras)
│   ├── evaluate.py        metrics, confusion matrix, plots
│   ├── train.py           full training pipeline (command line)
│   └── predict.py         predict the sign in new images (command line)
├── app/                   Flask web app: upload an image and get a prediction
├── tools/make_demo_dataset.py   synthetic signs to smoke-test the code
├── data/raw/              ← extract the dataset zip here
├── models/                saved models (created by training)
├── reports/               model comparison CSVs and figures (created by training)
├── requirements.txt
└── README.md
```

---

## 3. Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```
Python 3.9 – 3.12 recommended. TensorFlow is only needed for the CNN; all classical ML parts run without it.

### Put the dataset in place
Download `PRAICP-1002-TrafSignDetc.zip` and extract it into `data/raw/`:
```
data/raw/<anything>/<class_name>/image001.png
```
Any nesting depth works. If the zip has `Train/` and `Test/` folders, the given test set is used; a CSV mapping class ids to sign names (e.g. `labels.csv`) is picked up automatically.

---

## 4. How to run

| Task | Command |
|---|---|
| Full analysis with explanations | `jupyter notebook notebooks/PRAICP-1002_Traffic_Sign_Detection.ipynb` → *Run All* |
| Train everything from the command line | `python -m src.train` |
| Classical ML only (no TensorFlow) | `python -m src.train --no-cnn` |
| Predict new images | `python -m src.predict path/to/sign1.png path/to/sign2.jpg` |
| Web app | `python app/app.py` → open http://127.0.0.1:5000 |
| Test without the real dataset | `python tools/make_demo_dataset.py --out data/demo` then `python -m src.train --data data/demo` |

Training writes the models to `models/` and the results to `reports/` (`model_comparison.csv`, `final_models_test_results.csv`, `classification_report.csv`, `figures/`).

---

## 5. Approach

```
Raw images → EDA → Preprocessing (RGB, 32×32, CLAHE) → Duplicate removal
→ Stratified train / validation / test split → Augmentation (train only)
→ Features (HOG + colour + thumbnail) → Scaler → PCA → 6 ML models
→ Grid-search tuning → CNN → Best model on validation F1 → Test-set evaluation → Saved model + web app
```

### 5.1 EDA
Class distribution and imbalance ratio · sample image per class · image size, aspect ratio and brightness distributions · corrupt-file check · mean image per class.

### 5.2 Preprocessing
* Convert grayscale / RGBA / `.ppm` images to 3-channel RGB.
* Resize to **32 × 32** (`INTER_AREA` for shrinking, `INTER_CUBIC` for enlarging).
* **CLAHE** on the luminance channel to fix dark / over-exposed photos without changing the sign colours.
* Remove exact duplicates (prevents train/test leakage).

### 5.3 Augmentation (training set only)
Small rotations (±12°), scaling, shifts and brightness changes; minority classes are augmented up to an equal count.
**No horizontal flips**, because a flip turns "turn left" into "turn right".

### 5.4 Models compared
| Family | Model |
|---|---|
| Linear | Logistic Regression |
| Instance-based | K-Nearest Neighbours |
| Kernel | SVM (RBF) |
| Ensembles | Random Forest, Extra Trees |
| Neural nets | MLP on features, **CNN** on raw pixels |

Main metric: **macro F1-score**, which weights every sign class equally. Accuracy, macro precision and macro recall are also reported.
Tuning uses `GridSearchCV` with a fixed validation split (`PredefinedSplit`) so augmented copies of the same photo never appear in both training and validation.

---

## 6. Results
After training, the results are in:
* `reports/model_comparison.csv`: validation scores of all 6 ML models
* `reports/final_models_test_results.csv`: tuned ML model vs. CNN on the test set
* `reports/classification_report.csv`: per-class precision / recall / F1
* `reports/figures/`: confusion matrix, CNN learning curves, misclassified examples
* `models/model_metadata.json`: the selected final model and its test metrics

Sections 14–16 of the notebook contain the full **model comparison report**, **challenges faced** and **conclusion**.

---

## 7. Challenges faced
| Challenge | Solution |
|---|---|
| Different image sizes / formats | RGB conversion + resize to 32×32 |
| Strong lighting variation | CLAHE on the luminance channel |
| Class imbalance | Stratified split, minority augmentation, macro-F1 metric |
| Wrong labels from flipping | No horizontal flips |
| Data leakage (duplicates, augmented copies in CV) | Deduplication + `PredefinedSplit` validation |
| ~2,000 correlated features | StandardScaler + PCA (95 % variance) |
| Similar signs (e.g. speed limits) | HOG for inner shapes/digits; CNN for fine detail |
| CNN over-fitting | Dropout, BatchNorm, augmentation, early stopping |

## 8. Future scope
Transfer learning (MobileNetV2 / EfficientNet) · YOLO detection for full road scenes and video · TensorFlow Lite for on-device real-time use.

---
© Keshav Waghmode, Sandip University, Nashik. Project brief and dataset © DataMites™ Solutions Pvt Ltd.
