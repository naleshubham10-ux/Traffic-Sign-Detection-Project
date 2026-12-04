"""
Candidate machine-learning models and hyper-parameter grids.

Each model is a pipeline that works on the hand-crafted feature matrix:
    StandardScaler -> PCA (95 % variance) -> classifier

Why scaling + PCA?
* HOG, colour-histogram and thumbnail features live on different scales;
  StandardScaler puts them on one scale so distance/margin based models
  (SVM, KNN, Logistic Regression, MLP) are not dominated by one group.
* ~2,000 raw features are highly correlated. PCA compresses them to the few
  hundred directions that hold 95 % of the variance -> faster training and
  less over-fitting.
Tree models (Random Forest / Extra Trees) do not need scaling, but keeping one
common pipeline makes the comparison fair.
"""
from __future__ import annotations

import warnings

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

RS = config.RANDOM_STATE
# SVC(probability=True) is deprecated in scikit-learn >= 1.9 but still works; silence the notice.
warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)


def _pipe(clf, pca=True):
    steps = [("scaler", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=config.PCA_VARIANCE, random_state=RS)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def get_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": _pipe(LogisticRegression(max_iter=3000, C=1.0)),
        "K-Nearest Neighbors": _pipe(KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "SVM (RBF kernel)": _pipe(SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=RS)),
        "Random Forest": _pipe(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RS)),
        "Extra Trees": _pipe(ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=RS)),
        "MLP Neural Network": _pipe(MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                  early_stopping=True, max_iter=300, random_state=RS)),
    }


PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.1, 1, 10]},
    "K-Nearest Neighbors": {"clf__n_neighbors": [3, 5, 7, 9], "clf__weights": ["uniform", "distance"]},
    "SVM (RBF kernel)": {"clf__C": [1, 10, 50], "clf__gamma": ["scale", 0.001, 0.0005]},
    "Random Forest": {"clf__n_estimators": [300, 500], "clf__max_depth": [None, 30],
                      "clf__max_features": ["sqrt", 0.1]},
    "Extra Trees": {"clf__n_estimators": [300, 500], "clf__max_features": ["sqrt", 0.1]},
    "MLP Neural Network": {"clf__hidden_layer_sizes": [(256,), (256, 128), (512, 256)],
                           "clf__alpha": [1e-4, 1e-3]},
}
