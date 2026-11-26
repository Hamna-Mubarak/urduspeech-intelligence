"""Speech Emotion Recognition experiments (Experiments 1-6).

All experiments share ONE fixed speaker-independent train/test split
(StratifiedGroupKFold, groups = speaker_group, stratified on subset x emotion)
so every model is evaluated on exactly the same test clips. Hyper-parameters
and encoder layers are selected with group-aware 3-fold CV inside the training
set only - the test set is touched once per final model.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from urduspeech.config import PROCESSED_DIR, SEED

# parallel workers for CV / tree models (each worker holds a copy of the data; keep low on 16 GB machines)
N_JOBS = int(os.environ.get("URDUSPEECH_JOBS", "4"))
from urduspeech.evaluation.metrics import classification_metrics
from urduspeech.features.acoustic import group_of
from urduspeech.taxonomy import EMOTION_CLASSES

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ------------------------------------------------------------------ data
@dataclass
class SERData:
    meta: pd.DataFrame          # one row per clip, includes split columns
    X_ac: pd.DataFrame          # acoustic features aligned with meta
    labels: list[str]


def load_ser_data() -> SERData:
    m = pd.read_csv(PROCESSED_DIR / "subset_manifest.csv")
    m = m[(m.purpose == "ser") & (m.download_ok == 1)]
    ac = pd.read_parquet(PROCESSED_DIR / "acoustic_features.parquet")
    if "_error" in ac:
        ac = ac[ac["_error"].isna()].drop(columns="_error")
    df = m.merge(ac, on="local_file", how="inner").reset_index(drop=True)
    feat_cols = [c for c in ac.columns if c != "local_file"]
    meta = _plain_strings(df.drop(columns=feat_cols))
    meta = meta.join(_plain_strings(make_splits(meta)))
    return SERData(meta=meta, X_ac=df[feat_cols].astype(float), labels=EMOTION_CLASSES)


def _plain_strings(df: pd.DataFrame) -> pd.DataFrame:
    """pandas>=3 stores strings as Arrow arrays, which sklearn cannot index;
    convert them to plain object columns."""
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = np.asarray(df[c].to_numpy(), dtype=object)
    return df


def make_splits(meta: pd.DataFrame, test_frac_folds: int = 5) -> pd.DataFrame:
    """Speaker-independent split + a random (speaker-overlapping) split of the
    same size, for the leakage comparison. Cached to disk for reproducibility."""
    path = PROCESSED_DIR / "splits.csv"
    if path.exists():
        s = pd.read_csv(path).set_index("local_file")
        if set(s.index) >= set(meta.local_file):
            return s.loc[meta.local_file].reset_index(drop=True)
    strat = meta.subset + "|" + meta.emotion_label
    sgkf = StratifiedGroupKFold(n_splits=test_frac_folds, shuffle=True, random_state=SEED)
    _, test_idx = next(sgkf.split(meta, strat, groups=meta.speaker_group))
    spk = np.array(["train"] * len(meta), dtype=object)
    spk[test_idx] = "test"
    _, rnd_test = train_test_split(np.arange(len(meta)), test_size=len(test_idx),
                                   stratify=strat, random_state=SEED)
    rnd = np.array(["train"] * len(meta), dtype=object)
    rnd[rnd_test] = "test"
    s = pd.DataFrame({"local_file": meta.local_file.values, "split_speaker": spk, "split_random": rnd})
    s.to_csv(path, index=False)
    return s.drop(columns="local_file")


def load_embeddings(key: str, meta: pd.DataFrame) -> np.ndarray:
    """(n_clips, n_layers, hidden) float32 aligned to meta.local_file."""
    arr = np.load(PROCESSED_DIR / f"emb_{key}.npy")
    idx = pd.read_csv(PROCESSED_DIR / f"emb_{key}_index.csv").local_file
    pos = pd.Series(np.arange(len(idx)), index=idx.values)
    return arr[pos.loc[meta.local_file].values].astype(np.float32)


# ------------------------------------------------------------------ models
def classical_models() -> dict[str, tuple[Pipeline, dict]]:
    pre = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    return {
        "Logistic Regression": (
            Pipeline(pre + [("clf", LogisticRegression(max_iter=4000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1.0]}),
        "SVM (RBF)": (
            Pipeline(pre + [("clf", SVC(kernel="rbf", class_weight="balanced"))]),
            {"clf__C": [1.0, 3.0, 10.0]}),
        "Random Forest": (
            Pipeline(pre + [("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                           min_samples_leaf=2, n_jobs=N_JOBS, random_state=SEED))]),
            {"clf__max_depth": [None, 20]}),
        "K-Nearest Neighbors": (
            Pipeline(pre + [("clf", KNeighborsClassifier(weights="distance"))]),
            {"clf__n_neighbors": [5, 15, 31]}),
        "Gaussian Naive Bayes": (Pipeline(pre + [("clf", GaussianNB())]), {}),
        "XGBoost": (None, {}),  # built separately (needs sample weights + int labels)
    }


def _xgb():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.5, tree_method="hist", n_jobs=N_JOBS, random_state=SEED,
                         eval_metric="mlogloss")


def _cv(groups):
    return StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)


def fit_model(name: str, X_tr, y_tr, g_tr):
    """Fit one classical model with group-CV hyper-parameter search on train."""
    if name == "XGBoost":
        return XGBClassifierBalanced().fit(X_tr, y_tr), {}
    base, grid = classical_models()[name]
    if not grid:
        return clone(base).fit(X_tr, y_tr), {}
    gs = GridSearchCV(base, grid, scoring="f1_macro", cv=_cv(g_tr), n_jobs=N_JOBS)
    gs.fit(X_tr, y_tr, groups=g_tr)
    return gs.best_estimator_, gs.best_params_


class XGBClassifierBalanced(ClassifierMixin, BaseEstimator):
    """sklearn-compatible XGBoost on string labels with balanced sample weights
    (median imputation inside; trees need no scaling). Clonable and picklable."""

    def fit(self, X, y):
        y = np.asarray(y)
        self.le_ = LabelEncoder().fit(y)          # classes_ sorted, contiguous codes for XGBoost
        self.classes_ = self.le_.classes_
        self.pipe_ = Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", _xgb())])
        self.pipe_.fit(X, self.le_.transform(y), clf__sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.pipe_.predict(X))

    def predict_proba(self, X):
        return self.pipe_.predict_proba(X)


def _split(data: SERData, split_col: str = "split_speaker"):
    tr = (data.meta[split_col] == "train").values
    return tr, ~tr


# ------------------------------------------------------------------ Experiment 1
def experiment1_classical(data: SERData, target: str = "emotion_label",
                          split_col: str = "split_speaker", models: list[str] | None = None):
    """All classical models on the full acoustic feature set."""
    tr, te = _split(data, split_col)
    y = data.meta[target].values
    g = data.meta.speaker_group.values
    labels = data.labels if target == "emotion_label" else sorted(set(y))
    results, fitted, preds = [], {}, {}
    for name in models or list(classical_models()):
        est, params = fit_model(name, data.X_ac.values[tr], y[tr], g[tr])
        p = est.predict(data.X_ac.values[te])
        met = classification_metrics(y[te], p, labels)
        results.append({"model": name, "features": "acoustic (all)", "best_params": json.dumps(params),
                        **{k: met[k] for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]},
                        "_metrics": met})
        fitted[name], preds[name] = est, p
        print(f"[E1] {name:24s} macro-F1={met['f1_macro']:.3f} acc={met['accuracy']:.3f} {params}")
    return pd.DataFrame(results), fitted, preds


# ------------------------------------------------------------------ Experiment 2
def experiment2_feature_sets(data: SERData, model_names=("Logistic Regression", "SVM (RBF)")):
    tr, te = _split(data)
    y, g = data.meta.emotion_label.values, data.meta.speaker_group.values
    groups = pd.Series({c: group_of(c) for c in data.X_ac.columns})
    sets = {gname: list(groups[groups == gname].index) for gname in ["mfcc", "mel", "spectral", "prosody", "chroma"]}
    sets["mfcc+prosody"] = sets["mfcc"] + sets["prosody"]
    sets["all - chroma"] = [c for c in data.X_ac.columns if groups[c] != "chroma"]
    sets["all"] = list(data.X_ac.columns)
    rows = []
    for sname, cols in sets.items():
        for mname in model_names:
            est, _ = fit_model(mname, data.X_ac[cols].values[tr], y[tr], g[tr])
            met = classification_metrics(y[te], est.predict(data.X_ac[cols].values[te]), data.labels)
            rows.append({"feature_set": sname, "n_features": len(cols), "model": mname,
                         "accuracy": met["accuracy"], "f1_macro": met["f1_macro"]})
            print(f"[E2] {sname:14s} ({len(cols):3d}) {mname:20s} macro-F1={met['f1_macro']:.3f}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Experiment 3
def _emb_head(kind: str):
    if kind == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=4000, class_weight="balanced"))]), {"clf__C": [0.001, 0.01, 0.1]}
    return Pipeline([("scale", StandardScaler()),
                     ("clf", MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2, early_stopping=True,
                                           max_iter=300, random_state=SEED))]), {"clf__alpha": [1e-2, 1e-1]}


def select_layer(E: np.ndarray, y, g, tr) -> tuple[int | str, pd.DataFrame]:
    """Group-CV macro-F1 of a fixed logistic-regression probe for every layer
    (and for the mean over layers) using TRAINING data only."""
    rows = []
    probe = Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))])
    cands = list(range(E.shape[1])) + ["mean"]
    for layer in cands:
        X = E[tr].mean(1) if layer == "mean" else E[tr, layer]
        s = cross_val_score(probe, X, y[tr], groups=g[tr], cv=_cv(g[tr]), scoring="f1_macro", n_jobs=3)
        rows.append({"layer": layer, "cv_f1_macro": s.mean(), "cv_f1_std": s.std()})
    df = pd.DataFrame(rows)
    return df.loc[df.cv_f1_macro.idxmax(), "layer"], df


def emb_matrix(E: np.ndarray, layer) -> np.ndarray:
    return E.mean(1) if layer == "mean" else E[:, int(layer)]


def experiment3_transformers(data: SERData, encoders: list[str], target: str = "emotion_label",
                             split_col: str = "split_speaker"):
    tr, te = _split(data, split_col)
    y, g = data.meta[target].values, data.meta.speaker_group.values
    labels = data.labels if target == "emotion_label" else sorted(set(y))
    results, layer_curves, fitted, preds = [], {}, {}, {}
    for key in encoders:
        E = load_embeddings(key, data.meta)
        layer, curve = select_layer(E, y, g, tr)
        layer_curves[key] = curve
        X = emb_matrix(E, layer)
        for head in ["logreg", "mlp"]:
            base, grid = _emb_head(head)
            gs = GridSearchCV(base, grid, scoring="f1_macro", cv=_cv(g[tr]), n_jobs=N_JOBS)
            gs.fit(X[tr], y[tr], groups=g[tr])
            p = gs.best_estimator_.predict(X[te])
            met = classification_metrics(y[te], p, labels)
            name = f"{key} + {head}"
            results.append({"model": name, "features": f"{key} layer {layer}", "best_params": json.dumps(gs.best_params_),
                            **{k: met[k] for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]},
                            "_metrics": met, "layer": layer, "encoder": key, "head": head})
            fitted[name], preds[name] = (gs.best_estimator_, layer), p
            print(f"[E3] {name:28s} layer={layer} macro-F1={met['f1_macro']:.3f} acc={met['accuracy']:.3f}")
    return pd.DataFrame(results), layer_curves, fitted, preds


# ------------------------------------------------------------------ Experiment 4
def per_subset_breakdown(meta_te: pd.DataFrame, preds: dict[str, np.ndarray], labels) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        for sub in ["US-Std", "US-CS", "US-EngPk"]:
            mask = (meta_te.subset == sub).values
            met = classification_metrics(meta_te.emotion_label.values[mask], p[mask], labels)
            rows.append({"model": name, "subset": sub, "n_test": int(mask.sum()),
                         "accuracy": met["accuracy"], "f1_macro": met["f1_macro"]})
    return pd.DataFrame(rows)


def experiment4_cross_subset(data: SERData, X: np.ndarray, make_model, label: str) -> pd.DataFrame:
    """Train on ONE subset's training clips, test on every subset's test clips.
    X is the feature matrix to use (acoustic or embeddings)."""
    tr, te = _split(data)
    y, sub = data.meta.emotion_label.values, data.meta.subset.values
    rows = []
    for train_sub in ["US-Std", "US-CS", "all"]:
        mtr = tr & ((sub == train_sub) if train_sub != "all" else True)
        model = make_model().fit(X[mtr], y[mtr])
        for test_sub in ["US-Std", "US-CS", "US-EngPk"]:
            mte = te & (sub == test_sub)
            met = classification_metrics(y[mte], model.predict(X[mte]), data.labels)
            rows.append({"features": label, "train_on": train_sub, "test_on": test_sub,
                         "n_train": int(mtr.sum()), "n_test": int(mte.sum()), "f1_macro": met["f1_macro"],
                         "accuracy": met["accuracy"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Experiment 6
def duration_breakdown(meta_te: pd.DataFrame, preds: dict[str, np.ndarray], labels) -> pd.DataFrame:
    bins = pd.cut(meta_te.duration_s, [0, 3, 6, 10.5], labels=["<3 s", "3-6 s", "6-10 s"])
    rows = []
    for name, p in preds.items():
        for b in bins.cat.categories:
            mask = (bins == b).values
            met = classification_metrics(meta_te.emotion_label.values[mask], p[mask], labels)
            rows.append({"model": name, "duration_bin": b, "n_test": int(mask.sum()),
                         "accuracy": met["accuracy"], "f1_macro": met["f1_macro"]})
    return pd.DataFrame(rows)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p_sig = np.mean(y ** 2) + 1e-12
    noise = rng.standard_normal(len(y)).astype(np.float32)
    noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (y + noise).astype(np.float32)
