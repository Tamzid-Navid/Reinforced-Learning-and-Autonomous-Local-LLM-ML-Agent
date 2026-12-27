"""
ml_tools.py - tool registry for the local-LLM ReAct ML agent
CSE 445 Assignment 3, Problem 2 | Khondker Tamzidur Rahman (2221969642)

Every tool takes plain JSON-friendly arguments and returns a JSON string, so
the LLM can read the result as an "Observation".

Baseline tools (Step 3.4 of the assignment):
    load_dataset_summary, train_sklearn_model, train_pytorch_mlp
Task 2.2 tools:
    tune_hyperparameters    GridSearchCV / RandomizedSearchCV for SVC and Decision Tree
    reduce_features         PCA or Sequential Feature Selection inside a Pipeline
    train_deep_pytorch      MLP with BatchNorm1d + Dropout + LR scheduler + early stopping
Task 2.3 tools:
    cross_validate_model    stratified k-fold CV with mean, std and 95% CI
    predict_sample          classify one raw feature vector (can raise a shape mismatch)

Tools RAISE exceptions on bad input (ValueError, RuntimeError, ...). The agent
controller catches them and turns them into self-healing observations.
"""

import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
torch.set_num_threads(1)   # tiny models: one thread avoids contention with the Ollama server
DATASETS = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}


# ------------------------------------------------------------------ helpers
def _load(dataset_name):
    name = str(dataset_name).lower().strip().replace(" ", "_").replace("-", "_")
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid options: {list(DATASETS)}")
    return name, DATASETS[name]()


def _split(data, test_size=0.2):
    test_size = float(test_size)
    if not 0.05 <= test_size <= 0.5:
        raise ValueError(f"test_size must be between 0.05 and 0.5, got {test_size}")
    return train_test_split(data.data, data.target, test_size=test_size,
                            random_state=SEED, stratify=data.target)


def _make_model(model_type):
    """Scaled pipelines so distance/margin based models are treated fairly."""
    m = str(model_type).lower().strip().replace(" ", "_").replace("-", "_")
    aliases = {"svm": "svc", "kernel_svm": "svc", "dt": "decision_tree", "tree": "decision_tree",
               "rf": "random_forest", "logreg": "logistic_regression", "lr": "logistic_regression"}
    m = aliases.get(m, m)
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "logistic_regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "svc": Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf", random_state=SEED))]),
        "knn": Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))]),
    }
    if m not in models:
        raise ValueError(f"Unsupported model_type '{model_type}'. Valid options: {list(models)}")
    return m, models[m]


def _r(x, n=4):
    return round(float(x), n)


# ------------------------------------------------------------------ baseline tools
def load_dataset_summary(dataset_name: str) -> str:
    """Loads a benchmark dataset and returns summary statistics."""
    name, data = _load(dataset_name)
    df = pd.DataFrame(data.data, columns=data.feature_names)
    counts = np.bincount(data.target)
    return json.dumps({
        "dataset": name,
        "n_samples": int(df.shape[0]),
        "n_features": len(data.feature_names),
        # long lists are shortened so the small LLM's context stays readable
        "feature_names": (list(data.feature_names) if len(data.feature_names) <= 13 else
                          list(data.feature_names[:6]) + [f"... {len(data.feature_names) - 6} more"]),
        "classes": [str(c) for c in data.target_names],
        "class_counts": [int(c) for c in counts],
        "imbalance_ratio": _r(counts.max() / counts.min(), 2),
        "missing_values": int(df.isnull().sum().sum()),
        "largest_feature_scale": _r(df.std().max(), 2),
        "smallest_feature_scale": _r(df.std().min(), 4),
    })


def train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> str:
    """Trains decision_tree / logistic_regression / random_forest / svc / knn."""
    name, data = _load(dataset_name)
    X_tr, X_te, y_tr, y_te = _split(data, test_size)
    m, clf = _make_model(model_type)
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))
    cv = cross_val_score(clf, data.data, data.target,
                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    return json.dumps({"model": m, "dataset": name, "test_accuracy": _r(acc),
                       "cv_mean_accuracy": _r(cv.mean()), "cv_std": _r(cv.std())})


def train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50,
                      lr: float = 0.01) -> str:
    """Baseline one-hidden-layer PyTorch MLP (full-batch Adam)."""
    torch.manual_seed(SEED)
    name, data = _load(dataset_name)
    X_tr, X_te, y_tr, y_te = _split(data)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-7
    X_t = torch.tensor((X_tr - mean) / std, dtype=torch.float32)
    X_v = torch.tensor((X_te - mean) / std, dtype=torch.float32)
    y_t, y_v = torch.tensor(y_tr), torch.tensor(y_te)
    model = nn.Sequential(nn.Linear(X_t.shape[1], int(hidden_dim)), nn.ReLU(),
                          nn.Linear(int(hidden_dim), len(np.unique(data.target))))
    loss_fn, opt = nn.CrossEntropyLoss(), optim.Adam(model.parameters(), lr=float(lr))
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (model(X_v).argmax(1) == y_v).float().mean().item()
    return json.dumps({"framework": "PyTorch", "dataset": name, "hidden_dim": int(hidden_dim),
                       "epochs": int(epochs), "final_loss": _r(loss.item()),
                       "test_accuracy": _r(acc)})


# ------------------------------------------------------------------ Task 2.2 (1)
def tune_hyperparameters(dataset_name: str, model_type: str = "svc", search: str = "grid",
                         cv: int = 5, n_iter: int = 20) -> str:
    """Hyper-parameter search for an RBF/linear SVC or a Decision Tree.

    search = "grid"   -> GridSearchCV (tries every combination)
    search = "random" -> RandomizedSearchCV (n_iter samples from distributions)
    The search runs on the training split only; the test split is touched once.
    """
    name, data = _load(dataset_name)
    m = str(model_type).lower().strip().replace("-", "_")
    m = {"svm": "svc", "kernel_svm": "svc", "dt": "decision_tree", "tree": "decision_tree"}.get(m, m)
    search = str(search).lower().strip()
    cv = int(cv)
    if cv < 2:
        raise ValueError(f"cv must be >= 2 folds, got {cv}")
    if search not in ("grid", "random"):
        raise ValueError(f"search must be 'grid' or 'random', got '{search}'")

    if m == "svc":
        est = Pipeline([("scale", StandardScaler()), ("clf", SVC(random_state=SEED))])
        grid = {"clf__C": [0.1, 1, 10, 100], "clf__kernel": ["linear", "rbf"],
                "clf__gamma": ["scale", 0.01, 0.1, 1]}
        dist = {"clf__C": stats.loguniform(1e-2, 1e3), "clf__kernel": ["linear", "rbf"],
                "clf__gamma": stats.loguniform(1e-4, 1e1)}
    elif m == "decision_tree":
        est = DecisionTreeClassifier(random_state=SEED)
        grid = {"criterion": ["gini", "entropy"], "max_depth": [2, 3, 4, 5, None],
                "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4]}
        dist = {"criterion": ["gini", "entropy"], "max_depth": stats.randint(2, 12),
                "min_samples_split": stats.randint(2, 20), "min_samples_leaf": stats.randint(1, 10)}
    else:
        raise ValueError(f"tune_hyperparameters supports model_type 'svc' or 'decision_tree', "
                         f"got '{model_type}'")

    X_tr, X_te, y_tr, y_te = _split(data)
    folds = StratifiedKFold(cv, shuffle=True, random_state=SEED)
    if search == "grid":
        searcher = GridSearchCV(est, grid, cv=folds, scoring="accuracy", n_jobs=-1)
    else:
        searcher = RandomizedSearchCV(est, dist, n_iter=int(n_iter), cv=folds, scoring="accuracy",
                                      random_state=SEED, n_jobs=-1)
    searcher.fit(X_tr, y_tr)
    best = {k.replace("clf__", ""): (_r(v) if isinstance(v, float) else v)
            for k, v in searcher.best_params_.items()}
    res = searcher.cv_results_
    i = searcher.best_index_
    return json.dumps({
        "dataset": name, "model": m, "search": "GridSearchCV" if search == "grid" else "RandomizedSearchCV",
        "candidates_evaluated": int(len(res["params"])), "cv_folds": cv,
        "best_params": best,
        "best_cv_accuracy": _r(searcher.best_score_), "best_cv_std": _r(res["std_test_score"][i]),
        "held_out_test_accuracy": _r(searcher.score(X_te, y_te)),
    })


# ------------------------------------------------------------------ Task 2.2 (2)
def reduce_features(dataset_name: str, method: str = "pca", n_components: int = 2,
                    classifier: str = "logistic_regression", direction: str = "forward") -> str:
    """Dimensionality reduction / feature selection, evaluated with 5-fold CV.

    method = "pca": StandardScaler -> PCA(n_components) -> classifier
    method = "sfs": StandardScaler -> SequentialFeatureSelector(n_components) -> classifier
    The score with ALL features is returned too, so the trade-off is visible.
    """
    name, data = _load(dataset_name)
    method = str(method).lower().strip()
    k = int(n_components)
    p = data.data.shape[1]
    if not 1 <= k < p:
        raise ValueError(f"n_components must be between 1 and {p - 1} for '{name}' "
                         f"({p} features), got {k}")
    if direction not in ("forward", "backward"):
        raise ValueError("direction must be 'forward' or 'backward'")
    c, base = _make_model(classifier)
    clf = base.steps[-1][1] if isinstance(base, Pipeline) else base
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)

    full = Pipeline([("scale", StandardScaler()), ("clf", clf)])
    full_cv = cross_val_score(full, data.data, data.target, cv=folds)

    out = {"dataset": name, "method": method, "classifier": c, "original_features": p,
           "kept_dimensions": k}
    if method == "pca":
        pipe = Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=k, random_state=SEED)),
                         ("clf", clf)])
        pca = PCA().fit(StandardScaler().fit_transform(data.data))
        ratio = pca.explained_variance_ratio_
        out["explained_variance_ratio"] = [_r(v) for v in ratio[:k]]
        out["cumulative_variance_kept"] = _r(ratio[:k].sum())
        out["components_for_95pct_variance"] = int(np.searchsorted(np.cumsum(ratio), 0.95) + 1)
    elif method in ("sfs", "sequential", "sequential_feature_selection"):
        out["method"] = "sfs"
        sfs = SequentialFeatureSelector(clf, n_features_to_select=k, direction=direction,
                                        cv=folds, n_jobs=-1)
        pipe = Pipeline([("scale", StandardScaler()), ("sfs", sfs), ("clf", clf)])
        sel = Pipeline([("scale", StandardScaler()), ("sfs", sfs)]).fit(data.data, data.target)
        mask = sel.named_steps["sfs"].get_support()
        out["direction"] = direction
        out["selected_features"] = [f for f, keep in zip(data.feature_names, mask) if keep]
    else:
        raise ValueError(f"method must be 'pca' or 'sfs', got '{method}'")

    red_cv = cross_val_score(pipe, data.data, data.target, cv=folds)
    out.update({"cv_accuracy_reduced": _r(red_cv.mean()), "cv_std_reduced": _r(red_cv.std()),
                "cv_accuracy_all_features": _r(full_cv.mean()), "cv_std_all_features": _r(full_cv.std()),
                "accuracy_change": _r(red_cv.mean() - full_cv.mean())})
    return json.dumps(out)


# ------------------------------------------------------------------ Task 2.2 (3)
class DeepClassifier(nn.Module):
    """Configurable MLP: [Linear -> BatchNorm1d -> ReLU -> Dropout] x L -> Linear."""

    def __init__(self, in_dim, hidden_dims, n_classes, dropout, batchnorm=True):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h)] + ([nn.BatchNorm1d(h)] if batchnorm else [])
            layers += [nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _parse_hidden(hidden_dims):
    if isinstance(hidden_dims, str):
        hidden_dims = [h for h in hidden_dims.replace("[", "").replace("]", "").split(",") if h.strip()]
    if isinstance(hidden_dims, (int, float)):
        hidden_dims = [hidden_dims]
    try:
        dims = [int(h) for h in hidden_dims]
    except (TypeError, ValueError):
        raise ValueError(f"hidden_dims must be a list of positive integers, got {hidden_dims!r}")
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"hidden_dims must be a list of positive integers, got {hidden_dims!r}")
    return dims


def train_deep_pytorch(dataset_name: str, hidden_dims=(64, 32), dropout: float = 0.3,
                       lr: float = 0.001, epochs: int = 100, batch_size: int = 32,
                       scheduler: str = "step", weight_decay: float = 1e-4,
                       optimizer: str = "adam", batchnorm: bool = True,
                       input_dim: int = None) -> str:
    """Regularised deep classifier.

    * BatchNorm1d after every hidden Linear layer, Dropout after every ReLU
    * optimizer "adam" (default) or "sgd" (momentum 0.9), both with L2 weight decay
    * LR scheduler: "step" (StepLR), "cosine" (CosineAnnealingLR) or "plateau" (ReduceLROnPlateau)
    * 80/20 train/test split, then 20% of train held out for validation + early stopping
    Raises FloatingPointError when the loss becomes NaN/inf (e.g. learning rate far too high).
    `input_dim` is optional; a wrong value produces a real PyTorch shape mismatch.
    """
    torch.manual_seed(SEED)
    name, data = _load(dataset_name)
    dims = _parse_hidden(hidden_dims)
    dropout, lr, epochs, batch_size = float(dropout), float(lr), int(epochs), int(batch_size)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")
    if lr <= 0:
        raise ValueError(f"learning rate lr must be > 0, got {lr}")
    if not 1 <= epochs <= 1000:
        raise ValueError(f"epochs must be in 1..1000, got {epochs}")
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2 (BatchNorm1d needs at least 2 samples)")
    scheduler = str(scheduler).lower().strip()
    if scheduler not in ("step", "cosine", "plateau"):
        raise ValueError(f"scheduler must be 'step', 'cosine' or 'plateau', got '{scheduler}'")

    X_tr, X_te, y_tr, y_te = _split(data)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.2, random_state=SEED,
                                              stratify=y_tr)
    sc = StandardScaler().fit(X_tr)
    T = lambda a: torch.tensor(sc.transform(a), dtype=torch.float32)  # noqa: E731
    X_tr, X_va, X_te = T(X_tr), T(X_va), T(X_te)
    y_tr, y_va, y_te = torch.tensor(y_tr), torch.tensor(y_va), torch.tensor(y_te)

    in_dim = int(input_dim) if input_dim not in (None, "", "null") else X_tr.shape[1]
    if isinstance(batchnorm, str):
        batchnorm = batchnorm.strip().lower() in ("true", "1", "yes")
    model = DeepClassifier(in_dim, dims, len(data.target_names), dropout, bool(batchnorm))
    optimizer = str(optimizer).lower().strip()
    if optimizer == "adam":
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=float(weight_decay))
    elif optimizer == "sgd":
        opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=float(weight_decay))
    else:
        raise ValueError(f"optimizer must be 'adam' or 'sgd', got '{optimizer}'")
    if scheduler == "step":
        sched = optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 3), gamma=0.1)
    elif scheduler == "cosine":
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    else:
        sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_state, best_epoch, patience, bad = math.inf, None, 0, 20, 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:          # BatchNorm cannot normalise a single sample
                continue
            opt.zero_grad()
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"NaN/inf training loss at epoch {ep} (lr={lr}). The learning rate is too "
                    f"high and the weights diverged.")
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va), y_va).item()
        if not math.isfinite(val_loss):
            raise FloatingPointError(f"NaN/inf validation loss at epoch {ep} (lr={lr}).")
        sched.step(val_loss) if scheduler == "plateau" else sched.step()
        if val_loss < best_val - 1e-4:
            best_val, best_epoch, bad = val_loss, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_acc = (model(X_va).argmax(1) == y_va).float().mean().item()
        test_acc = (model(X_te).argmax(1) == y_te).float().mean().item()
    return json.dumps({
        "framework": "PyTorch", "dataset": name, "architecture": f"{in_dim}-" +
        "-".join(map(str, dims)) + f"-{len(data.target_names)}", "batchnorm": bool(batchnorm),
        "dropout": dropout, "optimizer": optimizer, "lr": lr, "weight_decay": float(weight_decay),
        "scheduler": scheduler, "epochs_run": ep, "best_epoch": best_epoch,
        "best_val_loss": _r(best_val), "val_accuracy": _r(val_acc), "test_accuracy": _r(test_acc),
        "final_lr": _r(opt.param_groups[0]["lr"], 6),
    })


# ------------------------------------------------------------------ Task 2.3 tools
def cross_validate_model(dataset_name: str, model_type: str, cv: int = 5) -> str:
    """Stratified k-fold CV (same folds for every model -> paired comparison)."""
    name, data = _load(dataset_name)
    m, clf = _make_model(model_type)
    cv = int(cv)
    if not 2 <= cv <= 20:
        raise ValueError(f"cv must be between 2 and 20, got {cv}")
    s = cross_val_score(clf, data.data, data.target,
                        cv=StratifiedKFold(cv, shuffle=True, random_state=SEED))
    half = stats.t.ppf(0.975, cv - 1) * s.std(ddof=1) / math.sqrt(cv)
    return json.dumps({"dataset": name, "model": m, "cv_folds": cv,
                       "fold_scores": [_r(v) for v in s], "mean_accuracy": _r(s.mean()),
                       "std": _r(s.std(ddof=1)), "ci95": [_r(s.mean() - half), _r(min(1, s.mean() + half))]})


def predict_sample(dataset_name: str, model_type: str = "random_forest", sample=None) -> str:
    """Fit on the full dataset and classify one raw feature vector.
    Raises a shape-mismatch ValueError if len(sample) != n_features."""
    name, data = _load(dataset_name)
    m, clf = _make_model(model_type)
    if sample is None:
        raise ValueError("sample is required: a list of raw feature values")
    if isinstance(sample, str):
        sample = [float(v) for v in sample.strip("[]").split(",") if v.strip()]
    x = np.asarray(sample, dtype=float).reshape(1, -1)
    clf.fit(data.data, data.target)
    pred = clf.predict(x)[0]  # sklearn raises "X has N features, but ... expecting M features"
    proba = clf.predict_proba(x)[0] if hasattr(clf, "predict_proba") else None
    return json.dumps({"dataset": name, "model": m, "predicted_class": str(data.target_names[pred]),
                       "class_probabilities": None if proba is None else
                       {str(c): _r(p) for c, p in zip(data.target_names, proba)}})


AVAILABLE_TOOLS = {
    "load_dataset_summary": load_dataset_summary,
    "train_sklearn_model": train_sklearn_model,
    "train_pytorch_mlp": train_pytorch_mlp,
    "tune_hyperparameters": tune_hyperparameters,
    "reduce_features": reduce_features,
    "train_deep_pytorch": train_deep_pytorch,
    "cross_validate_model": cross_validate_model,
    "predict_sample": predict_sample,
}
