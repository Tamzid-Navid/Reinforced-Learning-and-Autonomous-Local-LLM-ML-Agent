"""
demo_tools.py - runs each Task 2.2 tool directly (no LLM) and pretty-prints the result.

    python demo_tools.py tuning | pca | sfs | deep | all
"""
import json
import sys
import warnings

import ml_tools as t

warnings.filterwarnings("ignore")


def show(title, fn, *args, **kw):
    print(f"\n>>> {title}")
    print(f"    call: {fn.__name__}({', '.join([repr(a) for a in args] + [f'{k}={v!r}' for k, v in kw.items()])})")
    print(json.dumps(json.loads(fn(*args, **kw)), indent=2))


DEMOS = {
    "tuning": [("GridSearchCV - SVC on wine", t.tune_hyperparameters, ("wine", "svc", "grid"), {}),
               ("RandomizedSearchCV - SVC on breast_cancer", t.tune_hyperparameters,
                ("breast_cancer", "svc", "random"), {"n_iter": 30}),
               ("GridSearchCV - Decision Tree on iris", t.tune_hyperparameters,
                ("iris", "decision_tree", "grid"), {})],
    "pca": [("PCA - wine reduced to 5 components", t.reduce_features, ("wine", "pca", 5), {}),
            ("PCA - breast_cancer reduced to 2 components", t.reduce_features,
             ("breast_cancer", "pca", 2), {"classifier": "svc"})],
    "sfs": [("Sequential Feature Selection - iris, 2 features (forward)", t.reduce_features,
             ("iris", "sfs", 2), {}),
            ("Sequential Feature Selection - wine, 4 features (forward, kNN)", t.reduce_features,
             ("wine", "sfs", 4), {"classifier": "knn"})],
    "deep": [("Deep PyTorch - breast_cancer, StepLR", t.train_deep_pytorch, ("breast_cancer",), {}),
             ("Deep PyTorch - wine, [128, 64], cosine schedule", t.train_deep_pytorch, ("wine",),
              {"hidden_dims": [128, 64], "dropout": 0.2, "lr": 0.01, "scheduler": "cosine"}),
             ("Deep PyTorch - iris, ReduceLROnPlateau", t.train_deep_pytorch, ("iris",),
              {"scheduler": "plateau", "lr": 0.005})],
}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for key, items in DEMOS.items():
        if "all" in which or key in which:
            for title, fn, args, kw in items:
                show(title, fn, *args, **kw)
