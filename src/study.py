"""Folder-level classification and checks for collection-related shortcuts."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .audio import AUDIO

SEED = 2026
BOOT = 2000
PROCESS = ["irregular_count", "later_batch", "extended_header", "same_channels"]
MODEL_NAMES = ("constant", "process", "audio")


def prepare(g):
    if not g.group.is_unique or g.isna().any().any():
        raise ValueError("Expected one complete row per folder")
    if set(g.label) != {"Healthy", "COPD"} or set(g.batch) != {2022, 2023}:
        raise ValueError("Unexpected labels or timestamp batches")
    if not np.isfinite(g[AUDIO].to_numpy()).all():
        raise ValueError("Nonfinite acoustic input")
    return g.assign(y=(g.label == "COPD").astype(int),
                    irregular_count=(g.clips != 3).astype(int),
                    later_batch=(g.batch == 2023).astype(int),
                    extended_header=(g.header_bytes == 78).astype(int))


def designs(g, seed=SEED):
    """Use identical splits for all models. The restrictions are exploratory."""
    uniform = (g.batch == 2022) & (g.clips == 3) & (g.header_bytes == 44)
    for name, cohort in [("all", g), ("restricted", g.loc[uniform])]:
        ids = cohort.index.to_numpy()
        kfold = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(kfold.split(ids, cohort.y), start=1):
            yield name, fold, ids[tr], ids[te]
    yield "transfer", 1, g.index[g.batch == 2022], g.index[g.batch == 2023]


def model():
    return make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced", C=1.0, solver="lbfgs", max_iter=2000, tol=1e-8))


def predictions(g, seed=SEED):
    g = prepare(g.reset_index(drop=True))
    rows = []
    with threadpool_limits(limits=1):
        for design, fold, tr, te in designs(g, seed):
            train, test = g.loc[tr], g.loc[te]
            if set(train.group) & set(test.group):
                raise RuntimeError("Train/test folder overlap")
            out = test[["group", "y"]].copy()
            out["design"], out["fold"] = design, fold
            # A fixed score yields all Healthy and ties every pair for ranking.
            out["constant"] = 0.0
            for key, features in (("process", PROCESS), ("audio", AUDIO)):
                fitted = model().fit(train[features], train.y)
                out[key] = fitted.predict_proba(test[features])[:, 1]
            rows.append(out)
    held = pd.concat(rows, ignore_index=True)
    if held.duplicated(["design", "group"]).any():
        raise RuntimeError("A folder received multiple test scores")
    return held


def metrics(y, scores):
    tn, fp, fn, tp = confusion_matrix(y, scores >= .5, labels=[0, 1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(n=len(y), copd=int(y.sum()), prevalence=y.mean(),
                auc=roc_auc_score(y, scores), ap=average_precision_score(y, scores),
                sensitivity=sens, specificity=spec, balanced_accuracy=(sens + spec) / 2,
                tn=tn, fp=fp, fn=fn, tp=tp)


def bootstrap_auc(y, scores, draws=BOOT):
    """Stratified pairs bootstrap on fixed held-out scores, with midranks for ties.

    Shared resampling indices across models preserve pairing. This interval
    excludes training/split uncertainty and assumes folders are independent.
    """
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    sample = np.column_stack([rng.choice(idx, size=(draws, len(idx))) for idx in (pos, neg)])
    a, b = len(pos), len(neg)
    boot = {}
    for name, values in scores.items():
        ranks = rankdata(np.asarray(values)[sample], axis=1)
        boot[name] = (ranks[:, :a].sum(axis=1) - a * (a + 1) / 2) / (a * b)
    return boot


def summarize(held):
    pooled, folds, contrasts = [], [], []
    for design, test in held.groupby("design", sort=False):
        y = test.y.to_numpy()
        scores = {name: test[name].to_numpy() for name in MODEL_NAMES}
        boot = bootstrap_auc(y, scores)
        for name, values in scores.items():
            lo, hi = np.quantile(boot[name], [.025, .975])
            pooled.append(dict(design=design, model=name, **metrics(y, values),
                               auc_low=lo, auc_high=hi))
            for i, fold in test.groupby("fold"):
                folds.append(dict(design=design, fold=i, model=name,
                                  **metrics(fold.y, fold[name])))
        diff = boot["audio"] - boot["process"]
        lo, hi = np.quantile(diff, [.025, .975])
        contrasts.append(dict(design=design,
                              audio_minus_process=roc_auc_score(y, test.audio) -
                              roc_auc_score(y, test.process), low=lo, high=hi))
    return tuple(pd.DataFrame(x) for x in (pooled, folds, contrasts))


def inventory(g):
    x = prepare(g)
    return x.groupby(["batch", "label"]).agg(
        folders=("group", "size"), clips=("clips", "sum"),
        exactly_three=("clips", lambda a: int((a == 3).sum())),
        same_channels=("same_channels", "sum"),
        extended_header=("extended_header", "sum")).reset_index()


def stability(g, seeds=range(1, 21)):
    """Sensitivity to fold assignment. The fixed transfer split has no folds to vary."""
    rows = []
    for seed in seeds:
        held = predictions(g, seed)
        for design in ("all", "restricted"):
            subset = held[held.design == design]
            rows.append(dict(design=design, seed=seed,
                             audio=roc_auc_score(subset.y, subset.audio),
                             process=roc_auc_score(subset.y, subset.process)))
    return pd.DataFrame(rows)
