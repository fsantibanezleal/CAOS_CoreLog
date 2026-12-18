"""The ladder's metrics and statistics (DL-006, DL-008 and the SDD's Statistics paragraph). numpy only.

Per run: accuracy, macro-F1, per-class recall, the confusion matrix, the expected calibration error over 15 equal-width
confidence bins (Guo et al. 2017, doi:10.48550/arXiv.1706.04599) before and after a temperature fitted on the
validation block by minimising its negative log-likelihood. Across runs: the mean with a 95 percent Student-t interval.
Between two methods: a paired bootstrap over test images. Out-of-distribution scores: AUROC, AUPR (the novel images
are the positive class) and the false-positive rate at 95 percent true-positive rate.
"""
from __future__ import annotations

import numpy as np

ECE_BINS = 15

# Student-t 0.975 quantiles for 1..40 degrees of freedom (Abramowitz and Stegun table 26.10), then the normal value.
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
         2.040, 2.037, 2.035, 2.032, 2.030, 2.028, 2.026, 2.024, 2.023, 2.021]


def softmax(logits: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    tot = cm.sum(axis=1)
    return np.where(tot > 0, np.diag(cm) / np.maximum(tot, 1), np.nan)


def macro_f1(cm: np.ndarray) -> float:
    """Mean F1 over the classes present in the truth."""
    tp = np.diag(cm).astype(np.float64)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = cm.sum(axis=1) > 0
    return float(f1[present].mean())


def ece(probs: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(y)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def nll(logits: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(logits, t)
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-12)).mean())


T_BRACKET = (0.05, 20.0)


def at_bound(t: float, lo: float = T_BRACKET[0], hi: float = T_BRACKET[1], tol: float = 0.01) -> bool:
    """Whether a fitted temperature sits within `tol` (relative) of the search bracket: the minimum may lie outside it
    (review F18)."""
    return t <= lo * (1 + tol) or t >= hi * (1 - tol)


def fit_temperature(logits: np.ndarray, y: np.ndarray, lo: float = T_BRACKET[0], hi: float = T_BRACKET[1],
                    iters: int = 80) -> float:
    """The temperature that minimises the validation negative log-likelihood (golden-section search on log T; the NLL
    is convex in 1/T for fixed logits)."""
    y = np.asarray(y)
    a, b = np.log(lo), np.log(hi)
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(logits, y, np.exp(c)), nll(logits, y, np.exp(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(logits, y, np.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(logits, y, np.exp(d))
    return float(np.exp((a + b) / 2))


def evaluate(logits: np.ndarray, y: np.ndarray, n_classes: int, temperature: float) -> dict:
    """Every per-run metric of DL-006 for one test condition."""
    y = np.asarray(y)
    p = softmax(logits)
    pred = p.argmax(axis=1)
    cm = confusion(y, pred, n_classes)
    return {"n": int(len(y)), "accuracy": round(float((pred == y).mean()), 6), "macro_f1": round(macro_f1(cm), 6),
            "per_class_recall": [None if np.isnan(r) else round(float(r), 6) for r in per_class_recall(cm)],
            "confusion": cm.tolist(), "ece": round(ece(p, y), 6),
            "ece_temperature": round(ece(softmax(logits, temperature), y), 6)}


def t975(df: int) -> float:
    return _T975[df - 1] if 1 <= df <= len(_T975) else 1.960


def mean_ci(values) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    if len(v) == 1:
        return {"n": 1, "mean": round(float(v[0]), 6), "lo": None, "hi": None}
    half = t975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"n": int(len(v)), "mean": round(float(v.mean()), 6), "lo": round(float(v.mean() - half), 6),
            "hi": round(float(v.mean() + half), 6)}


def paired_bootstrap(correct_a: np.ndarray, correct_b: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """The difference in accuracy (a minus b) on the same test images, with a 95 percent percentile interval from `n`
    resamples of the images."""
    a, b = np.asarray(correct_a, dtype=np.float64), np.asarray(correct_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a paired bootstrap needs the same test images on both sides")
    rng = np.random.default_rng(seed)
    d = a - b
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"diff": round(float(d.mean()), 6), "lo": round(float(np.quantile(boots, 0.025)), 6),
            "hi": round(float(np.quantile(boots, 0.975)), 6), "resamples": n}


def paired_f1_bootstrap(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], n_classes: int, shared: bool,
                        n: int = 1000, seed: int = 0) -> dict:
    """Macro-F1 of predictions a minus predictions b, on the same test images, with a 95 percent percentile interval.

    `parts` holds (truth, a, b) per fold. With `shared` false the folds test different images: they are pooled and the
    images resampled. With `shared` true every fold tests the same images (the defect set): one resample of the images
    is applied to every fold and the macro-F1 is averaged over folds, so an image counts once, not once per fold."""
    def f1(y, p):
        cm = np.bincount(y * n_classes + p, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
        return macro_f1(cm)

    if shared:
        size = len(parts[0][0])
        if any(len(y) != size for y, _, _ in parts):
            raise ValueError("a shared test set must have the same images in every fold")

        def stat(i):
            return float(np.mean([f1(y[i], a[i]) - f1(y[i], b[i]) for y, a, b in parts]))
    else:
        y, a, b = (np.concatenate([p[k] for p in parts]) for k in range(3))
        size = len(y)

        def stat(i):
            return f1(y[i], a[i]) - f1(y[i], b[i])
    rng = np.random.default_rng(seed)
    point = stat(np.arange(size))
    boots = np.array([stat(rng.integers(0, size, size)) for _ in range(n)])
    return {"diff": round(point, 6), "lo": round(float(np.quantile(boots, 0.025)), 6),
            "hi": round(float(np.quantile(boots, 0.975)), 6), "resamples": n}


def auroc(score_in: np.ndarray, score_out: np.ndarray) -> float:
    """Probability that a novel image scores above a known one (ties count half): the Mann-Whitney statistic."""
    s = np.concatenate([score_in, score_out])
    r = _ranks(s)
    n_in, n_out = len(score_in), len(score_out)
    return float((r[n_in:].sum() - n_out * (n_out + 1) / 2) / (n_in * n_out))


def aupr(score_in: np.ndarray, score_out: np.ndarray) -> float:
    """Average precision with the novel images as positives, step-wise over the distinct scores: images that tie are
    admitted together, so the order of tied images cannot change the value (review F10)."""
    s = np.concatenate([score_in, score_out]).astype(np.float64)
    pos = np.concatenate([np.zeros(len(score_in)), np.ones(len(score_out))])
    n_pos = pos.sum()
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="stable")
    s, pos = s[order], pos[order]
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(pos)[ends]
    prec = tp / (ends + 1)
    gain = np.diff(np.r_[0.0, tp]) / n_pos
    return float((gain * prec).sum())


def fpr_at_tpr(score_in: np.ndarray, score_out: np.ndarray, tpr: float = 0.95) -> float:
    """Share of known images flagged at the threshold that flags `tpr` of the novel ones."""
    thr = np.quantile(score_out, 1 - tpr)
    return float((np.asarray(score_in) >= thr).mean())


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r
