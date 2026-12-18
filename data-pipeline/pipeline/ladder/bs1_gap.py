"""BS-1 feature gap: how far the penultimate features of generated crops lie from those of real training-side crops.

For every fold, seed and pretraining arm the same feature map Phi (the network of that arm, eval mode, no augmentation)
is applied to one fixed sample of real crops and to a sample of each analogue set (calibrated and uncalibrated), and the
mean gap and the covariance (Bures) gap between the Gaussian surrogates are written to `gap-<fold>-s<seed>.json`. The
manuscript's conjecture (calibrated crops lie closer to real ones in feature space) and its bound
d_B^2 <= ||Sigma_s - Sigma_t||_F^2 / (4 lambda_min) are read from these files by `bs1.analyse` (key `feature_gap`).

    python -m pipeline.ladder.bs1 gap --folds 0 --seeds 0 1 2 --procs 8
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np

from pipeline.ladder import bs1
from pipeline.ladder import metrics as M
from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import load as load_cache

SAMPLE_PER_CLASS = 300
SETS = ("cal", "uncal")
TINY = 1e-12                  # a smallest eigenvalue at or below this gives no bound
STAT_KEYS = ("w2", "mean_gap", "bures", "coral")


def sample_seed(fold: int, seed: int) -> int:
    return 1000 * fold + seed


# ------------------------------------------------------------------------------------------------ statistics

def _sqrtm(a: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((a + a.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def bures_squared(sg: np.ndarray, sr: np.ndarray) -> float:
    """tr Sg + tr Sr - 2 tr (Sg^1/2 Sr Sg^1/2)^1/2, symmetric roots by eigendecomposition, negative eigenvalues clipped
    to 0 and the result clipped at 0."""
    h = _sqrtm(sg)
    m = h @ sr @ h
    root = np.sqrt(np.clip(np.linalg.eigvalsh((m + m.T) / 2), 0.0, None)).sum()
    return max(0.0, float(np.trace(sg) + np.trace(sr) - 2.0 * root))


def effective_rank(eig: np.ndarray) -> float | None:
    """exp of the Shannon entropy of the normalised non-negative eigenvalues."""
    e = np.clip(eig, 0.0, None)
    tot = e.sum()
    if tot <= 0:
        return None
    p = e[e > 0] / tot
    return float(np.exp(-(p * np.log(p)).sum()))


def gaussian_stats(g: np.ndarray, r: np.ndarray) -> dict | None:
    """The gap between a generated feature set `g` and a real one `r` (rows are crops), both float64. None when either has
    fewer than 2 rows (no covariance)."""
    if len(g) < 2 or len(r) < 2:
        return None
    g, r = np.asarray(g, dtype=np.float64), np.asarray(r, dtype=np.float64)
    d = g.shape[1]
    mg, mr = g.mean(0), r.mean(0)
    sg, sr = np.cov(g, rowvar=False, ddof=1), np.cov(r, rowvar=False, ddof=1)
    sg, sr = np.atleast_2d(sg), np.atleast_2d(sr)
    mean_gap = float(((mg - mr) ** 2).sum())
    bures = bures_squared(sg, sr)
    frob = float(((sg - sr) ** 2).sum())
    eg, er = np.linalg.eigvalsh((sg + sg.T) / 2), np.linalg.eigvalsh((sr + sr.T) / 2)
    lam = float(min(eg[0], er[0]))
    bound = frob / (4.0 * lam) if lam > TINY else None
    # a tolerance for rounding: identical covariances give bures of 1e-16 against a bound of 0
    holds = None if bound is None else bool(bures <= bound * (1 + 1e-9) + 1e-12)
    return {"n_gen": int(len(g)), "n_real": int(len(r)), "w2": mean_gap + bures, "mean_gap": mean_gap, "bures": bures,
            "coral": frob / (4.0 * d * d), "lambda_min_gen": float(eg[0]), "lambda_min_real": float(er[0]),
            "effective_rank_gen": effective_rank(eg), "effective_rank_real": effective_rank(er), "bound": bound,
            "bound_holds": holds}


def set_stats(fg: np.ndarray, yg: np.ndarray, fr: np.ndarray, yr: np.ndarray, classes: list[str]) -> dict:
    """Pooled and per-class statistics of one generated set against the real sample."""
    return {"pooled": gaussian_stats(fg, fr),
            "per_class": {c: gaussian_stats(fg[yg == k], fr[yr == k]) for k, c in enumerate(classes)}}


# ------------------------------------------------------------------------------------------------ the feature pass

def build_net(weights, n_classes: int):
    """The network of one arm on the GPU: ImageNet initialisation (weights None) or the pretrained state."""
    import torch

    from pipeline.ladder import models
    net = models.build(bs1.FAMILY, n_classes).cuda().to(memory_format=torch.channels_last)
    if weights is not None:
        net.load_state_dict(torch.load(weights, map_location="cuda"))
    return net


def features(net, x_u8: np.ndarray, batch: int = 128) -> np.ndarray:
    """Phi: the pooled penultimate feature (second output of `Net.forward`) of every crop, eval mode, no augmentation,
    input through `to_gpu`, bf16 autocast, returned as float64 on the CPU."""
    import torch

    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(x_u8), batch):
            _, f = net(T.to_gpu(torch.from_numpy(np.ascontiguousarray(x_u8[s:s + batch]))))
            out.append(f.float().cpu().numpy().astype(np.float64))
    return np.concatenate(out)


def release(net) -> None:
    del net
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


# ------------------------------------------------------------------------------------------------ the measurement

def real_source(fold: int):
    """The real crops, the role of each for this fold's split, their labels and the class names."""
    training, _, _ = T.roots()
    x, members = load_cache(training, bs1.VARIANT)
    lay = S.layout(members, bs1.VARIANT)
    return x, S.roles(lay, f"block-{fold}"), lay.label, list(lay.classes)


def draw(rng: np.random.Generator, labels: np.ndarray, pool: np.ndarray, n_classes: int, cap: int) -> np.ndarray:
    """Per class, min(cap, available) crops of `pool` (indices into `labels`), classes in order, each class sorted."""
    out = []
    for c in range(n_classes):
        idx = pool[labels[pool] == c]
        out.append(np.sort(rng.choice(idx, size=min(cap, len(idx)), replace=False)) if len(idx) else idx)
    return np.concatenate(out).astype(np.int64)


def gap_path(fold: int, seed: int):
    return bs1.dirs()[1] / f"gap-{fold}-s{seed}.json"


def weights_path(arm: str, fold: int, seed: int):
    return bs1.dirs()[2] / f"pretrain-{arm}-{fold}-s{seed}.pt"


def current_shas(fold: int, seed: int) -> dict:
    """Per arm, the SHA-256 of its weights on disk: None for imagenet, "absent" for a pretrained arm without them."""
    out = {}
    for arm in bs1.ARMS:
        if arm == "imagenet":
            out[arm] = None
        else:
            w = weights_path(arm, fold, seed)
            out[arm] = bs1.sha256_file(w) if w.exists() else "absent"
    return out


def is_current(rec: dict, fold: int, seed: int) -> bool:
    """A gap file is reused when it is this fold and seed and every arm's recorded weights SHA-256 equals the file on
    disk (an arm whose weights were redone has a stale gap; an arm recorded absent stays current while absent)."""
    if rec.get("fold") != fold or rec.get("seed") != seed or rec.get("sample_per_class") != SAMPLE_PER_CLASS:
        return False
    now = current_shas(fold, seed)
    for arm, sha in now.items():
        got = rec.get("arms", {}).get(arm)
        if got is None:
            return False
        if (got.get("absent", False) != (sha == "absent")) or (sha != "absent" and got.get("weights_sha256") != sha):
            return False
    return True


def measure(fold: int, seed: int, procs: int) -> dict:
    """The gap file of one fold and seed: reused when current, else computed arm by arm and renamed into place."""
    p = gap_path(fold, seed)
    if p.exists() and is_current(json.loads(p.read_text(encoding="utf-8")), fold, seed):
        print(f"gap-{fold}-s{seed}: current", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    t0 = time.time()
    x_real, role, label, classes = real_source(fold)
    n_c = len(classes)
    rng = np.random.default_rng(sample_seed(fold, seed))
    real_idx = draw(rng, label, np.flatnonzero(role == S.TRAIN), n_c, SAMPLE_PER_CLASS)
    real_y = label[real_idx]
    gen_x, gen_y, gen_idx = {}, {}, {}
    for kind in SETS:
        x, y = bs1.render(kind, fold, classes, procs)
        gen_idx[kind] = draw(rng, y, np.arange(len(y)), n_c, SAMPLE_PER_CLASS)
        gen_x[kind], gen_y[kind] = x, y[gen_idx[kind]]
    real_sha = hashlib.sha256(real_idx.tobytes() + real_y.tobytes()).hexdigest()
    shas = current_shas(fold, seed)
    arms = {}
    for arm in bs1.ARMS:
        if shas[arm] == "absent":
            print(f"gap-{fold}-s{seed}: {arm} has no pretraining weights, skipped", flush=True)
            arms[arm] = {"absent": True}
            continue
        w = None if arm == "imagenet" else weights_path(arm, fold, seed)
        net = build_net(w, n_c)
        try:
            fr = features(net, x_real[real_idx])
            sets = {kind: set_stats(features(net, gen_x[kind][gen_idx[kind]]), gen_y[kind], fr, real_y, classes)
                    for kind in SETS}
        finally:
            release(net)
        # the real sample and the class order are the same for every arm of this fold and seed
        assert hashlib.sha256(real_idx.tobytes() + real_y.tobytes()).hexdigest() == real_sha
        arms[arm] = {"weights": None if w is None else w.name, "weights_sha256": shas[arm],
                     "feature_dim": int(fr.shape[1]), "real_sample_sha256": real_sha, "sets": sets}
    rec = {"schema": "corelog.bs1-gap/v0", "fold": fold, "seed": seed, "classes": classes,
           "sample_per_class": SAMPLE_PER_CLASS, "sample_seed": sample_seed(fold, seed),
           "n_real": {c: int((real_y == k).sum()) for k, c in enumerate(classes)},
           "n_gen": {kind: {c: int((gen_y[kind] == k).sum()) for k, c in enumerate(classes)} for kind in SETS},
           "arms": arms}
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    os.replace(tmp, p)
    print(f"gap-{fold}-s{seed}: {len(arms)} arms in {time.time() - t0:.0f} s", flush=True)
    return rec


# ------------------------------------------------------------------------------------------------ the summary

def _ci(values) -> dict:
    return M.mean_ci(values)


def summarise(folds: list[int], seeds: list[int]) -> dict | None:
    """The `feature_gap` key of the BS-1 record from the gap files of these folds and seeds, or None without any."""
    recs = []
    for f in folds:
        for s in seeds:
            p = gap_path(f, s)
            if p.exists():
                r = json.loads(p.read_text(encoding="utf-8"))
                if any(not a.get("absent") for a in r["arms"].values()):
                    recs.append(r)
    if not recs:
        return None
    classes = recs[0]["classes"]
    pooled: dict = {}      # arm -> set -> stat -> values
    per_class: dict = {}   # arm -> set -> class -> stat -> values
    diffs: dict = {}       # arm -> list of w2(cal) - w2(uncal) per (fold, seed, class)
    holds: list[bool] = []
    dims, n_real, n_gen = set(), [], []
    for r in recs:
        n_real += list(r["n_real"].values())
        n_gen += [n for d in r["n_gen"].values() for n in d.values()]
        for arm, a in r["arms"].items():
            if a.get("absent"):
                continue
            dims.add(a["feature_dim"])
            for kind, st in a["sets"].items():
                if st["pooled"]:
                    for k in STAT_KEYS:
                        pooled.setdefault(arm, {}).setdefault(kind, {}).setdefault(k, []).append(st["pooled"][k])
                    holds += [] if st["pooled"]["bound_holds"] is None else [st["pooled"]["bound_holds"]]
                for c, cs in st["per_class"].items():
                    if cs:
                        for k in STAT_KEYS:
                            per_class.setdefault(arm, {}).setdefault(kind, {}).setdefault(c, {}) \
                                .setdefault(k, []).append(cs[k])
                        holds += [] if cs["bound_holds"] is None else [cs["bound_holds"]]
            for c in r["classes"]:
                cal, un = a["sets"]["cal"]["per_class"].get(c), a["sets"]["uncal"]["per_class"].get(c)
                if cal and un:
                    diffs.setdefault(arm, []).append(cal["w2"] - un["w2"])
    per_arm = {arm: {kind: {"pooled": {k: _ci(v) for k, v in pooled[arm][kind].items()},
                            "per_class": {c: {k: _ci(v) for k, v in cs.items()}
                                          for c, cs in per_class.get(arm, {}).get(kind, {}).items()}}
                     for kind in pooled[arm]} for arm in pooled}
    closer = {arm: {"share": round(float(np.mean([d < 0 for d in d_])), 6), "n": len(d_), "w2_diff": _ci(d_)}
              for arm, d_ in diffs.items()}
    return {"per_arm": per_arm, "cal_closer_than_uncal": closer,
            "bound_holds_share": round(float(np.mean(holds)), 6) if holds else None, "bound_holds_n": len(holds),
            "folds": sorted({r["fold"] for r in recs}), "seeds": sorted({r["seed"] for r in recs}),
            "per_class_n": {"cap": SAMPLE_PER_CLASS, "min_real": int(min(n_real)), "min_gen": int(min(n_gen))},
            "feature_dim": int(sorted(dims)[0]), "classes": classes}
