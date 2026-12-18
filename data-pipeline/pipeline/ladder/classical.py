"""The ladder's methods without fine-tuning: L-1 (colour moments, GLCM and uniform LBP with an RBF SVM and a random
forest), L-2 (the shipped browser nearest-centroid colour and texture baseline) and the DINOv2 linear probe of L-5.

Features are computed once per variant (clean crops, the same crops under R-LIGHT, and the defect set) and cached in
``<data root>/corelog/ladder/features/``; every run then fits on its split's training side, chooses its hyperparameters
on that split's own validation block (seed 0 over the grid, ``select_cell``), and writes the same outputs and manifest as a fine-tuning
run (``train.py``), so the record reads every method alike. The "logits" are the decision values: the SVM's one-vs-rest
decision function, the forest's log class frequencies, the nearest-centroid's negative squared distances (exactly the
shipped classifier's softmax input), the logistic regression's decision function.

Usage (precompute venv):
    python -m pipeline.ladder.classical features --variants DCID-512-7 DCID-512-35
    python -m pipeline.ladder.classical runs --method svm_rbf
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline.ladder import light
from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import SIZE, cache_paths
from pipeline.ladder.cache import load as load_cache

L2_PATCH = 24      # frontend/src/cv/types.ts PATCH
METHODS = {
    "svm_rbf": {"ladder_id": "L-1", "name": "Colour, GLCM and LBP features with an RBF SVM", "features": "l1",
                "seeded": False},
    "random_forest": {"ladder_id": "L-1", "name": "Colour, GLCM and LBP features with a random forest",
                      "features": "l1", "seeded": True},
    "nearest_centroid": {"ladder_id": "L-2", "name": "The shipped nearest-centroid colour and texture baseline",
                         "features": "l2", "seeded": False},
    "dinov2_vits14_linear": {"ladder_id": "L-5", "name": "DINOv2 ViT-S/14 features with a linear probe",
                             "features": "dino", "seeded": False},
}
GRID = {"svm_rbf": [{"C": c, "gamma_scale": g} for c in (1.0, 10.0, 100.0) for g in (0.3, 1.0, 3.0)],
        "random_forest": [{"n_estimators": 500, "max_features": m} for m in ("sqrt", 0.3)],
        "nearest_centroid": [{}],
        "dinov2_vits14_linear": [{"C": c} for c in (0.1, 1.0, 10.0)]}
FEATURES = {
    "l1": "per crop at 224 px: mean, standard deviation and skewness of R, G, B and of H, S, V (18); GLCM of the grey "
          "image quantised to 32 levels at distances 1, 2 and 4, averaged over 0, 45, 90 and 135 degrees: contrast, "
          "dissimilarity, homogeneity, energy, correlation, ASM (18); uniform LBP histograms, P=8 R=1 and P=16 R=2 "
          "(10 + 18); 64 features, standardised on the training side",
    "l2": "frontend/src/cv/features.ts patchFeatures on the crop resized to 24 px (Pillow box filter): mean R, G, B, "
          "luma standard deviation, mean gradient magnitude, gradient anisotropy, mean luma, R minus B; standardised "
          "on the training side; class centroids are the training means",
    "dino": "DINOv2 ViT-S/14 (timm vit_small_patch14_dinov2.lvd142m, 224 px input) pooled feature, frozen, 384 "
            "values, standardised on the training side",
}


# ------------------------------------------------------------------------------------------------------ features

def l1_features(img: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2hsv
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    x = img.astype(np.float64) / 255.0
    out = []
    for plane in (x, rgb2hsv(x)):
        v = plane.reshape(-1, 3)
        m, s = v.mean(0), v.std(0)
        sk = ((v - m) ** 3).mean(0) / np.maximum(s, 1e-8) ** 3
        out += [m, s, sk]
    grey = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])
    q = np.minimum((grey * 32).astype(np.uint8), 31)
    glcm = graycomatrix(q, distances=[1, 2, 4], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                        symmetric=True, normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        out.append(graycoprops(glcm, prop).mean(axis=1))
    g8 = (grey * 255).astype(np.uint8)
    for p, r in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(g8, p, r, method="uniform")
        out.append(np.bincount(lbp.astype(np.int64).ravel(), minlength=p + 2)[:p + 2] / lbp.size)
    return np.concatenate([np.ravel(o) for o in out]).astype(np.float32)


def l2_features(img: np.ndarray) -> np.ndarray:
    """A line-for-line port of frontend/src/cv/features.ts patchFeatures on a 24 px patch in [0, 1]."""
    from PIL import Image
    p = np.asarray(Image.fromarray(img).resize((L2_PATCH, L2_PATCH), Image.BOX), dtype=np.float64) / 255.0
    mr, mg, mb = p[..., 0].mean(), p[..., 1].mean(), p[..., 2].mean()
    luma = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    lm = luma.mean()
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, :-1] = np.abs(luma[:, 1:] - luma[:, :-1])
    gy[:-1, :] = np.abs(luma[1:, :] - luma[:-1, :])
    n = luma.size
    aniso = (gy.sum() + 1e-6) / (gx.sum() + gy.sum() + 1e-6)
    return np.array([mr, mg, mb, np.sqrt(((luma - lm) ** 2).sum() / n), np.hypot(gx, gy).sum() / n, aniso, lm,
                     mr - mb], dtype=np.float32)


_ARR: np.ndarray | None = None


def _init(path: str, n: int) -> None:
    global _ARR
    _ARR = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 3))


def _both(i: int) -> tuple[np.ndarray, np.ndarray]:
    img = np.array(_ARR[i])
    return l1_features(img), l2_features(img)


def hand_features(training: Path, out: Path, variant: str, workers: int) -> None:
    """L-1 and L-2 features of the clean crops, of the crops under R-LIGHT (base variants) and of the defect set."""
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(variant, "clean"), (variant, "light"), (T.NOISE[variant], "defect")]
    for v, tag in jobs:
        dest = out / f"hand-{variant}-{tag}.npz"
        if dest.exists():
            continue
        arr_p = light.light_path(training, v) if tag == "light" else cache_paths(training, v)[0]
        _, members = load_cache(training, v)
        n = len(members)
        t0 = time.time()
        with Pool(workers, initializer=_init, initargs=(str(arr_p), n)) as pool:
            res = pool.map(_both, range(n), chunksize=64)
        np.savez(dest, l1=np.stack([r[0] for r in res]), l2=np.stack([r[1] for r in res]),
                 member=np.array(members))
        print(f"{variant} {tag}: {n} crops in {time.time() - t0:.0f} s", flush=True)


def dino_features(training: Path, out: Path, variant: str) -> None:
    """The frozen DINOv2 pooled feature of the clean crops, the crops under R-LIGHT and the defect set (GPU)."""
    import torch

    from pipeline.ladder import models
    dest = out / f"dino-{variant}.npz"
    if dest.exists():
        return
    bb, _ = models.frozen_backbone("dinov2_vits14_lora")
    net = models.Net(bb, 384, 1).cuda().eval().to(memory_format=torch.channels_last)
    data = T.Data(training, variant)
    idx = np.arange(len(data.x))
    _, clean = T.infer(net, data.x, idx)
    _, lit = T.infer(net, data.light_x, idx)
    _, defect = T.infer(net, data.noise_x, data.noise_idx)
    np.savez(dest, clean=clean, light=lit, defect=defect)
    print(f"{variant} dino: {len(idx)} crops", flush=True)


def load_features(out: Path, variant: str, kind: str, data_keep: np.ndarray) -> dict:
    """{'clean', 'light', 'defect'} feature matrices of one kind; the defect rows keep only `data_keep`."""
    if kind == "dino":
        z = np.load(out / f"dino-{variant}.npz")
        return {"clean": z["clean"].astype(np.float32), "light": z["light"].astype(np.float32),
                "defect": z["defect"].astype(np.float32)}
    r = {tag: np.load(out / f"hand-{variant}-{tag}.npz")[kind] for tag in ("clean", "light", "defect")}
    r["defect"] = r["defect"][data_keep]
    return r


# ----------------------------------------------------------------------------------------------------- the runs

def model(method: str, params: dict, seed: int, n_features: int):
    if method == "svm_rbf":
        from sklearn.svm import SVC
        return SVC(C=params["C"], gamma=params["gamma_scale"] / n_features, kernel="rbf",
                   decision_function_shape="ovr", cache_size=2000)
    if method == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=params["n_estimators"], max_features=params["max_features"],
                                      n_jobs=-1, random_state=seed)
    if method == "dinov2_vits14_linear":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=params["C"], max_iter=3000)
    return None


def decision(method: str, m, x: np.ndarray, centroids: np.ndarray | None = None) -> np.ndarray:
    if method == "nearest_centroid":
        return -((x[:, None, :] - centroids[None]) ** 2).sum(-1)
    if method == "random_forest":
        return np.log(np.maximum(m.predict_proba(x), 1e-6))
    return m.decision_function(x)


def fit_predict(method: str, params: dict, seed: int, xtr, ytr, sets: dict) -> dict:
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-8
    xtr = (xtr - mu) / sd
    if method == "nearest_centroid":
        cen = np.stack([xtr[ytr == c].mean(0) for c in range(int(ytr.max()) + 1)])
        return {k: decision(method, None, (v - mu) / sd, cen).astype(np.float32) for k, v in sets.items()}
    m = model(method, params, seed, xtr.shape[1])
    m.fit(xtr, ytr)
    return {k: decision(method, m, (v - mu) / sd).astype(np.float32) for k, v in sets.items()}


def one_run(method: str, variant: str, split: str, seed: int, params: dict, null: bool, lay: S.Layout, feats: dict,
            noise_n: int, noise_excluded: int, outputs: Path, name: str, extra: dict | None = None) -> dict:
    t0 = time.time()
    role = S.roles(lay, split)
    tr, val, test = (np.flatnonzero(role == c) for c in (S.TRAIN, S.VAL, S.TEST))
    ytr = lay.label[tr]
    if null:
        ytr = np.random.default_rng(seed + 1000).permutation(ytr)
    sets = {"val": feats["clean"][val], "test": feats["clean"][test]}
    if not null:
        sets.update(light=feats["light"][test], defect=feats["defect"])
    pred = fit_predict(method, params, seed, feats["clean"][tr], ytr, sets)
    out = {"val_idx": val, "test_idx": test, **{f"{k}_logits": v for k, v in pred.items()}}
    outputs.mkdir(parents=True, exist_ok=True)
    tmp = outputs / f"{name}.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, outputs / f"{name}.npz")
    meta = METHODS[method]
    import sklearn
    counts = {r: np.bincount(lay.label[role == code], minlength=len(lay.classes)).tolist()
              for r, code in (("train", S.TRAIN), ("validation", S.VAL), ("test", S.TEST))}
    man = {
        "schema": "corelog.train-manifest/v1", "run": name, "method": method, "ladder_id": meta["ladder_id"],
        "method_name": meta["name"], "variant": variant, "split": split, "seed": seed, "null": null,
        "classes": lay.classes, "counts_per_class": counts,
        "excluded": {r: int((role == code).sum()) for r, code in (("guard", S.GUARD),
                                                                  ("validation_guard", S.VAL_GUARD))},
        "subset_reason": "the validation block and its guard are taken from the training side (SDD Statistics: "
                         "hyperparameters and the temperature are chosen on it only); the guard images of the block "
                         "split are in neither side by construction",
        "defect_set": None if null else {"variant": T.NOISE[variant], "n": noise_n,
                                         "excluded_byte_identical_to_base": noise_excluded},
        "light": None if null else T.LIGHT,
        "preprocessing": {"input": "224 px crops from crops224-<variant> (PIL bicubic from 512 px)",
                          "features": FEATURES[meta["features"]], "augment": "none"},
        "hyperparameters": params,
        "software": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__},
        "deterministic": not meta["seeded"], "wall_seconds": round(time.time() - t0, 1), "train_seconds": None,
        "peak_gpu_mb": 0.0, "splits_sha256": S.splits_sha256(), "weights_sha256": None, "weights_saved": False,
        "outputs": f"<data root>/corelog/ladder/runs/{name}.npz", **(extra or {}),
    }
    T.MANIFESTS.mkdir(parents=True, exist_ok=True)
    (T.MANIFESTS / f"{name}.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


class Variant:
    def __init__(self, training: Path, feat_dir: Path, variant: str, kind: str):
        _, members = load_cache(training, variant)
        self.lay = S.layout(members, variant)
        _, nmem = load_cache(training, T.NOISE[variant])
        keep = ~T.defect_duplicates(variant, nmem)
        self.noise_n, self.noise_excluded = int(keep.sum()), int((~keep).sum())
        self.feats = load_features(feat_dir, variant, kind, keep)


def dirs() -> tuple[Path, Path, Path]:
    training, outputs, _ = T.roots()
    return training, outputs, outputs.parent / "features"


def select_cell(method: str, v: "Variant", variant: str, split: str, outputs: Path) -> dict:
    """Fit seed 0 at every grid point on this split and keep the best by validation macro-F1 (a cell run already fitted
    with a grid point, before the per-split selection, is adopted as that point's run)."""
    from pipeline.ladder.metrics import confusion, macro_f1
    cell = T.run_name(method, variant, split, 0)
    scores = {}
    for k, params in enumerate(GRID[method]):
        name = f"{cell}__grid{k}"
        if not (T.MANIFESTS / f"{name}.json").exists():
            old = T.MANIFESTS / f"{cell}.json"
            man = json.loads(old.read_text(encoding="utf-8")) if old.exists() else None
            if man and not man.get("reused_from") and man["hyperparameters"] == params:
                T._copy_run(cell, name, outputs, outputs, selection_run=True, adopted_from=cell)
            else:
                print(name, flush=True)
                one_run(method, variant, split, 0, params, False, v.lay, v.feats, v.noise_n, v.noise_excluded,
                        outputs, name, extra={"selection_run": True})
        z = np.load(outputs / f"{name}.npz")
        scores[k] = macro_f1(confusion(v.lay.label[z["val_idx"]], z["val_logits"].argmax(1), len(v.lay.classes)))
    best = max(scores, key=scores.get)
    entry = {"grid": [{"params": GRID[method][k], "val_macro_f1": round(sc, 6)} for k, sc in scores.items()],
             "params": GRID[method][best], "grid_run": best, "seed": 0}
    T.save_choice(method, variant, split, entry)
    print(json.dumps({"method": method, "cell": f"{variant}/{split}", **entry}), flush=True)
    return entry


def runs(method: str, variants: list[str]) -> None:
    training, outputs, feat_dir = dirs()
    seeds = T.SEEDS if METHODS[method]["seeded"] else (0,)
    for variant in variants:
        v = Variant(training, feat_dir, variant, METHODS[method]["features"])
        for split in T.SPLITS:
            sel = select_cell(method, v, variant, split, outputs)
            jobs = [(sd, False) for sd in seeds] + [(0, True)]
            for seed, null in jobs:
                name = T.run_name(method, variant, split, seed, null)
                p = T.MANIFESTS / f"{name}.json"
                if p.exists():
                    if json.loads(p.read_text(encoding="utf-8"))["hyperparameters"] == sel["params"]:
                        continue
                    print(f"{name}: fitted with other parameters than the split's choice, run again", flush=True)
                    T._drop_run(name, outputs, outputs)
                if seed == 0 and not null:
                    src = f"{T.run_name(method, variant, split, 0)}__grid{sel['grid_run']}"
                    T._copy_run(src, name, outputs, outputs, selection_run=False, reused_from=src)
                    continue
                print(name, flush=True)
                one_run(method, variant, split, seed, sel["params"], null, v.lay, v.feats, v.noise_n,
                        v.noise_excluded, outputs, name)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--variants", nargs="*", default=list(T.VARIANTS))
    f.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    f.add_argument("--dino", action="store_true", help="also the frozen DINOv2 features (GPU)")
    r = sub.add_parser("runs")
    r.add_argument("--method", required=True, choices=list(METHODS))
    r.add_argument("--variants", nargs="*", default=list(T.VARIANTS))
    a = ap.parse_args(argv)
    if a.cmd == "features":
        training, _, feat_dir = dirs()
        for v in a.variants:
            hand_features(training, feat_dir, v, a.workers)
            if a.dino:
                dino_features(training, feat_dir, v)
    else:
        runs(a.method, a.variants)


if __name__ == "__main__":
    main()
