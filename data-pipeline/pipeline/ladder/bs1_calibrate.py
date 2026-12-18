"""BS-1, step 1: the measurement that calibrates the generator (SDD, Beyond the state of the art: "the measurement is
part of the method, recorded").

For every crop of the training side of a fold (DCID-512-7) and of the defect set's published training side
(``noise-512-7``; its test side stays out, it is where H1b is scored), one appearance vector:

- ``mean_r, mean_g, mean_b``: the mean colour, 0 to 255;
- ``contrast``: the standard deviation of luma (0.299 R + 0.587 G + 0.114 B), 0 to 255;
- ``scale``: the correlation length of luma in pixels, the smallest lag at which the radially averaged autocorrelation
  falls below 1/2 (Wiener-Khinchin, from the power spectrum);
- ``coherence``, ``angle``: the structure tensor of the luma gradients summed over the crop, (l1 - l2) / (l1 + l2) and
  the orientation of its main eigenvector (radians): banding strength and direction;
- ``sharpness``: the variance of the 4-neighbour Laplacian of luma over the variance of luma (scale-free);
- ``shading``: the magnitude of the least-squares plane fitted to luma across the crop, over the mean luma (the
  brightness change from edge to edge, as a fraction);
- ``marks``: the share of pixels darker than the first percentile of the class's clean luma (fractures, gaps, marks).

The generator then draws each synthetic crop from one measured vector of its class, picked at random (the empirical
joint distribution, so correlations between colour, contrast and texture are kept), from the clean crops or, with the
defect set's share, from the defect crops. Writes ``<data root>/corelog/bs1/calibration-<fold>.json``.

Usage: python -m pipeline.ladder.bs1_calibrate --folds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import SIZE, cache_paths
from pipeline.ladder.cache import load as load_cache

VARIANT, NOISE = "DCID-512-7", "noise-512-7"
FIELDS = ("mean_r", "mean_g", "mean_b", "contrast", "scale", "coherence", "angle", "sharpness", "shading", "marks")
_ARR: np.ndarray | None = None


def luma(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float64)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def correlation_length(y: np.ndarray) -> float:
    z = y - y.mean()
    if z.std() < 1e-9:
        return float(len(y))
    p = np.abs(np.fft.fft2(z)) ** 2
    ac = np.real(np.fft.ifft2(p))
    ac /= ac[0, 0]
    n = y.shape[0]
    yy, xx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    r = np.round(np.hypot(yy, xx)).astype(int).ravel()
    prof = np.bincount(r, weights=ac.ravel()) / np.maximum(np.bincount(r), 1)
    below = np.flatnonzero(prof[: n // 2] < 0.5)
    return float(below[0]) if len(below) else float(n // 2)


def structure(y: np.ndarray) -> tuple[float, float]:
    gy, gx = np.gradient(y)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    tr = jxx + jyy
    if tr < 1e-9:
        return 0.0, 0.0
    disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
    coherence = disc / tr
    angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)      # the gradient direction; bands run across it
    return float(coherence), float(angle)


def appearance(img: np.ndarray, dark: float) -> np.ndarray:
    y = luma(img)
    m = img.reshape(-1, 3).astype(np.float64).mean(0)
    contrast = y.std()
    lap = -4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:]
    sharp = lap.var() / max(y.var(), 1e-9)
    n = y.shape[0]
    u = np.linspace(-0.5, 0.5, n)
    gx, gy = np.meshgrid(u, u)
    a = np.stack([gx.ravel(), gy.ravel(), np.ones(n * n)], 1)
    coef, *_ = np.linalg.lstsq(a, y.ravel(), rcond=None)
    shading = np.hypot(coef[0], coef[1]) / max(y.mean(), 1e-9)
    coh, ang = structure(y)
    return np.array([m[0], m[1], m[2], contrast, correlation_length(y), coh, ang, sharp, shading,
                     float((y < dark).mean())], dtype=np.float32)


def _init(path: str, n: int) -> None:
    global _ARR
    _ARR = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 3))


def _one(args: tuple[int, float]) -> np.ndarray:
    i, dark = args
    return appearance(np.array(_ARR[i]), dark)


def measure(training: Path, variant: str, idx: np.ndarray, dark: np.ndarray, workers: int) -> np.ndarray:
    arr_p, _ = cache_paths(training, variant)
    _, members = load_cache(training, variant)
    with Pool(workers, initializer=_init, initargs=(str(arr_p), len(members))) as pool:
        return np.stack(pool.map(_one, list(zip(idx.tolist(), dark.tolist())), chunksize=64))


def calibrate(training: Path, out: Path, fold: int, workers: int) -> dict:
    arr, members = load_cache(training, VARIANT)
    lay = S.layout(members, VARIANT)
    role = S.roles(lay, f"block-{fold}")
    tr = np.flatnonzero(role == S.TRAIN)
    # the class's dark threshold: the first percentile of clean luma, from a sample of its training crops
    rng = np.random.default_rng(fold)
    dark_by_class = {}
    for c in range(len(lay.classes)):
        pick = rng.choice(tr[lay.label[tr] == c], size=200, replace=False)
        dark_by_class[c] = float(np.percentile(np.concatenate([luma(np.array(arr[i])).ravel() for i in pick]), 1))
    clean = measure(training, VARIANT, tr, np.array([dark_by_class[int(c)] for c in lay.label[tr]]), workers)
    _, nmem = load_cache(training, NOISE)
    pos = {c: k for k, c in enumerate(lay.classes)}
    n_lab = np.array([pos[m.split("/")[3]] for m in nmem])
    # the published training side, without the defect images whose bytes equal a base image (they are clean crops)
    dup = T.defect_duplicates(VARIANT, nmem)
    n_tr = np.flatnonzero(np.array([m.split("/")[2] == "train" for m in nmem]) & ~dup)
    defect = measure(training, NOISE, n_tr, np.array([dark_by_class[int(c)] for c in n_lab[n_tr]]), workers)
    rec = {"variant": VARIANT, "fold": fold, "fields": FIELDS, "classes": lay.classes,
           "defect_share": round(len(n_tr) / (len(n_tr) + len(tr)), 6),
           "defect_duplicates_excluded": int(dup.sum()),
           "clean": {c: clean[lay.label[tr] == k].round(4).tolist() for k, c in enumerate(lay.classes)},
           "defect": {c: defect[n_lab[n_tr] == k].round(4).tolist() for k, c in enumerate(lay.classes)},
           "dark_threshold": {lay.classes[k]: round(v, 3) for k, v in dark_by_class.items()},
           "source": {"clean": f"the training side of block-{fold} of {VARIANT}",
                      "defect": f"the published training side of {NOISE} without its {int(dup.sum())} images byte-identical "
                                f"to a base image (its test side is where H1b is scored)"}}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"calibration-{fold}.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def summary(rec: dict) -> dict:
    """Per class: the median and the 5 to 95 percent range of each field (what the generator draws from)."""
    out = {}
    for c in rec["classes"]:
        a = np.array(rec["clean"][c])
        out[c] = {f: [round(float(np.percentile(a[:, k], q)), 3) for q in (5, 50, 95)] for k, f in enumerate(FIELDS)}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    training = Path(os.environ["CORELOG_TRAINING"])
    out = Path(os.environ["CORELOG_DATA"]) / "corelog" / "bs1"
    for f in a.folds:
        rec = calibrate(training, out, f, a.workers)
        print(f"fold {f}: {sum(len(v) for v in rec['clean'].values())} clean, "
              f"{sum(len(v) for v in rec['defect'].values())} defect vectors", flush=True)
        if f == a.folds[0]:
            print(json.dumps(summary(rec), indent=1), flush=True)


if __name__ == "__main__":
    main()
