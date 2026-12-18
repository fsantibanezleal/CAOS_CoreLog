"""R-LIGHT: the article's combined lighting change, applied once to every crop of a base variant and cached.

Li et al. 2025 (Petroleum Science 22:3207-3228, section 5.2 and Fig. 20) change brightness, contrast and saturation by
up to 50 percent and hue by up to 10 percent, all together (the Combination setting). Here every crop gets its own
factors, drawn once per variant from a fixed seed (brightness, contrast and saturation uniform in [0.5, 1.5], hue
uniform in [-0.1, 0.1], the four operations in a random order, as torchvision's ColorJitter does), applied with
torchvision's functional operations and rounded back to uint8. Every method, learned or not, reads the same cached
images: ``<training root>/corelog/crops224-<variant>-light.u8``, in the order of the clean cache.

Usage (precompute venv): python -m pipeline.ladder.light --variants DCID-512-7 DCID-512-35
"""
from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pipeline.ladder.cache import SIZE, cache_paths

SEED = 20250413
_ARR: np.ndarray | None = None
_OUT: np.ndarray | None = None
_F: tuple | None = None


def factors(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    bcs = rng.uniform(0.5, 1.5, size=(n, 3))
    hue = rng.uniform(-0.1, 0.1, size=n)
    return bcs, hue, np.argsort(rng.random((n, 4)), axis=1)


def apply(img: np.ndarray, i: int, f: tuple) -> np.ndarray:
    """R-LIGHT on one uint8 crop [224, 224, 3] with the factors of image i."""
    import torch
    import torchvision.transforms.v2.functional as TF
    bcs, hue, order = f
    t = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
    b, c, s = bcs[i]
    ops = (lambda u: TF.adjust_brightness(u, float(b)), lambda u: TF.adjust_contrast(u, float(c)),
           lambda u: TF.adjust_saturation(u, float(s)), lambda u: TF.adjust_hue(u, float(hue[i])))
    for o in order[i]:
        t = ops[o](t).clamp(0, 1)
    return (t.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)


def light_path(training: Path, variant: str) -> Path:
    return training / f"crops{SIZE}-{variant}-light.u8"


def _init(path: str, out: str, n: int) -> None:
    global _ARR, _OUT, _F
    import torch
    torch.set_num_threads(1)
    _ARR = np.memmap(path, dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 3))
    _OUT = np.memmap(out, dtype=np.uint8, mode="r+", shape=(n, SIZE, SIZE, 3))
    _F = factors(n)


def _span(span: tuple[int, int]) -> int:
    """Light images lo..hi-1 and write them in place (no image crosses the process boundary)."""
    lo, hi = span
    for i in range(lo, hi):
        _OUT[i] = apply(_ARR[i], i, _F)
    _OUT.flush()
    return hi - lo


def build(training: Path, variant: str, workers: int) -> None:
    dest = light_path(training, variant)
    if dest.exists():
        return
    arr_p, idx_p = cache_paths(training, variant)
    n = len(json.loads(idx_p.read_text(encoding="utf-8"))["member"])
    t0 = time.time()
    out = np.memmap(dest.with_suffix(".tmp"), dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3))
    out.flush()
    del out
    spans = [(s, min(s + 500, n)) for s in range(0, n, 500)]
    with Pool(workers, initializer=_init, initargs=(str(arr_p), str(dest.with_suffix(".tmp")), n)) as pool:
        done = sum(pool.imap_unordered(_span, spans))
    if done != n:
        raise RuntimeError(f"{variant}: {done} of {n} lit crops written")
    os.replace(dest.with_suffix(".tmp"), dest)
    print(f"{variant}: {n} lit crops in {time.time() - t0:.0f} s", flush=True)


def load(training: Path, variant: str, n: int) -> np.ndarray:
    return np.memmap(light_path(training, variant), dtype=np.uint8, mode="r", shape=(n, SIZE, SIZE, 3))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="*", default=["DCID-512-7", "DCID-512-35"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 8))
    a = ap.parse_args(argv)
    training = Path(os.environ["CORELOG_TRAINING"])
    for v in a.variants:
        build(training, v, a.workers)


if __name__ == "__main__":
    main()
