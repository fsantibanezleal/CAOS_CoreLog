"""DCID data study (BL-004, requirements M1 and M2 of the product plan; issue #70).

Two stages over the DCID archive as published (`DCID.zip`, Hugging Face 168sir/drill-core-image-dataset), read in place
from the data root and never extracted into the repository:

``features``  one pass over every image of the chosen variants: SHA-256 of the file bytes, a 64-bit perceptual hash
              (DCT of a 32x32 grey thumbnail, the low 8x8 block against its median), mean and standard deviation per
              RGB channel, and an embedding (ImageNet ResNet-50, global average pool, L2-normalised). Cached as
              ``<cache>/features-<variant>.npz``; the cache lives in the data root, it is derived and regenerable.
``study``     counts, exact and near duplicates within and across splits, the overlap of the 7- and 35-class variants,
              how close each test image of DCID's own split sits to the training images, and the grouped split. Writes
              the committed record ``data/derived/dcid/study.json`` and the id lists ``data/derived/dcid/splits.json``.

Usage (precompute venv):
    python -m pipeline.science.dcid_study features --zip <data root>/dcid/DCID.zip --cache <data root>/dcid/study
    python -m pipeline.science.dcid_study study --cache <data root>/dcid/study

The zip path may also come from ``CORELOG_DCID_ZIP`` and the cache from ``CORELOG_DCID_CACHE``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DERIVED = ROOT / "data" / "derived" / "dcid"
VARIANTS = ("DCID-512-7", "DCID-512-35", "noise-512-7", "noise-512-35")
NAME_RE = re.compile(r"^DCID/(?P<variant>[^/]+)/(?P<split>train|test)/(?P<cls>[^/]+)/(?P=cls)(?P<noise>_noise)?_(?P<idx>\d+)\.jpg$")


# --------------------------------------------------------------------------------------------- identities and parsing

@dataclass(frozen=True)
class ImageId:
    """One image of the archive: variant, split, class folder and the index in its file name."""
    variant: str
    split: str
    cls: str
    idx: int
    noise: bool = False   # the defect sets name most files <class>_noise_<index>, and the Dolomite ones <class>_<index>

    @property
    def member(self) -> str:
        return f"DCID/{self.variant}/{self.split}/{self.cls}/{self.cls}{'_noise' if self.noise else ''}_{self.idx}.jpg"


def parse_member(name: str) -> ImageId | None:
    """The image id of an archive member, None for anything that is not an image of a variant (the build script)."""
    m = NAME_RE.match(name)
    if not m:
        return None
    return ImageId(m["variant"], m["split"], m["cls"], int(m["idx"]), m["noise"] is not None)


def list_images(zf: zipfile.ZipFile, variant: str) -> list[ImageId]:
    """Every image of one variant, in a fixed order: split, class, index."""
    ids = [i for i in (parse_member(n) for n in zf.namelist()) if i is not None and i.variant == variant]
    return sorted(ids, key=lambda i: (i.split, i.cls, i.idx))


# ------------------------------------------------------------------------------------------------- perceptual hash

def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    return np.cos(np.pi * (2 * x + 1) * k / (2 * n))


_D32 = _dct_matrix(32)


def phash(grey32: np.ndarray) -> int:
    """64-bit perceptual hash of a 32x32 grey image: the 2-D DCT-II, its low-frequency 8x8 block, each coefficient
    against the block's median (the construction of Zauner 2010 as implemented by `imagehash.phash`)."""
    if grey32.shape != (32, 32):
        raise ValueError("phash expects a 32x32 grey image")
    low = (_D32 @ grey32.astype(np.float64) @ _D32.T)[:8, :8]
    bits = (low > np.median(low)).ravel()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distances between two arrays of uint64 hashes (rows of a against rows of b)."""
    x = np.bitwise_xor(a[:, None], b[None, :]).view(np.uint8).reshape(len(a), len(b), 8)
    return _POP8[x].sum(axis=2, dtype=np.uint16)


# ----------------------------------------------------------------------------------------------- grouping and split

def connected_components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Union-find over n items; returns a component label per item, labelled by the smallest member."""
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def grouped_split(labels: np.ndarray, groups: np.ndarray, test_fraction: float, seed: int) -> np.ndarray:
    """A boolean test mask that keeps every group on one side and takes about `test_fraction` of each class.

    Groups are assigned per class, in a seeded random order, to the test side until the class's test share is reached;
    a group that spans several classes is assigned with the class of its first member (its members keep their own
    labels). No group crosses the split by construction."""
    rng = np.random.default_rng(seed)
    test = np.zeros(len(labels), dtype=bool)
    first_class = {}
    for i, g in enumerate(groups):
        first_class.setdefault(int(g), int(labels[i]))
    for c in np.unique(labels):
        mine = [g for g, fc in first_class.items() if fc == c]
        target = test_fraction * int((labels == c).sum())
        taken = 0
        for g in rng.permutation(mine):
            if taken >= target:
                break
            members = groups == g
            test |= members
            taken += int(members.sum())
    return test


def crossing_groups(groups: np.ndarray, test: np.ndarray) -> list[int]:
    """The groups with members on both sides of a split (empty for a split that cannot leak)."""
    return sorted(set(groups[test].tolist()) & set(groups[~test].tolist()))


def merged_rank(idx: np.ndarray, is_test: np.ndarray) -> np.ndarray:
    """The rank (0-based) of each image of ONE class in its source sequence, from its index and its published side.

    DCID's file index follows the source order on both sides: test image j of n sits where training image j * m / n of m
    does (measured in dcid_analysis.alignment). The relative position (j - 0.5) / n of each side interleaves them."""
    idx, is_test = np.asarray(idx), np.asarray(is_test, dtype=bool)
    rel = np.empty(len(idx))
    for side in (is_test, ~is_test):
        if side.any():   # the position within the side, so an index that starts above 1 (DCID-35 Dolomite: 4) is no offset
            pos = np.empty(int(side.sum()))
            pos[np.argsort(idx[side], kind="stable")] = np.arange(side.sum())
            rel[side] = (pos + 0.5) / side.sum()
    rank = np.empty(len(idx), dtype=np.int64)
    rank[np.lexsort((is_test, rel))] = np.arange(len(idx))
    return rank


def block_folds(rank: np.ndarray, folds: int, blocks_per_fold: int, guard: int) -> np.ndarray:
    """Role of every image of one class in each fold of a contiguous-block cross-validation: 0 train, 1 test, 2 guard.

    The sequence is cut into folds * blocks_per_fold contiguous blocks; block b is tested in fold b % folds, so every
    image is tested once and the test blocks of a fold are spread over the sequence. An image closer than `guard` ranks
    to a test block is in neither side: no training image is within `guard` ranks of a test image."""
    rank = np.asarray(rank)
    n, total = len(rank), folds * blocks_per_fold
    if n // total <= 2 * guard // max(folds - 1, 1):
        raise ValueError("the guard leaves no training image between two test blocks")
    edges = np.linspace(0, n, total + 1).round().astype(int)
    role = np.zeros((folds, n), dtype=np.int8)
    for b in range(total):
        f, lo, hi = b % folds, edges[b], edges[b + 1]
        near = (rank >= lo - guard) & (rank < hi + guard) & (role[f] == 0)
        role[f][near] = 2
        role[f][(rank >= lo) & (rank < hi)] = 1
    return role


# ------------------------------------------------------------------------------------------------------- features

def readable(zf: zipfile.ZipFile, ids: list[ImageId]) -> tuple[list[ImageId], list[ImageId]]:
    """The images whose stored bytes pass the archive's CRC-32, and the damaged ones.

    The published archive (its SHA-256 equals the publisher's) holds a damaged image; a damaged image is left out and
    named in the cache, never replaced."""
    good, damaged = [], []
    for i in ids:
        try:
            zf.read(i.member)
            good.append(i)
        except zipfile.BadZipFile:
            damaged.append(i)
    return good, damaged


def features(zip_path: Path, cache: Path, variants: list[str], batch: int = 64) -> None:
    import torch
    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    cache.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = ResNet50_Weights.IMAGENET1K_V2
    net = resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    prep = weights.transforms()
    with zipfile.ZipFile(zip_path) as zf:
        for variant in variants:
            ids, damaged = readable(zf, list_images(zf, variant))
            n = len(ids)
            sha = np.empty(n, dtype="S64")
            ph = np.empty(n, dtype=np.uint64)
            stats = np.empty((n, 6), dtype=np.float32)
            emb = np.empty((n, 2048), dtype=np.float16)
            size = np.empty((n, 2), dtype=np.int32)
            buf, where = [], []
            for k, iid in enumerate(ids):
                raw = zf.read(iid.member)
                sha[k] = hashlib.sha256(raw).hexdigest().encode()
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                size[k] = im.size
                arr = np.asarray(im, dtype=np.float32) / 255.0
                stats[k] = np.concatenate([arr.mean(axis=(0, 1)), arr.std(axis=(0, 1))])
                ph[k] = np.uint64(phash(np.asarray(im.convert("L").resize((32, 32), Image.LANCZOS), dtype=np.float64)))
                buf.append(prep(im))
                where.append(k)
                if len(buf) == batch or k == n - 1:
                    with torch.no_grad():
                        e = net(torch.stack(buf).to(device))
                        e = torch.nn.functional.normalize(e, dim=1)
                    emb[where] = e.cpu().numpy().astype(np.float16)
                    buf, where = [], []
                if k % 2000 == 0:
                    print(f"{variant}: {k}/{n}", flush=True)
            np.savez(cache / f"features-{variant}.npz", member=np.array([i.member for i in ids]),
                     damaged=np.array([i.member for i in damaged], dtype=str),
                     sha256=sha, phash=ph, rgb_stats=stats, embedding=emb, size=size,
                     model=np.array(["torchvision resnet50 IMAGENET1K_V2, global average pool, L2-normalised"]))
            print(f"{variant}: {n} images cached, {len(damaged)} damaged left out", flush=True)


# ------------------------------------------------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--zip", type=Path, default=os.environ.get("CORELOG_DCID_ZIP"))
    f.add_argument("--cache", type=Path, default=os.environ.get("CORELOG_DCID_CACHE"))
    f.add_argument("--variants", nargs="*", default=list(VARIANTS))
    s = sub.add_parser("study")
    s.add_argument("--cache", type=Path, default=os.environ.get("CORELOG_DCID_CACHE"))
    a = ap.parse_args(argv)
    if a.cache is None:
        ap.error("--cache (or CORELOG_DCID_CACHE) is required: the feature cache lives in the data root")
    if a.cmd == "features":
        if a.zip is None or not Path(a.zip).exists():
            ap.error("--zip (or CORELOG_DCID_ZIP) must name the downloaded DCID.zip")
        features(Path(a.zip), Path(a.cache), a.variants)
    else:
        from pipeline.science.dcid_analysis import study  # the analysis, written once the features are measured
        study(Path(a.cache), DERIVED)


if __name__ == "__main__":
    main()
