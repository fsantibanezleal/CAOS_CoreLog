"""The split reader: every training, evaluation and notebook reads the committed split, none re-derives it.

``data/derived/dcid/splits.json`` (``corelog.dcid-splits/v2``) holds, per variant, class and published side, one string
per fold over the file indices (``T`` train, ``E`` test, ``G`` guard, ``-`` absent). This module turns it into arrays
aligned with the crop cache, adds the published split as one more split, and takes the validation block that the SDD
asks for (hyperparameters and the temperature are chosen on it only): a contiguous block of the training side, placed
against a guard or the end of the sequence, with its own guard on its training side. numpy only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.science.dcid_study import merged_rank, parse_member

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ROOT / "data" / "derived" / "dcid" / "splits.json"
VAL_FRACTION = 0.1

# role codes in the arrays this module returns
TRAIN, TEST, GUARD, VAL, VAL_GUARD = 0, 1, 2, 3, 4
_CODE = {"T": TRAIN, "E": TEST, "G": GUARD}


def splits_sha256(path: Path = SPLITS) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Layout:
    """Everything a run needs about one variant, aligned with a list of archive members (the crop cache order)."""
    variant: str
    classes: list[str]          # class folders, in the split file's order; the label is the position here
    label: np.ndarray           # [N] int
    side: np.ndarray            # [N] 0 published train, 1 published test
    rank: np.ndarray            # [N] rank in the class's source sequence (dcid_study.merged_rank)
    block: np.ndarray           # [folds, N] TRAIN, TEST or GUARD from the committed split
    folds: int
    guard: int


def layout(members: list[str], variant: str, path: Path = SPLITS) -> Layout:
    rec = json.loads(path.read_text(encoding="utf-8"))["variants"][variant]
    classes = list(rec["classes"])
    pos = {c: k for k, c in enumerate(classes)}
    n, folds = len(members), rec["folds"]
    label = np.empty(n, dtype=np.int64)
    side = np.empty(n, dtype=np.int8)
    idx = np.empty(n, dtype=np.int64)
    block = np.empty((folds, n), dtype=np.int8)
    for k, m in enumerate(members):
        i = parse_member(m)
        if i is None or i.variant != variant:
            raise ValueError(f"{m} is not an image of {variant}")
        c = rec["classes"][i.cls]
        s = 1 if i.split == "test" else 0
        label[k], side[k], idx[k] = pos[i.cls], s, i.idx
        at = i.idx - c["first_index"][i.split]
        for f in range(folds):
            ch = c[i.split][f][at]
            if ch == "-":
                raise ValueError(f"{m} is readable but marked absent in the split")
            block[f, k] = _CODE[ch]
    rank = np.empty(n, dtype=np.int64)
    for c in range(len(classes)):
        mine = label == c
        rank[mine] = merged_rank(idx[mine], side[mine] == 1)
    return Layout(variant, classes, label, side, rank, block, folds, rec["guard"])


def roles(lay: Layout, split: str, val_fraction: float = VAL_FRACTION) -> np.ndarray:
    """The role of every image in one split: ``"block-<f>"`` (a fold of the committed block split) or ``"published"``
    (DCID's own sides, no guard). The training side then gives up its validation block and that block's guard."""
    if split == "published":
        r = np.where(lay.side == 1, TEST, TRAIN).astype(np.int8)
    elif split.startswith("block-"):
        r = lay.block[int(split.split("-")[1])].copy()
    else:
        raise ValueError(f"unknown split {split!r}")
    for c in range(len(lay.classes)):
        mine = np.flatnonzero(lay.label == c)
        r[mine] = validation_block(r[mine], lay.rank[mine], lay.guard, val_fraction,
                                   respect_test=split != "published")
    return r


def validation_block(role: np.ndarray, rank: np.ndarray, guard: int, fraction: float,
                     respect_test: bool = True) -> np.ndarray:
    """One class (``rank`` is a permutation of 0..n-1): `fraction` of the class's training images become the validation
    block, and every training image within `guard` ranks of it becomes its guard, so no training image is within
    `guard` ranks of a validation image.

    The block is the last training images of the longest stretch of the source sequence that lies farther than `guard`
    ranks from every test image (with `respect_test`, the block split), or of the whole sequence (the published split,
    whose sides interleave by construction). Near-duplicates moved to the guard may sit inside the stretch; they keep
    their role."""
    role = role.copy()
    order = np.argsort(rank)
    seq = role[order]
    n = len(seq)
    size = max(1, int(round(fraction * int((seq == TRAIN).sum()))))
    if respect_test:
        test_pos = np.flatnonzero(seq == TEST)
        pos = np.arange(n)
        j = np.searchsorted(test_pos, pos)
        near = np.full(n, np.iinfo(np.int64).max)
        if len(test_pos):
            near = np.minimum(np.abs(pos - test_pos[np.clip(j - 1, 0, len(test_pos) - 1)]),
                              np.abs(test_pos[np.clip(j, 0, len(test_pos) - 1)] - pos))
        territory = near > guard
    else:
        territory = np.ones(n, dtype=bool)
    runs, start = [], None
    for k, v in enumerate(territory.tolist() + [False]):
        if v and start is None:
            start = k
        elif not v and start is not None:
            runs.append((start, k))
            start = None
    lo, hi = max(runs, key=lambda r: int((seq[r[0]:r[1]] == TRAIN).sum()))
    train_in = np.flatnonzero(seq[lo:hi] == TRAIN) + lo
    if len(train_in) < size + 1:
        raise ValueError("the longest stretch cannot hold the validation block")
    val = train_in[-size:]
    seq[val] = VAL
    a, b = int(val.min()), int(val.max())
    around = np.zeros(n, dtype=bool)
    around[max(0, a - guard):a] = True
    around[b + 1:b + 1 + guard] = True
    seq[around & (seq == TRAIN)] = VAL_GUARD
    role[order] = seq
    return role


def min_rank_distance(rank: np.ndarray, a: np.ndarray, b: np.ndarray) -> int:
    """The smallest rank distance between a member of `a` and a member of `b` (two boolean masks over one class)."""
    ra, rb = np.sort(rank[a]), np.sort(rank[b])
    if not len(ra) or not len(rb):
        return np.iinfo(np.int64).max
    j = np.searchsorted(rb, ra)
    left = np.abs(ra - rb[np.clip(j - 1, 0, len(rb) - 1)])
    right = np.abs(rb[np.clip(j, 0, len(rb) - 1)] - ra)
    return int(min(left.min(), right.min()))


def members_from_splits(variant: str, path: Path = SPLITS) -> list[str]:
    """The readable images of a base variant, rebuilt from the split file alone (any order; layout() aligns)."""
    rec = json.loads(path.read_text(encoding="utf-8"))["variants"][variant]
    out = []
    for c, sides in rec["classes"].items():
        for side in ("train", "test"):
            first = sides["first_index"][side]
            for j, ch in enumerate(sides[side][0]):
                if ch != "-":
                    out.append(f"DCID/{variant}/{side}/{c}/{c}_{first + j}.jpg")
    return out
