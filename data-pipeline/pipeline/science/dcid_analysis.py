"""DCID study, the analysis over the cached features (BL-004, issue #70; the feature pass is dcid_study.py).

`measure` reads the feature cache and returns the facts of the data study (requirement M1):
- counts per variant, split and class;
- exact duplicates (equal SHA-256) within a variant, within and across its splits;
- the byte overlap between variants (is a 7-class image also a 35-class image, under which fine class);
- perceptual-hash near-duplicates within and across the splits of DCID-512-7;
- how close each image sits to its nearest neighbour, by embedding cosine: a test image to the training set, against a
  training image to the rest of the training set (if DCID's split had kept source photographs apart, the first would
  be farther than the second);
- whether the file index carries the source order (consecutive indices against random pairs of the same class).
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from pipeline.science.dcid_study import hamming_matrix, parse_member

PHASH_NEAR = 8   # Hamming distance at or below which two 64-bit perceptual hashes are called near-duplicates


def load(cache: Path, variant: str) -> dict:
    z = np.load(cache / f"features-{variant}.npz")
    ids = [parse_member(str(m)) for m in z["member"]]
    return {"ids": ids, "sha": z["sha256"], "phash": z["phash"], "emb": z["embedding"].astype(np.float32),
            "stats": z["rgb_stats"], "size": z["size"]}


def counts(ids) -> dict:
    out: dict = collections.defaultdict(lambda: collections.defaultdict(int))
    for i in ids:
        out[i.split][i.cls] += 1
    return {s: dict(sorted(c.items())) for s, c in sorted(out.items())}


def exact_duplicates(ids, sha) -> dict:
    by: dict = collections.defaultdict(list)
    for k, h in enumerate(sha):
        by[bytes(h)].append(k)
    groups = [g for g in by.values() if len(g) > 1]
    cross = [g for g in groups if len({ids[k].split for k in g}) > 1]
    mixed = [g for g in groups if len({ids[k].cls for k in g}) > 1]
    return {"groups": len(groups), "images_in_groups": sum(len(g) for g in groups),
            "groups_across_splits": len(cross), "groups_across_classes": len(mixed),
            "examples": [[ids[k].member for k in g] for g in groups[:5]]}


def variant_overlap(a: dict, b: dict) -> dict:
    """Images of `a` whose bytes also appear in `b`, and the class pairs they map between."""
    where = {bytes(h): k for k, h in enumerate(b["sha"])}
    pairs = collections.Counter()
    same_split = 0
    hit = 0
    for k, h in enumerate(a["sha"]):
        j = where.get(bytes(h))
        if j is None:
            continue
        hit += 1
        pairs[(a["ids"][k].cls, b["ids"][j].cls)] += 1
        same_split += a["ids"][k].split == b["ids"][j].split
    return {"images": len(a["ids"]), "found_in_other": hit, "same_split": same_split,
            "class_map": [{"from": f, "to": t, "images": n} for (f, t), n in sorted(pairs.items())]}


def near_duplicates(ids, ph, chunk: int = 2000) -> dict:
    n = len(ph)
    split = np.array([i.split for i in ids])
    pairs_within = {"train": 0, "test": 0}
    pairs_cross = 0
    test_with_train_near = np.zeros(n, dtype=bool)
    nearest = np.full(n, 64, dtype=np.int16)
    for s in range(0, n, chunk):
        d = hamming_matrix(ph[s:s + chunk], ph)
        for r in range(d.shape[0]):
            d[r, s + r] = 64
        nearest[s:s + chunk] = d.min(axis=1)
        rows, cols = np.nonzero(d <= PHASH_NEAR)
        for r, c in zip(rows + s, cols):
            if c <= r:
                continue
            if split[r] == split[c]:
                pairs_within[split[r]] += 1
            else:
                pairs_cross += 1
                test_with_train_near[r if split[r] == "test" else c] = True
    return {"threshold": PHASH_NEAR, "pairs_within_split": pairs_within, "pairs_across_splits": pairs_cross,
            "test_images_with_a_near_train_image": int(test_with_train_near.sum()),
            "nearest_distance_histogram": {str(k): int(v) for k, v in zip(*np.unique(nearest, return_counts=True))}}


def _nn_cos(q: np.ndarray, base: np.ndarray, exclude_self: bool, chunk: int = 2048) -> np.ndarray:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B = torch.from_numpy(base).to(dev)
    out = []
    for s in range(0, len(q), chunk):
        sim = torch.from_numpy(q[s:s + chunk]).to(dev) @ B.T
        if exclude_self:
            idx = torch.arange(s, min(s + chunk, len(q)), device=dev)
            sim[torch.arange(len(idx), device=dev), idx] = -2
        out.append(sim.max(dim=1).values.cpu().numpy())
    return np.concatenate(out)


def _q(x: np.ndarray) -> dict:
    return {p: round(float(np.quantile(x, p / 100)), 4) for p in (1, 5, 25, 50, 75, 95, 99)}


def proximity(ids, emb) -> dict:
    split = np.array([i.split for i in ids])
    tr, te = emb[split == "train"], emb[split == "test"]
    test_to_train = _nn_cos(te, tr, False)
    train_to_train = _nn_cos(tr, tr, True)
    test_to_test = _nn_cos(te, te, True)
    from scipy.stats import ks_2samp, mannwhitneyu
    return {"test_to_nearest_train": _q(test_to_train), "train_to_nearest_other_train": _q(train_to_train),
            "test_to_nearest_other_test": _q(test_to_test),
            "ks_test_vs_train_baseline": round(float(ks_2samp(test_to_train, train_to_train).statistic), 4),
            "mannwhitney_p_test_lower": float(mannwhitneyu(test_to_train, train_to_train, alternative="less").pvalue)}


def index_order(ids, emb, seed: int = 0) -> dict:
    """Cosine of each image with the next index of its class and split, against random pairs of the same class."""
    rng = np.random.default_rng(seed)
    key = collections.defaultdict(dict)
    for k, i in enumerate(ids):
        key[(i.split, i.cls)][i.idx] = k
    cons, rand = [], []
    for (_s, _c), m in key.items():
        ks = sorted(m)
        for a in ks:
            if a + 1 in m:
                cons.append(float(emb[m[a]] @ emb[m[a + 1]]))
        vals = np.array(list(m.values()))
        for _ in range(len(ks)):
            x, y = rng.choice(vals, 2, replace=False)
            rand.append(float(emb[x] @ emb[y]))
    return {"consecutive": _q(np.array(cons)), "random_same_class": _q(np.array(rand)), "pairs": len(cons)}


def measure(cache: Path) -> dict:
    d7 = load(cache, "DCID-512-7")
    rec = {"DCID-512-7": {"counts": counts(d7["ids"]), "sizes": sorted({tuple(map(int, s)) for s in d7["size"]}),
                          "exact_duplicates": exact_duplicates(d7["ids"], d7["sha"]),
                          "near_duplicates_phash": near_duplicates(d7["ids"], d7["phash"]),
                          "proximity_embedding": proximity(d7["ids"], d7["emb"]),
                          "index_order": index_order(d7["ids"], d7["emb"])}}
    for v in ("DCID-512-35", "noise-512-7", "noise-512-35"):
        if (cache / f"features-{v}.npz").exists():
            o = load(cache, v)
            rec[v] = {"counts": counts(o["ids"]), "exact_duplicates": exact_duplicates(o["ids"], o["sha"])}
            if v == "DCID-512-35":
                rec["overlap_7_in_35"] = variant_overlap(d7, o)
            if v == "noise-512-7":
                rec["overlap_noise7_in_7"] = variant_overlap(o, d7)
    return rec


def study(cache: Path, out: Path) -> None:
    import json
    rec = measure(cache)
    out.mkdir(parents=True, exist_ok=True)
    (out / "measure.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=1, ensure_ascii=False)[:6000])
