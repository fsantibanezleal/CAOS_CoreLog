"""DCID study, the analysis over the cached features (BL-004, issue #70; the feature pass is dcid_study.py).

`measure` reads the feature cache and returns the facts of the data study (requirement M1):
- counts per variant, split and class;
- exact duplicates (equal SHA-256) within a variant, within and across its splits;
- the byte overlap between variants (is a 7-class image also a 35-class image, under which fine class);
- perceptual-hash near-duplicates within and across the splits of DCID-512-7;
- how close each image sits to its nearest neighbour, by embedding cosine: a test image to the training set, against a
  training image to the rest of the training set (if DCID's split had kept source photographs apart, the first would
  be farther than the second);
- whether the file index carries the source order (consecutive indices against random pairs of the same class), how far
  along the index the similarity reaches, and whether a test index points at its place in the training sequence.

`study` adds the split that follows (requirement M2): a five-fold cross-validation over contiguous blocks of each class's
source sequence with a guard between the sides, its check, and what each split does to a nearest-neighbour reader (no
model is trained). It writes `measure.json` and `splits.json`.
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from pipeline.science.dcid_study import block_folds, hamming_matrix, merged_rank, parse_member

PHASH_NEAR = 8   # Hamming distance at or below which two 64-bit perceptual hashes are called near-duplicates
FOLDS = 5
# Per variant: blocks per fold and guard in ranks of a class's sequence (argued in docs/architecture/10_dcid-data-study.md).
# DCID-512-7: 5,000 images a class, blocks of 500, guard 200. DCID-512-35: 1,000 a class, blocks of 200, guard 100.
SPLIT = {"DCID-512-7": (2, 200), "DCID-512-35": (1, 100)}
LAGS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def load(cache: Path, variant: str) -> dict:
    z = np.load(cache / f"features-{variant}.npz")
    ids = [parse_member(str(m)) for m in z["member"]]
    return {"ids": ids, "sha": z["sha256"], "phash": z["phash"], "emb": z["embedding"].astype(np.float32),
            "stats": z["rgb_stats"], "size": z["size"],
            "damaged": z["damaged"] if "damaged" in z.files else np.array([], dtype=str)}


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


def lag_similarity(ids, emb, seed: int = 0, pairs: int = 20000) -> dict:
    """Per class, over the training images: mean cosine at each index lag, and of random pairs of the class."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in sorted({i.cls for i in ids}):
        ks = sorted((i.idx, k) for k, i in enumerate(ids) if i.cls == c and i.split == "train")
        e = emb[[k for _i, k in ks]]
        a, b = rng.integers(0, len(e), (2, pairs))
        keep = a != b
        out[c] = {"lags": {str(g): round(float((e[:-g] * e[g:]).sum(1).mean()), 4) for g in LAGS if g < len(e)},
                  "random": round(float((e[a[keep]] * e[b[keep]]).sum(1).mean()), 4)}
    return out


def alignment(ids, emb, within: int = 100) -> dict:
    """Does test index j sit at training index j * m / n? The share of test images whose nearest training image of the
    class falls within `within` training indices of that place, against the share expected by chance."""
    out = {}
    for c in sorted({i.cls for i in ids}):
        tr = np.array([k for _i, k in sorted((i.idx, k) for k, i in enumerate(ids) if i.cls == c and i.split == "train")])
        te = np.array([k for _i, k in sorted((i.idx, k) for k, i in enumerate(ids) if i.cls == c and i.split == "test")])
        place = (np.arange(len(te)) + 0.5) * len(tr) / len(te)
        nearest = (emb[te] @ emb[tr].T).argmax(axis=1)
        lo, hi = np.clip(place - within, 0, len(tr)), np.clip(place + within, 0, len(tr))
        out[c] = {"share_within": round(float((np.abs(nearest - place) <= within).mean()), 4),
                  "share_by_chance": round(float(((hi - lo) / len(tr)).mean()), 4),
                  "rank_correlation": round(float(np.corrcoef(place, nearest)[0, 1]), 4)}
    return {"within_training_indices": within, "classes": out}


def roles(ids, ph, variant: str) -> tuple[np.ndarray, int]:
    """The role (0 train, 1 test, 2 guard) of every image per fold; a training image whose perceptual hash is a
    near-duplicate of a test image of that fold joins the guard, wherever it sits. Returns the roles and how many did."""
    cls = np.array([i.cls for i in ids])
    idx = np.array([i.idx for i in ids])
    is_test = np.array([i.split == "test" for i in ids])
    blocks, guard = SPLIT[variant]
    role = np.zeros((FOLDS, len(ids)), dtype=np.int8)
    for c in np.unique(cls):
        m = np.flatnonzero(cls == c)
        role[:, m] = block_folds(merged_rank(idx[m], is_test[m]), FOLDS, blocks, guard)
    moved = 0
    for f in range(FOLDS):
        te = np.flatnonzero(role[f] == 1)
        near = np.zeros(len(ids), dtype=bool)
        for s in range(0, len(te), 1000):
            near |= (hamming_matrix(ph[te[s:s + 1000]], ph) <= PHASH_NEAR).any(axis=0)
        hit = near & (role[f] == 0)
        role[f][hit] = 2
        moved += int(hit.sum())
    return role, moved


def nearest_reader(emb, labels, train: np.ndarray, test: np.ndarray, chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """For each test image, whether the nearest training image has its class, and that image's cosine."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.from_numpy(emb[train]).to(dev)
    ok, cos = [], []
    for s in range(0, len(test), chunk):
        v, j = (torch.from_numpy(emb[test[s:s + chunk]]).to(dev) @ base.T).max(dim=1)
        ok.append(labels[train][j.cpu().numpy()] == labels[test[s:s + chunk]])
        cos.append(v.cpu().numpy())
    return np.concatenate(ok), np.concatenate(cos)


def split_effect(ids, emb, role, seed: int = 0) -> dict:
    """The nearest-neighbour reader under the published split, the block folds, and random folds with the block folds'
    own training sizes (so a difference is not the smaller training set)."""
    labels = np.array([i.cls for i in ids])
    pub = np.array([i.split == "test" for i in ids])
    rng = np.random.default_rng(seed)
    ok, cos = nearest_reader(emb, labels, np.flatnonzero(~pub), np.flatnonzero(pub))
    out = {"published": {"accuracy": round(float(ok.mean()), 4), "nearest_cosine_median": round(float(np.median(cos)), 4)}}
    res: dict = {"block_folds": [], "random_folds_same_size": []}
    per = collections.defaultdict(list)
    order = rng.permutation(len(ids))
    for f in range(FOLDS):
        tr, te = np.flatnonzero(role[f] == 0), np.flatnonzero(role[f] == 1)
        ok, cos = nearest_reader(emb, labels, tr, te)
        res["block_folds"].append((float(ok.mean()), float(np.median(cos))))
        for c in np.unique(labels):
            per[c].append(float(ok[labels[te] == c].mean()))
        rte = order[f::FOLDS]
        rtr = rng.choice(np.setdiff1d(order, rte), len(tr), replace=False)
        ok, cos = nearest_reader(emb, labels, rtr, rte)
        res["random_folds_same_size"].append((float(ok.mean()), float(np.median(cos))))
    for k, v in res.items():
        a = np.array(v)
        out[k] = {"accuracy_per_fold": a[:, 0].round(4).tolist(), "accuracy": round(float(a[:, 0].mean()), 4),
                  "nearest_cosine_median": round(float(a[:, 1].mean()), 4)}
    out["block_folds"]["accuracy_per_class"] = {str(c): round(float(np.mean(v)), 4) for c, v in sorted(per.items())}
    return out


def splits_record(ids, role, variant: str) -> dict:
    """Both splits as id lists: per class and published side, one string over the file index 1..n with each image's role
    per fold (T train, E test, G guard, - an index the archive does not hold readable). The published split is the side."""
    out: dict = {}
    for c in sorted({i.cls for i in ids}):
        out[c] = {}
        for s in ("train", "test"):
            at = {i.idx: k for k, i in enumerate(ids) if i.cls == c and i.split == s}
            first = min(at)
            out[c][s] = ["".join("TEG"[role[f][at[j]]] if j in at else "-" for j in range(first, max(at) + 1))
                         for f in range(FOLDS)]
            out[c].setdefault("first_index", {})[s] = first
    blocks, guard = SPLIT[variant]
    return {"variant": variant, "folds": FOLDS, "blocks_per_fold": blocks, "guard": guard, "classes": out}


def defect_to_base(defect: dict, base: dict) -> dict:
    """For each image of a defect set, its nearest image of the base variant by embedding cosine: the cosine, whether it
    has the defect image's class, and whether it sits on the same published side. A defect set drawn from the base crops
    puts its images next to their source; one drawn from other photographs does not."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B = torch.from_numpy(base["emb"]).to(dev)
    cos, j = [], []
    for s in range(0, len(defect["emb"]), 2048):
        v, k = (torch.from_numpy(defect["emb"][s:s + 2048]).to(dev) @ B.T).max(dim=1)
        cos.append(v.cpu().numpy())
        j.append(k.cpu().numpy())
    cos, j = np.concatenate(cos), np.concatenate(j)
    same_cls = np.array([defect["ids"][a].cls == base["ids"][b].cls for a, b in enumerate(j)])
    same_side = np.array([defect["ids"][a].split == base["ids"][b].split for a, b in enumerate(j)])
    return {"cosine": _q(cos), "share_same_class": round(float(same_cls.mean()), 4),
            "share_same_side": round(float(same_side.mean()), 4)}


def measure(cache: Path) -> dict:
    d7 = load(cache, "DCID-512-7")
    rec = {"DCID-512-7": {"counts": counts(d7["ids"]), "sizes": sorted({tuple(map(int, s)) for s in d7["size"]}),
                          "exact_duplicates": exact_duplicates(d7["ids"], d7["sha"]),
                          "near_duplicates_phash": near_duplicates(d7["ids"], d7["phash"]),
                          "proximity_embedding": proximity(d7["ids"], d7["emb"]),
                          "index_order": index_order(d7["ids"], d7["emb"]),
                          "lag_similarity": lag_similarity(d7["ids"], d7["emb"]),
                          "alignment": alignment(d7["ids"], d7["emb"])}}
    base = {"DCID-512-7": d7}
    for v in ("DCID-512-35", "noise-512-7", "noise-512-35"):
        if (cache / f"features-{v}.npz").exists():
            o = load(cache, v)
            rec[v] = {"counts": counts(o["ids"]), "exact_duplicates": exact_duplicates(o["ids"], o["sha"]),
                      "damaged": [str(m) for m in o["damaged"]]}
            if v == "DCID-512-35":
                base[v] = o
                rec["overlap_7_in_35"] = variant_overlap(d7, o)
            else:
                b = base.get(v.replace("noise", "DCID"))
                if b is not None:
                    rec[v]["byte_overlap_with_base"] = variant_overlap(o, b)
                    rec[v]["nearest_base_image"] = defect_to_base(o, b)
    rec["block_split"] = {}
    for v in SPLIT:
        o = base[v]
        role, moved = roles(o["ids"], o["phash"], v)
        blocks, guard = SPLIT[v]
        rec["block_split"][v] = {
            "folds": FOLDS, "blocks_per_fold": blocks, "guard": guard, "near_duplicates_moved_to_guard": moved,
            "images_per_fold": [{n: int((role[f] == k).sum()) for k, n in enumerate(("train", "test", "guard"))}
                                for f in range(FOLDS)],
            "nearest_neighbour_reader": split_effect(o["ids"], o["emb"], role)}
        if v != "DCID-512-7":
            rec[v].update({"near_duplicates_phash": near_duplicates(o["ids"], o["phash"]),
                           "proximity_embedding": proximity(o["ids"], o["emb"]),
                           "lag_similarity": lag_similarity(o["ids"], o["emb"]),
                           "alignment": alignment(o["ids"], o["emb"], within=20)})
    return rec


def study(cache: Path, out: Path) -> None:
    import json
    rec = measure(cache)
    splits = {"schema": "corelog.dcid-splits/v2", "phash_near": PHASH_NEAR,
              "reading": "variants[v].classes[class][published side][fold][file index - first_index[side]]: T train, E test, "
                         "G guard (in neither side), - not in the archive readable",
              "variants": {}}
    for v in SPLIT:
        o = load(cache, v)
        splits["variants"][v] = splits_record(o["ids"], roles(o["ids"], o["phash"], v)[0], v)
    out.mkdir(parents=True, exist_ok=True)
    for name, doc in (("measure.json", rec), ("splits.json", splits)):
        (out / name).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rec["block_split"], indent=1, ensure_ascii=False))
