"""The sequence lane: R-SEQ, the sequence baselines of L-9 and the contact metrics that BS-2 is judged by.

R-SEQ (SDD Cases): a sequence is a run of intervals; each interval is a run of crops of one class, consecutive in that
class's source sequence, taken from one side of a block fold (the test blocks for evaluation, the training side for
training); two neighbouring intervals have different classes. A contact sits exactly where two intervals meet, so the
truth is exact by construction and the texture is real. No crop is used twice within one set of sequences.

Baselines (L-9), both on a crop classifier's per-crop class probabilities:
- majority smoothing: each position takes the most frequent argmax class in a centred window of width w;
- a hidden Markov model decoded by Viterbi: one state per class, self-transition probability p and the rest spread
  evenly over the other classes, emissions the classifier's probabilities divided by the class prior (a scaled
  likelihood); w and p are chosen on validation sequences by the two-sided contact distance below.

Metrics, per sequence (positions are crops along the sequence; a contact at position k lies between crops k-1 and k):
- contact placement error: for every true contact, the distance to the nearest predicted contact (the sequence length
  when none is predicted), averaged over the true contacts. It is one-sided: a spurious predicted contact costs nothing;
- two-sided contact distance: the sum, over every true contact of its distance to the nearest predicted contact and
  over every predicted contact of its distance to the nearest true one, divided by the number of true contacts (the
  sequence length when exactly one set is empty, zero when both are): the symmetric boundary distance, so a contact
  placed late and a spurious contact both cost, and an added predicted contact adds its non-negative distance and can
  lower the score only by moving closer to a true contact (re-review 2026-12-18, N2: divided by every contact, a path
  that flickers across a boundary scored 0.5 where a clean path one window late scored 1.0). It chooses the baselines'
  and BS-2's settings and decides H2 (review 2026-12-18, F2: with the one-sided error, a path that changes class at
  every position scores 0);
- false contacts per 100 positions: predicted contacts farther than `tol` from every true contact;
- interval F1 at IoU 0.5 (the segmental F1 of action segmentation, Lea et al. 2017): a predicted interval is a hit when
  its class equals a true interval's class and their intersection over union is at least 0.5, each true interval
  matched once.
numpy only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sequence:
    idx: np.ndarray       # [L] crop indices (into the variant's crop cache)
    label: np.ndarray     # [L] true class per position
    contacts: np.ndarray  # positions k where label[k] != label[k-1]


def runs_of(mask_by_rank: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs [lo, hi) of True in a boolean array (positions are ranks of one class)."""
    out, start = [], None
    for k, v in enumerate(mask_by_rank.tolist() + [False]):
        if v and start is None:
            start = k
        elif not v and start is not None:
            out.append((start, k))
            start = None
    return out


def build(label: np.ndarray, rank: np.ndarray, role: np.ndarray, side: int, n_seq: int, seed: int,
          intervals: tuple[int, int] = (3, 8), length: tuple[int, int] = (8, 40)) -> list[Sequence]:
    """`n_seq` sequences from the crops whose role is `side`, as far as the crops last (fewer when they run out)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(label)
    # per class: the crops of this side in source order, cut into stretches of consecutive ranks
    pools: dict[int, list[list[int]]] = {}
    for c in classes:
        mine = np.flatnonzero(label == c)
        order = mine[np.argsort(rank[mine])]
        on = role[order] == side
        pools[int(c)] = [order[lo:hi].tolist() for lo, hi in runs_of(on)]
    out = []
    for _ in range(n_seq):
        k = int(rng.integers(intervals[0], intervals[1] + 1))
        idx, lab, prev = [], [], -1
        for _ in range(k):
            choices = [c for c in pools if c != prev and any(len(s) >= length[0] for s in pools[c])]
            if not choices:
                break
            c = int(rng.choice(choices))
            stretches = [s for s in pools[c] if len(s) >= length[0]]
            s = stretches[int(rng.integers(len(stretches)))]
            n = int(rng.integers(length[0], min(length[1], len(s)) + 1))
            at = int(rng.integers(0, len(s) - n + 1))
            take = s[at:at + n]
            pools[c].remove(s)                       # the crops taken are used once; the rest stay available
            pools[c] += [x for x in (s[:at], s[at + n:]) if x]
            idx += take
            lab += [c] * n
            prev = c
        if len(set(lab)) < 2:
            break
        lab_a = np.array(lab)
        out.append(Sequence(np.array(idx), lab_a, np.flatnonzero(np.diff(lab_a) != 0) + 1))
    return out


# --------------------------------------------------------------------------------------------------- the baselines

def majority(pred: np.ndarray, width: int, n_classes: int) -> np.ndarray:
    """Centred sliding majority of argmax classes (ties to the smaller class index)."""
    if width <= 1:
        return pred.copy()
    half = width // 2
    onehot = np.eye(n_classes, dtype=np.int64)[pred]
    cs = np.vstack([np.zeros((1, n_classes), dtype=np.int64), np.cumsum(onehot, axis=0)])
    lo = np.clip(np.arange(len(pred)) - half, 0, len(pred))
    hi = np.clip(np.arange(len(pred)) + half + 1, 0, len(pred))
    return (cs[hi] - cs[lo]).argmax(axis=1)


def viterbi(prob: np.ndarray, prior: np.ndarray, p_stay: float) -> np.ndarray:
    """The most likely class path under a sticky hidden Markov model with scaled-likelihood emissions."""
    n, c = prob.shape
    log_e = np.log(np.maximum(prob, 1e-12)) - np.log(np.maximum(prior, 1e-12))
    stay, move = np.log(p_stay), np.log((1 - p_stay) / max(c - 1, 1))
    trans = np.full((c, c), move)
    np.fill_diagonal(trans, stay)
    score = np.log(np.maximum(prior, 1e-12)) + log_e[0]
    back = np.zeros((n, c), dtype=np.int64)
    for t in range(1, n):
        cand = score[:, None] + trans
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0) + log_e[t]
    path = np.empty(n, dtype=np.int64)
    path[-1] = int(score.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


# ----------------------------------------------------------------------------------------------------- the metrics

def contacts_of(path: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(path) != 0) + 1


def intervals_of(path: np.ndarray) -> list[tuple[int, int, int]]:
    cuts = np.concatenate([[0], contacts_of(path), [len(path)]])
    return [(int(cuts[i]), int(cuts[i + 1]), int(path[cuts[i]])) for i in range(len(cuts) - 1)]


def contact_error(true_c: np.ndarray, pred_c: np.ndarray, length: int) -> float:
    if len(true_c) == 0:
        return 0.0
    if len(pred_c) == 0:
        return float(length)
    return float(np.abs(true_c[:, None] - pred_c[None, :]).min(axis=1).mean())


def contact_distance(true_c: np.ndarray, pred_c: np.ndarray, length: int) -> float:
    """Symmetric distance between the true and the predicted contacts per true contact: every true contact's distance to
    the nearest predicted one plus every predicted contact's distance to the nearest true one, over the true count."""
    if len(true_c) == 0 and len(pred_c) == 0:
        return 0.0
    if len(true_c) == 0 or len(pred_c) == 0:
        return float(length)
    d = np.abs(true_c[:, None] - pred_c[None, :])
    return float((d.min(axis=1).sum() + d.min(axis=0).sum()) / len(true_c))


def false_contacts_per_100(true_c: np.ndarray, pred_c: np.ndarray, length: int, tol: int = 2) -> float:
    if len(pred_c) == 0:
        return 0.0
    far = np.ones(len(pred_c), dtype=bool) if len(true_c) == 0 else \
        np.abs(pred_c[:, None] - true_c[None, :]).min(axis=1) > tol
    return float(100.0 * far.sum() / length)


def interval_f1(true_path: np.ndarray, pred_path: np.ndarray, iou: float = 0.5) -> float:
    t, p = intervals_of(true_path), intervals_of(pred_path)
    used = np.zeros(len(t), dtype=bool)
    hits = 0
    for a, b, c in p:
        best, best_j = 0.0, -1
        for j, (x, y, d) in enumerate(t):
            if d != c or used[j]:
                continue
            inter = max(0, min(b, y) - max(a, x))
            u = max(b, y) - min(a, x)
            if inter / u > best:
                best, best_j = inter / u, j
        if best >= iou:
            used[best_j] = True
            hits += 1
    prec, rec = hits / max(len(p), 1), hits / max(len(t), 1)
    return 0.0 if hits == 0 else 2 * prec * rec / (prec + rec)


def score(seq: Sequence, pred_path: np.ndarray, tol: int = 2) -> dict:
    pc = contacts_of(pred_path)
    return {"contact_error": round(contact_error(seq.contacts, pc, len(seq.label)), 4),
            "contact_distance": round(contact_distance(seq.contacts, pc, len(seq.label)), 4),
            "false_contacts_per_100": round(false_contacts_per_100(seq.contacts, pc, len(seq.label), tol), 4),
            "interval_f1": round(interval_f1(seq.label, pred_path), 4),
            "accuracy": round(float((pred_path == seq.label).mean()), 4)}
