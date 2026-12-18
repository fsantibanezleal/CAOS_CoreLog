"""S-SEQ: the synthetic sequence lane (SDD Cases; DL-010, DL-012): the generator's trays with their exact contacts,
grouped by hole.

A hole is drilled through one lithology suite of the tray generator (`frontend/src/cv/tray.ts`, the page's own; the
three suites of the synthetic lane: porphyry, sedimentary, volcanic) and photographed under one image quality (clean,
shadow or wet, cycled over the holes of a suite). It is TRAYS trays of CHANNELS channels each; the channels follow each
other down the hole. Channels are rendered HEIGHT pixels high and WIDTH long (`gen_holes.mjs`), so a window is a
HEIGHT x HEIGHT square, the ladder's input size, read along each channel every STRIDE pixels; windows never cross a
channel. The label of a window is the generator's lithology at its centre column, so the contacts of the window sequence
are exact by construction (the continuous contact lies within half a stride of the boundary between two windows).

Folds: five, grouped by hole and balanced by suite (hole j of a suite is in fold j mod 5); per fold the test holes are
the fold's, the validation holes the next fold's, the training holes the other three folds'. No hole is in two roles.

Inputs of the sequence methods: the penultimate features of the best ladder family's seed-0 network trained on the
published split of DCID-512-7 (`train.py` saves its weights), which never saw a generated tray. The crop classifier of
the baselines is a multinomial logistic regression on those features fitted to the training holes' windows (its
regularisation chosen on the validation holes), since the generator's lithologies are not DCID's classes; BS-2 is
trained on spans of the training holes. Validation and test sequences are whole holes.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from pipeline.ladder import sequences as Q
from pipeline.ladder import train as T

ROOT = Path(__file__).resolve().parents[3]
FRONTEND = ROOT / "frontend"
SUITES = ("porphyry", "sedimentary", "volcanic")
QUALITIES = ("clean", "shadow", "wet")
HOLES_PER_SUITE = 20
TRAYS, CHANNELS = 3, 4
HEIGHT, WIDTH, STRIDE = 224, 1792, 56
LITHOLOGIES = ("granite", "basalt", "sandstone", "limestone", "schist", "ore")   # types.ts LITHOLOGIES
FOLDS = 5
LADDER_SPLIT = ("DCID-512-7", "published")
TRAIN_SPANS = {"n": 600, "length": (40, 120)}
C_GRID = (0.01, 0.1, 1.0, 10.0)


def plan() -> dict:
    holes = []
    for si, suite in enumerate(SUITES):
        for j in range(HOLES_PER_SUITE):
            holes.append({"id": f"{suite}-{j:02d}", "suite": suite, "quality": QUALITIES[j % len(QUALITIES)],
                          "seed": 5000 + 100 * si + j, "trays": TRAYS, "channels": CHANNELS, "fold": j % FOLDS})
    return {"width": WIDTH, "height": HEIGHT, "holes": holes}


def directory() -> Path:
    training, _, _ = T.roots()
    return training / "sseq"


def render(procs: int = 6) -> tuple[np.ndarray, dict, dict]:
    """The channel strips of every hole (rendered once, by the page's generator in Node), the truth and the plan."""
    d = directory()
    d.mkdir(parents=True, exist_ok=True)
    out, plan_p, truth_p = d / "strips.u8", d / "plan.json", d / "truth.json"
    p = plan()
    cv = FRONTEND / "src" / "cv"
    p["generator_sha256"] = T.source_hash(Path(__file__).parent.parent / "science" / "gen_holes.mjs", cv / "tray.ts",
                                          cv / "rng.ts", cv / "textures.ts", cv / "types.ts")
    n_strips = sum(h["trays"] * h["channels"] for h in p["holes"])
    if not (out.exists() and truth_p.exists() and plan_p.exists()
            and json.loads(plan_p.read_text(encoding="utf-8")) == p):
        # the plan is the key of the strips and the truth: put in place last (strips, then truth, then plan), so a render
        # cut off at any step leaves the old key or none, never a new key over old data (re-review 2026-12-18, N3)
        plan_tmp, truth_tmp = plan_p.with_suffix(".json.tmp"), truth_p.with_suffix(".json.tmp")
        plan_tmp.write_text(json.dumps(p), encoding="utf-8")
        tmp = out.with_suffix(".tmp")
        np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n_strips, HEIGHT, WIDTH, 3)).flush()
        t0 = time.time()
        n = len(p["holes"])
        step = -(-n // procs)
        starts = list(range(0, n, step))
        jobs = [subprocess.Popen(["node", "--import", "tsx", "../data-pipeline/pipeline/science/gen_holes.mjs",
                                  str(plan_tmp), str(tmp), str(s), str(min(s + step, n))], cwd=FRONTEND)
                for s in starts]
        if any(j.wait(timeout=6 * 3600) != 0 for j in jobs):
            raise RuntimeError("rendering the S-SEQ holes failed")
        truth: dict = {}
        for s in starts:
            part = Path(f"{tmp}.truth-{s}.json")
            truth.update(json.loads(part.read_text(encoding="utf-8")))
            part.unlink()
        truth_tmp.write_text(json.dumps(truth), encoding="utf-8")
        os.replace(tmp, out)
        os.replace(truth_tmp, truth_p)
        os.replace(plan_tmp, plan_p)
        print(f"S-SEQ: {n} holes, {n_strips} channels in {time.time() - t0:.0f} s", flush=True)
    strips = np.memmap(out, dtype=np.uint8, mode="r", shape=(n_strips, HEIGHT, WIDTH, 3))
    return strips, json.loads(truth_p.read_text(encoding="utf-8")), p


def centres() -> np.ndarray:
    return np.arange(HEIGHT // 2, WIDTH - HEIGHT // 2 + 1, STRIDE)


def windows(truth: dict, p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Every window: its strip, its left edge, its label; and the window indices of each hole, in hole order."""
    pos = {name: k for k, name in enumerate(LITHOLOGIES)}
    strip_of, x0_of, label, holes = [], [], [], []
    s = 0
    for h in p["holes"]:
        mine = []
        for segs in truth[h["id"]]:
            for c in centres():
                lit = next(g["litho"] for g in segs if g["x0"] <= c < g["x1"])
                mine.append(len(label))
                strip_of.append(s)
                x0_of.append(int(c) - HEIGHT // 2)
                label.append(pos[lit])
            s += 1
        holes.append(np.array(mine))
    return np.array(strip_of), np.array(x0_of), np.array(label), holes


class WindowView:
    """Indexable like a crop cache: view[idx] is the uint8 windows [len(idx), HEIGHT, HEIGHT, 3]."""

    def __init__(self, strips: np.ndarray, strip_of: np.ndarray, x0_of: np.ndarray):
        self.strips, self.strip_of, self.x0_of = strips, strip_of, x0_of

    def __getitem__(self, idx):
        return np.stack([self.strips[self.strip_of[i], :, self.x0_of[i]:self.x0_of[i] + HEIGHT] for i in idx])

    def __len__(self) -> int:
        return len(self.strip_of)


def embed(family: str, view: WindowView) -> np.ndarray:
    """Penultimate features of the family's seed-0 network on DCID-512-7's published split, for every window."""
    import torch

    from pipeline.ladder import models
    d = directory()
    cache, key_p = d / f"features-{family}.npy", d / f"features-{family}.json"
    _, _, weights = T.roots()
    variant, split = LADDER_SPLIT
    w_p = weights / f"{T.run_name(family, variant, split, 0)}.pt"
    # the features are current only for these weights and these strips (review F11)
    key = {"weights_sha256": T.source_hash(w_p), "plan_sha256": T.source_hash(d / "plan.json"), "windows": len(view)}
    if cache.exists() and key_p.exists() and json.loads(key_p.read_text(encoding="utf-8")) == key:
        return np.load(cache)
    sd = torch.load(w_p, map_location="cuda")
    n_c = sd["head.weight"].shape[0]
    net = models.build(family, n_c).cuda().to(memory_format=torch.channels_last)
    net.load_state_dict(sd)
    _, f = T.infer(net, view, np.arange(len(view)), batch=128)
    np.save(cache, f)
    key_p.write_text(json.dumps(key), encoding="utf-8")
    del net
    torch.cuda.empty_cache()
    return f


def sequences_of(holes: list[np.ndarray], label: np.ndarray, which: list[int]) -> list[Q.Sequence]:
    out = []
    for h in which:
        idx = holes[h]
        lab = label[idx]
        out.append(Q.Sequence(idx=idx, label=lab, contacts=np.flatnonzero(lab[1:] != lab[:-1]) + 1))
    return out


def spans(holes: list[np.ndarray], label: np.ndarray, which: list[int], seed: int) -> list[Q.Sequence]:
    """Training spans: random contiguous stretches of the training holes."""
    rng = np.random.default_rng(seed)
    lo, hi = TRAIN_SPANS["length"]
    out = []
    for _ in range(TRAIN_SPANS["n"]):
        idx = holes[which[rng.integers(len(which))]]
        n = int(rng.integers(lo, hi + 1))
        a = int(rng.integers(0, len(idx) - n + 1))
        sub = idx[a:a + n]
        lab = label[sub]
        out.append(Q.Sequence(idx=sub, label=lab, contacts=np.flatnonzero(lab[1:] != lab[:-1]) + 1))
    return out


def crop_classifier(feats: np.ndarray, label: np.ndarray, train: np.ndarray, val: np.ndarray):
    """Logistic regression on standardised features; C chosen on the validation windows. Returns a function giving
    class probabilities over all LITHOLOGIES, and the chosen C."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(feats[train])
    xt, xv = sc.transform(feats[train]), sc.transform(feats[val])
    best = None
    for c in C_GRID:
        m = LogisticRegression(C=c, max_iter=2000).fit(xt, label[train])
        acc = float((m.predict(xv) == label[val]).mean())
        if best is None or acc > best[0]:
            best = (acc, c, m)
    _, c, m = best
    n = len(LITHOLOGIES)

    def proba(idx: np.ndarray) -> np.ndarray:
        p = np.full((len(idx), n), 1e-6)
        p[:, m.classes_] = m.predict_proba(sc.transform(feats[idx]))
        return p / p.sum(1, keepdims=True)

    return proba, c


def fold_data(family: str, fold: int) -> dict:
    strips, truth, p = render()
    strip_of, x0_of, label, holes = windows(truth, p)
    feats = embed(family, WindowView(strips, strip_of, x0_of)).astype(np.float32)
    folds = np.array([h["fold"] for h in p["holes"]])
    test_h = [int(k) for k in np.flatnonzero(folds == fold)]
    val_h = [int(k) for k in np.flatnonzero(folds == (fold + 1) % FOLDS)]
    train_h = [int(k) for k in np.flatnonzero((folds != fold) & (folds != (fold + 1) % FOLDS))]
    cat = lambda hs: np.concatenate([holes[h] for h in hs])                     # noqa: E731
    proba, c = crop_classifier(feats, label, cat(train_h), cat(val_h))
    prior = np.bincount(label[cat(train_h)], minlength=len(LITHOLOGIES)) / len(cat(train_h))
    return {"feats": feats, "label": label, "proba": proba, "C": c, "prior": np.clip(prior, 1e-6, None),
            "seqs": {"train": spans(holes, label, train_h, seed=fold),
                     "val": sequences_of(holes, label, val_h), "test": sequences_of(holes, label, test_h)},
            "test_holes": [p["holes"][h] for h in test_h]}
