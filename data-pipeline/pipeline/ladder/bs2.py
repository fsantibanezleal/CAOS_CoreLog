"""BS-2: contact localisation along the hole from core-tray windows (SDD, Beyond the state of the art; L-11; DL-010).

The model is a one-dimensional network over the sequence of window embeddings along the hole: the action-segmentation
family (MS-TCN, Farha and Gall 2019, arXiv:1903.01945) with a boundary branch (ASRF, Ishikawa et al. 2021,
arXiv:2007.06866), here used for lithological contacts. Per position it predicts the class; between positions, the
probability of a contact. Inference cuts the sequence at the contact peaks above a threshold (at least `min_gap` apart)
and gives each interval the class with the largest summed class probability over it (ASRF's refinement).

Inputs are frozen: the penultimate features and the logits of the best ladder family's seed-0 network of each block fold
(`train.py` saves them), so the crop classifier of the baselines and the embeddings of BS-2 come from the same network.
Per fold: training sequences from the training side, validation sequences from the validation block (the baselines'
window and stickiness and BS-2's threshold are chosen there), test sequences from the test blocks; all R-SEQ
(`sequences.build`). The synthetic lane, S-SEQ (`sseq.py`), runs the same comparison on the generator's holes, with
held-out holes for testing, and is recorded with the same shape plus its test holes one by one. Hypothesis H2 is refuted unless BS-2's contact error is lower than the hidden Markov model's
with a paired-bootstrap interval over sequences that excludes zero, at equal or better interval F1.

Usage (precompute venv, GPU): python -m pipeline.ladder.bs2 --family <best family>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pipeline.ladder import metrics as M
from pipeline.ladder import sequences as Q
from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import load as load_cache

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "derived" / "ladder" / "sequence.json"
N_SEQ = {"train": 600, "val": 60, "test": 200}
WIDTHS = (1, 3, 5, 7, 9, 13)
STAY = (0.8, 0.9, 0.95, 0.98, 0.99)
THRESH = (0.3, 0.4, 0.5, 0.6, 0.7)
ARCH = {"hidden": 64, "layers": 8, "stages": 2, "dropout": 0.3, "smooth_weight": 0.15, "boundary_weight": 1.0,
        "epochs": 60, "lr": 5e-4, "batch": 16, "min_gap": 3}


def network(d_in: int, n_classes: int):
    import torch
    from torch import nn

    class Dilated(nn.Module):
        def __init__(self, ch: int, dil: int):
            super().__init__()
            self.conv = nn.Conv1d(ch, ch, 3, padding=dil, dilation=dil)
            self.out = nn.Conv1d(ch, ch, 1)
            self.drop = nn.Dropout(ARCH["dropout"])

        def forward(self, x):
            return x + self.drop(self.out(torch.relu(self.conv(x))))

    class Stage(nn.Module):
        def __init__(self, c_in: int, c_out: int):
            super().__init__()
            self.inp = nn.Conv1d(c_in, ARCH["hidden"], 1)
            self.layers = nn.ModuleList(Dilated(ARCH["hidden"], 2 ** i) for i in range(ARCH["layers"]))
            self.cls = nn.Conv1d(ARCH["hidden"], c_out, 1)

        def forward(self, x):
            h = self.inp(x)
            for layer in self.layers:
                h = layer(h)
            return self.cls(h), h

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = Stage(d_in, n_classes)
            self.refine = nn.ModuleList(Stage(n_classes, n_classes) for _ in range(ARCH["stages"] - 1))
            self.boundary = nn.Conv1d(ARCH["hidden"], 1, 2)   # between positions k-1 and k: length L-1

        def forward(self, x):
            out, h = self.first(x)
            outs = [out]
            for st in self.refine:
                out, _ = st(torch.softmax(out, dim=1))
                outs.append(out)
            return outs, self.boundary(h)[:, 0]

    return Net()


def batches(seqs, feats, rng, batch):
    order = rng.permutation(len(seqs))
    for s in range(0, len(order), batch):
        yield [seqs[i] for i in order[s:s + batch]]


def pad(group, feats, n_classes):
    import torch
    L = max(len(q.idx) for q in group)
    x = np.zeros((len(group), feats.shape[1], L), dtype=np.float32)
    y = np.full((len(group), L), -100, dtype=np.int64)
    b = np.full((len(group), L - 1), -1.0, dtype=np.float32)
    for k, q in enumerate(group):
        n = len(q.idx)
        x[k, :, :n] = feats[q.idx].T
        y[k, :n] = q.label
        b[k, :n - 1] = 0.0
        b[k, q.contacts - 1] = 1.0
    return torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), torch.from_numpy(b).cuda()


def train_model(seqs, feats, n_classes, seed):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = network(feats.shape[1], n_classes).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=ARCH["lr"])
    for _ in range(ARCH["epochs"]):
        net.train()
        for group in batches(seqs, feats, rng, ARCH["batch"]):
            x, y, b = pad(group, feats, n_classes)
            outs, bl = net(x)
            loss = 0.0
            for o in outs:
                loss = loss + F.cross_entropy(o, y, ignore_index=-100)
                lp = F.log_softmax(o, dim=1)
                d = (lp[:, :, 1:] - lp[:, :, :-1].detach()) ** 2          # MS-TCN's truncated smoothing loss
                valid = (y[:, 1:] != -100).unsqueeze(1)
                loss = loss + ARCH["smooth_weight"] * (torch.clamp(d, max=16) * valid).sum() / valid.sum().clamp(min=1)
            mb = b >= 0
            pos = b[mb].sum().clamp(min=1)
            loss = loss + ARCH["boundary_weight"] * F.binary_cross_entropy_with_logits(
                bl[mb], b[mb], pos_weight=(mb.sum() - pos) / pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net


def predict(net, seqs, feats, thresh: float):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for q in seqs:
            x = torch.from_numpy(feats[q.idx].T[None].astype(np.float32)).cuda()
            outs, bl = net(x)
            prob = torch.softmax(outs[-1][0], dim=0).cpu().numpy().T          # [L, C]
            pb = torch.sigmoid(bl[0]).cpu().numpy()                           # [L-1]
            out.append(refine(prob, pb, thresh))
    return out


def refine(prob: np.ndarray, pb: np.ndarray, thresh: float) -> np.ndarray:
    """Cut at contact peaks above `thresh` (local maxima, at least min_gap apart), then one class per interval."""
    cand = [k for k in range(len(pb)) if pb[k] >= thresh and (k == 0 or pb[k] >= pb[k - 1])
            and (k == len(pb) - 1 or pb[k] > pb[k + 1])]
    cuts: list[int] = []
    for k in sorted(cand, key=lambda k: -pb[k]):
        if all(abs(k - c) >= ARCH["min_gap"] for c in cuts):
            cuts.append(k)
    edges = [0] + sorted(c + 1 for c in cuts) + [len(prob)]
    path = np.empty(len(prob), dtype=np.int64)
    for a, b in zip(edges[:-1], edges[1:]):
        path[a:b] = int(prob[a:b].sum(0).argmax())
    return path


def fold_data(family: str, variant: str, fold: int, training: Path, outputs: Path):
    _, members = load_cache(training, variant)
    lay = S.layout(members, variant)
    role = S.roles(lay, f"block-{fold}")
    z = np.load(outputs / f"{T.run_name(family, variant, f'block-{fold}', 0)}.npz")
    n = len(lay.label)
    feats = np.zeros((n, z["f_train"].shape[1]), dtype=np.float32)
    logits = np.zeros((n, len(lay.classes)), dtype=np.float32)
    for part in ("train", "val", "test"):
        feats[z[f"{part}_idx"]] = z[f"f_{part}"].astype(np.float32)
    logits[z["val_idx"]] = z["val_logits"]
    logits[z["test_idx"]] = z["test_logits"]
    seqs = {p: Q.build(lay.label, lay.rank, role, code, N_SEQ[p], seed=100 * fold + k)
            for k, (p, code) in enumerate((("train", S.TRAIN), ("val", S.VAL), ("test", S.TEST)))}
    prior = np.bincount(lay.label[role == S.TRAIN], minlength=len(lay.classes)) / (role == S.TRAIN).sum()
    return lay, feats, logits, seqs, prior


def evaluate(paths, seqs) -> list[dict]:
    return [Q.score(q, p) for q, p in zip(seqs, paths)]


def mean(rows: list[dict]) -> dict:
    return {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0]}


def lane(folds) -> dict:
    """One lane's record: per fold, the baselines' window and stickiness and BS-2's threshold chosen on the validation
    sequences, the four methods scored on the test sequences; H2 by paired bootstrap over all test sequences.
    `folds` yields (fold, n_classes, feats, soft, prior, seqs, extra): `soft(q)` gives the crop classifier's class
    probabilities along sequence q, `extra` is added to the fold's row."""
    per_fold, rows = [], {k: [] for k in ("argmax", "majority", "hmm", "bs2")}
    for fold, n_c, feats, soft, prior, seqs, extra in folds:
        w = max(WIDTHS, key=lambda w: -np.mean([Q.score(q, Q.majority(soft(q).argmax(1), w, n_c))
                                               ["contact_error"] for q in seqs["val"]]))
        p = max(STAY, key=lambda p: -np.mean([Q.score(q, Q.viterbi(soft(q), prior, p))["contact_error"]
                                             for q in seqs["val"]]))
        net = train_model(seqs["train"], feats, n_c, seed=fold)
        vals = {t: np.mean([r["contact_error"] for r in evaluate(predict(net, seqs["val"], feats, t),
                                                                   seqs["val"])]) for t in THRESH}
        t = min(vals, key=vals.get)
        res = {"argmax": evaluate([soft(q).argmax(1) for q in seqs["test"]], seqs["test"]),
               "majority": evaluate([Q.majority(soft(q).argmax(1), w, n_c) for q in seqs["test"]], seqs["test"]),
               "hmm": evaluate([Q.viterbi(soft(q), prior, p) for q in seqs["test"]], seqs["test"]),
               "bs2": evaluate(predict(net, seqs["test"], feats, t), seqs["test"])}
        for k in rows:
            rows[k] += res[k]
        per_fold.append({"fold": fold, "chosen": {"majority_width": w, "hmm_stay": p, "bs2_threshold": t},
                         "n_test_sequences": len(seqs["test"]),
                         "n_test_contacts": int(sum(len(q.contacts) for q in seqs["test"])),
                         **{k: mean(v) for k, v in res.items()}, **extra(res)})
        print(fold, {k: per_fold[-1][k] for k in ("majority", "hmm", "bs2")}, flush=True)
    ce = {k: np.array([r["contact_error"] for r in v]) for k, v in rows.items()}
    f1 = {k: np.array([r["interval_f1"] for r in v]) for k, v in rows.items()}
    # lower is better: the HMM's error minus BS-2's, so a positive interval supports H2
    h2 = M.paired_bootstrap(ce["hmm"], ce["bs2"], n=2000, seed=0)
    h2_maj = M.paired_bootstrap(ce["majority"], ce["bs2"], n=2000, seed=0)
    f1_d = M.paired_bootstrap(f1["bs2"], f1["hmm"], n=2000, seed=0)
    return {"folds": per_fold,
            "mean": {k: mean([f[k] for f in per_fold]) for k in rows},
            "h2": {"hmm_minus_bs2_contact_error": h2, "majority_minus_bs2_contact_error": h2_maj,
                   "bs2_minus_hmm_interval_f1": f1_d,
                   "verdict": "supported" if h2["lo"] > 0 and f1_d["hi"] >= 0 else "refuted",
                   "rule": "refuted unless BS-2's contact error is lower than the hidden Markov model's with a "
                           "paired-bootstrap interval over test sequences that excludes zero, at equal or better "
                           "interval F1 (the F1 difference's interval does not lie below zero)"}}


def real_folds(family: str, variant: str, training: Path, outputs: Path):
    for fold in range(5):
        lay, feats, logits, seqs, prior = fold_data(family, variant, fold, training, outputs)
        yield (fold, len(lay.classes), feats, lambda q, lo=logits: M.softmax(lo[q.idx]), prior, seqs,
               lambda res: {})


def synthetic_folds(family: str):
    from pipeline.ladder import sseq
    for fold in range(sseq.FOLDS):
        d = sseq.fold_data(family, fold)
        holes = d["test_holes"]

        def extra(res, holes=holes, c=d["C"]):
            return {"crop_classifier_C": c,
                    "holes": [{"hole": h["id"], "suite": h["suite"], "quality": h["quality"],
                               **{k: res[k][i] for k in ("majority", "hmm", "bs2")}} for i, h in enumerate(holes)]}
        yield fold, len(sseq.LITHOLOGIES), d["feats"], lambda q, pr=d["proba"]: pr(q.idx), d["prior"], d["seqs"], extra


def run(family: str, lanes: tuple[str, ...] = ("R-SEQ", "S-SEQ")) -> dict:
    from pipeline.ladder import sseq
    training, outputs, _ = T.roots()
    rec = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if rec.get("family") != family:
        rec = {}
    rec.update({"schema": "corelog.sequence/v1", "family": family, "arch": ARCH, "n_sequences": N_SEQ,
                "metrics": {"contact_error": "mean over true contacts of the distance to the nearest predicted "
                                             "contact, in windows",
                            "false_contacts_per_100": "predicted contacts more than 2 windows from every true "
                                                      "contact, per 100 windows",
                            "interval_f1": "segmental F1 at IoU 0.5"}})
    rec.setdefault("variants", {})
    if "R-SEQ" in lanes:
        for variant in T.VARIANTS:
            print("R-SEQ", variant, flush=True)
            rec["variants"][variant] = lane(real_folds(family, variant, training, outputs))
    if "S-SEQ" in lanes:
        print("S-SEQ", flush=True)
        rec["variants"]["S-SEQ"] = lane(synthetic_folds(family))
        rec["synthetic"] = {"suites": sseq.SUITES, "qualities": sseq.QUALITIES, "holes_per_suite": sseq.HOLES_PER_SUITE,
                            "trays": sseq.TRAYS, "channels": sseq.CHANNELS, "window": sseq.HEIGHT,
                            "stride": sseq.STRIDE, "channel_length": sseq.WIDTH, "classes": sseq.LITHOLOGIES,
                            "embedding": {"family": family, "variant": sseq.LADDER_SPLIT[0],
                                          "split": sseq.LADDER_SPLIT[1], "seed": 0},
                            "train_spans": sseq.TRAIN_SPANS, "crop_classifier_C_grid": sseq.C_GRID}
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True)
    ap.add_argument("--lanes", nargs="*", default=["R-SEQ", "S-SEQ"], choices=["R-SEQ", "S-SEQ"])
    a = ap.parse_args(argv)
    if not os.environ.get("CORELOG_TRAINING"):
        raise SystemExit("set CORELOG_TRAINING, CORELOG_DATA and CORELOG_MODELS")
    run(a.family, tuple(a.lanes))


if __name__ == "__main__":
    main()
