"""L-8: out-of-distribution scores on the features of the best ladder family, on three families of novel images.

Scores (higher means more novel), each on the penultimate feature ``f`` or the logits of one trained network:

- Mahalanobis (Lee et al. 2018, arXiv:1807.03888): the smallest squared Mahalanobis distance to a class mean, with the
  class means and one tied covariance estimated on the run's training images (a ridge of 1e-6 times the mean variance);
- energy (Liu et al. 2020, arXiv:2010.03759): minus the log-sum-exp of the logits;
- k-nearest-neighbour distance (Sun et al. 2022, arXiv:2204.06507): the distance of the L2-normalised feature to its
  50th nearest L2-normalised training feature.

Families, with the known images always the clean test side of the same split:

- ``held_out_lithologies`` (R-UNKNOWN): DCID-512-35, fold 0; the 35 classes in five groups of seven by class number
  (group g holds the classes whose number n has (n - 1) mod 5 = g); five networks, each trained without one group,
  must flag that group's test images;
- ``defect_sets`` (R-DEFECT): the seed-0 network of every block fold of both variants against the variant's defect set;
- ``non_core``: the same networks against the Describable Textures Dataset (Cimpoi et al. 2014, 5,640 images in 47
  texture classes, each centre-cropped to a square and resized to 224 px).

AUROC, AUPR (novel images positive) and the false-positive rate at 95 percent true-positive rate, per network; the
family's row is the mean over its networks. Writes ``data/derived/ladder/ood.json``; the record builder copies it into
``results.json``.

Usage (precompute venv, workstation GPU):
    python -m pipeline.ladder.ood dtd --dtd <data root>/dtd/dtd/images
    python -m pipeline.ladder.ood heldout --family <best family>
    python -m pipeline.ladder.ood score --family <best family>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from pipeline.ladder import metrics as M
from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import SIZE
from pipeline.ladder.cache import load as load_cache

ROOT = Path(__file__).resolve().parents[3]
OOD_JSON = ROOT / "data" / "derived" / "ladder" / "ood.json"
OOD_RUNS = ROOT / "data" / "derived" / "ladder" / "ood-runs"
GROUPS = 5
K_NN = 50
DTD_NOTE = ("Describable Textures Dataset r1.0.1 (Cimpoi et al. 2014, CVPR, doi:10.1109/CVPR.2014.461), "
            "https://www.robots.ox.ac.uk/~vgg/data/dtd/, archive SHA-256 "
            "e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205; scores only, no image is kept here")


# ---------------------------------------------------------------------------------------------------- non-core set

def dtd_cache(images: Path, training: Path) -> None:
    from PIL import Image
    files = sorted(p for p in images.rglob("*.jpg"))
    dest = training / f"crops{SIZE}-dtd.u8"
    arr = np.memmap(dest.with_suffix(".tmp"), dtype=np.uint8, mode="w+", shape=(len(files), SIZE, SIZE, 3))
    for k, p in enumerate(files):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE),
                                                                                           Image.BICUBIC)
        arr[k] = np.asarray(im, dtype=np.uint8)
    arr.flush()
    del arr
    os.replace(dest.with_suffix(".tmp"), dest)
    (training / f"crops{SIZE}-dtd.json").write_text(json.dumps(
        {"source": DTD_NOTE, "member": [str(p.relative_to(images)).replace("\\", "/") for p in files]}),
        encoding="utf-8")
    print(f"dtd: {len(files)} crops", flush=True)


def load_dtd(training: Path) -> np.ndarray:
    meta = json.loads((training / f"crops{SIZE}-dtd.json").read_text(encoding="utf-8"))
    return np.array(np.memmap(training / f"crops{SIZE}-dtd.u8", dtype=np.uint8, mode="r",
                              shape=(len(meta["member"]), SIZE, SIZE, 3)))


# --------------------------------------------------------------------------------------------------------- scores

def mahalanobis(f_train: np.ndarray, y_train: np.ndarray, f: np.ndarray) -> np.ndarray:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.from_numpy(f_train.astype(np.float64)).to(dev)
    y = torch.from_numpy(np.asarray(y_train)).to(dev)
    classes = torch.unique(y)
    mu = torch.stack([x[y == c].mean(0) for c in classes])
    xc = x - mu[torch.searchsorted(classes, y)]
    cov = xc.T @ xc / len(x)
    cov += torch.eye(cov.shape[0], device=dev, dtype=cov.dtype) * 1e-6 * torch.diagonal(cov).mean()
    prec = torch.linalg.inv(cov)
    q = torch.from_numpy(f.astype(np.float64)).to(dev)
    out = []
    for s in range(0, len(q), 4096):
        d = q[s:s + 4096, None, :] - mu[None]
        out.append(torch.einsum("ncd,de,nce->nc", d, prec, d).min(1).values.cpu().numpy())
    return np.concatenate(out)


def energy(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    m = z.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(z - m).sum(1)))


def knn(f_train: np.ndarray, f: np.ndarray, k: int = K_NN) -> np.ndarray:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.nn.functional.normalize(torch.from_numpy(f_train.astype(np.float32)).to(dev), dim=1)
    out = []
    for s in range(0, len(f), 2048):
        b = torch.nn.functional.normalize(torch.from_numpy(f[s:s + 2048].astype(np.float32)).to(dev), dim=1)
        sim = b @ a.T
        out.append(torch.sqrt(torch.clamp(2 - 2 * sim.topk(k, dim=1).values[:, -1], min=0)).cpu().numpy())
    return np.concatenate(out)


def score_all(f_train, y_train, known: tuple, novel: tuple) -> dict:
    """known, novel: (f, logits). Returns {score: {auroc, aupr, fpr_at_95_tpr}}."""
    out = {}
    for name, fn in (("mahalanobis", lambda f, lo: mahalanobis(f_train, y_train, f)),
                     ("energy", lambda f, lo: energy(lo)), ("knn", lambda f, lo: knn(f_train, f))):
        a, b = fn(*known), fn(*novel)
        out[name] = {"auroc": round(M.auroc(a, b), 6), "aupr": round(M.aupr(a, b), 6),
                     "fpr_at_95_tpr": round(M.fpr_at_tpr(a, b), 6)}
    return out


# ---------------------------------------------------------------------------------------------------- the families

def groups(classes: list[str]) -> list[list[int]]:
    num = [int(c.split(".", 1)[0]) for c in classes]
    return [[k for k, n in enumerate(num) if (n - 1) % GROUPS == g] for g in range(GROUPS)]


def heldout(family: str) -> None:
    """Train the five held-out-lithology networks (DCID-512-35, fold 0, seed 0) and keep their outputs."""
    import torch
    training, outputs, _ = T.roots()
    sel = T.chosen(family, "DCID-512-35", "block-0")      # the rate chosen on this split's own validation block
    data = T.Data(training, "DCID-512-35")
    OOD_RUNS.mkdir(parents=True, exist_ok=True)
    for g, held in enumerate(groups(data.lay.classes)):
        name = f"{family}__DCID-512-35__block-0__s0__lolo{g}"
        if (OOD_RUNS / f"{name}.json").exists():
            continue
        print(name, flush=True)
        t0 = time.time()
        keep = [c for c in range(len(data.lay.classes)) if c not in held]
        net, role, curve, train_s, peak, tr = T.fit(family, data, "block-0", 0, sel["lr"], False, sel["epochs"],
                                                    sel["batch"], keep=keep)
        test = np.flatnonzero(role == S.TEST)
        lo_tr, f_tr = T.infer(net, data.x, tr)
        lo_te, f_te = T.infer(net, data.x, test)
        np.savez(outputs / f"{name}.npz", train_idx=tr, f_train=f_tr, test_idx=test, test_logits=lo_te, f_test=f_te,
                 keep=np.array(keep), held=np.array(held))
        lay = data.lay
        counts = {"train": np.bincount(lay.label[tr], minlength=len(lay.classes)).tolist(),
                  "validation": np.bincount(lay.label[role == S.VAL], minlength=len(lay.classes)).tolist(),
                  "test": np.bincount(lay.label[test], minlength=len(lay.classes)).tolist()}
        man = {"schema": "corelog.train-manifest/v1", "run": name, "method": family, "ladder_id": "L-8",
               "method_name": f"{family} trained without held-out group {g}", "variant": "DCID-512-35",
               "split": "block-0", "seed": 0, "null": False, "classes": lay.classes, "held_out_classes": held,
               "counts_per_class": counts,
               "excluded": {"guard": int((role == S.GUARD).sum()), "validation_guard": int((role == S.VAL_GUARD).sum())},
               "subset_reason": f"the training images of the held-out group {g} ({len(held)} classes) are left out: "
                                "the network must flag them; the validation block and its guard as in every run",
               "preprocessing": {"augment": T.AUGMENT}, "hyperparameters": {**T.RECIPE, "lr": sel["lr"]},
               "loss_curve": curve, "software": T.software(), "wall_seconds": round(time.time() - t0, 1),
               "train_seconds": round(train_s, 1), "peak_gpu_mb": round(peak, 1),
               "splits_sha256": S.splits_sha256(), "weights_sha256": None, "weights_saved": False,
               "outputs": f"<data root>/corelog/ladder/runs/{name}.npz"}
        (OOD_RUNS / f"{name}.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        del net
        torch.cuda.empty_cache()


def score(family: str) -> dict:
    import torch

    from pipeline.ladder import models
    training, outputs, weights = T.roots()
    dtd = load_dtd(training)
    fam: dict = {"held_out_lithologies": [], "defect_sets": [], "non_core": []}
    # held-out lithologies
    _, members = load_cache(training, "DCID-512-35")
    lay = S.layout(members, "DCID-512-35")
    for g in range(GROUPS):
        name = f"{family}__DCID-512-35__block-0__s0__lolo{g}"
        z = np.load(outputs / f"{name}.npz")
        y_te = lay.label[z["test_idx"]]
        novel = np.isin(y_te, z["held"])
        remap = np.full(len(lay.classes), -1)
        remap[z["keep"]] = np.arange(len(z["keep"]))
        r = score_all(z["f_train"].astype(np.float32), remap[lay.label[z["train_idx"]]],
                      (z["f_test"][~novel].astype(np.float32), z["test_logits"][~novel]),
                      (z["f_test"][novel].astype(np.float32), z["test_logits"][novel]))
        fam["held_out_lithologies"].append({"network": name, "group": g, **r})
    # defect sets and non-core, on the seed-0 network of every block fold of both variants
    for v in T.VARIANTS:
        data = T.Data(training, v)
        for f in range(5):
            name = T.run_name(family, v, f"block-{f}", 0)
            z = np.load(outputs / f"{name}.npz")
            y_tr = data.lay.label[z["train_idx"]]
            f_tr = z["f_train"].astype(np.float32)
            known = (z["f_test"].astype(np.float32), z["test_logits"])
            r = score_all(f_tr, y_tr, known, (z["f_defect"].astype(np.float32), z["defect_logits"]))
            fam["defect_sets"].append({"network": name, **r})
            net = models.build(family, len(data.lay.classes)).cuda().to(memory_format=torch.channels_last)
            net.load_state_dict(torch.load(weights / f"{name}.pt", map_location="cuda"))
            lo_d, f_d = T.infer(net, dtd, np.arange(len(dtd)))
            r = score_all(f_tr, y_tr, known, (f_d.astype(np.float32), lo_d))
            fam["non_core"].append({"network": name, **r})
            del net
            torch.cuda.empty_cache()
    out = {"schema": "corelog.ood-ladder/v1", "backbone": family, "scores": {"mahalanobis": "Lee et al. 2018, arXiv:1807.03888, tied covariance",
                                          "energy": "Liu et al. 2020, arXiv:2010.03759, T = 1",
                                          "knn": f"Sun et al. 2022, arXiv:2204.06507, k = {K_NN}"},
           "non_core_source": DTD_NOTE, "families": {}}
    for k, rows in fam.items():
        out["families"][k] = {s: {m: round(float(np.mean([r[s][m] for r in rows])), 6)
                                  for m in ("auroc", "aupr", "fpr_at_95_tpr")} for s in ("mahalanobis", "energy", "knn")}
        out["families"][k]["networks"] = rows
    OOD_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: {s: v[s] for s in ("mahalanobis", "energy", "knn")} for k, v in out["families"].items()}),
          flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dtd")
    d.add_argument("--dtd", type=Path, required=True)
    for c in ("heldout", "score"):
        sub.add_parser(c).add_argument("--family", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "dtd":
        dtd_cache(a.dtd, Path(os.environ["CORELOG_TRAINING"]))
    elif a.cmd == "heldout":
        heldout(a.family)
    else:
        score(a.family)


if __name__ == "__main__":
    main()
