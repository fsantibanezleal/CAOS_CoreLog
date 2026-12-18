"""Fine-tuning runs of the ladder (L-3 to L-6) on the committed splits, one run per (family, variant, split, seed).

A run trains on every training image of its split (``split.roles``: the block folds, or DCID's published sides), less
the validation block and its guard, which are stated in the manifest; it chooses nothing on the test side. It then
writes, per run:

- the logits on the validation block, the test side (clean), the test side under the article's combined lighting change
  (R-LIGHT) and the defect set of the variant (R-DEFECT, less its images byte-identical to a base image), in
  ``<data root>/corelog/ladder/runs/<run>.npz``, with the penultimate features for seed 0;
- the weights for seed 0 in ``<models root>/corelog/ladder/<run>.pt`` (every run records its weights' hash);
- the manifest ``data/derived/ladder/runs/<run>.json`` (``corelog.train-manifest/v1``), written last, so a run without
  a manifest is not recorded and is run again.

The label-permutation null is the same recipe with the training labels permuted (seed 0 of every split). The learning
rate is chosen per family on the validation block of DCID-512-35 fold 0, seed 0 (``select``), and reused everywhere.

Usage (precompute venv, workstation GPU; never CI):
    python -m pipeline.ladder.train select --family resnet50
    python -m pipeline.ladder.train runs --family resnet50 --variants DCID-512-7 DCID-512-35
Roots: ``CORELOG_TRAINING`` (the crop cache), ``CORELOG_DATA`` (outputs), ``CORELOG_MODELS`` (weights).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from pipeline.ladder import split as S
from pipeline.ladder.cache import load as load_cache

ROOT = Path(__file__).resolve().parents[3]
MANIFESTS = ROOT / "data" / "derived" / "ladder" / "runs"
SELECTION = ROOT / "data" / "derived" / "ladder" / "selection"
VARIANTS = ("DCID-512-7", "DCID-512-35")
NOISE = {"DCID-512-7": "noise-512-7", "DCID-512-35": "noise-512-35"}
SPLITS = tuple(f"block-{f}" for f in range(5)) + ("published",)
SEEDS = (0, 1, 2)
SELECT_ON = ("DCID-512-35", "block-0", 0)
RECIPE = {"epochs": 8, "batch": 64, "optimizer": "AdamW", "weight_decay": 0.05, "warmup_fraction": 0.05,
          "schedule": "linear warmup then cosine to zero", "precision": "bf16 autocast, channels_last",
          "loss": "cross-entropy, no label smoothing"}
LR_GRID = {"default": (1e-4, 3e-4, 1e-3), "lora": (3e-4, 1e-3, 3e-3)}
AUGMENT = ("per image: a random quarter-turn rotation, a horizontal flip with probability 0.5, and a crop of area "
           "U(0.5, 1) and aspect ratio log-U(3/4, 4/3) resized back to 224 px (one bilinear resample, reflected border)")
LIGHT = {"source": "Li et al. 2025, Petroleum Science 22:3207-3228, doi:10.1016/j.petsci.2025.04.013, section 5.2 and "
                   "Fig. 20 (the Combination setting)",
         "brightness": [0.5, 1.5], "contrast": [0.5, 1.5], "saturation": [0.5, 1.5], "hue": [-0.1, 0.1],
         "implementation": "torchvision.transforms.v2.functional adjust_brightness, adjust_contrast, "
                           "adjust_saturation, adjust_hue, per image, in a random order, factors uniform in the "
                           "ranges, drawn once per variant from seed 20250413, rounded to uint8 and cached "
                           "(pipeline/ladder/light.py); every method reads the same images"}
LIGHT_SEED = 20250413


def run_name(family: str, variant: str, split: str, seed: int, null: bool = False, lr: float | None = None) -> str:
    return f"{family}__{variant}__{split}__s{seed}" + ("__null" if null else "") + (f"__lr{lr:g}" if lr else "")


def roots() -> tuple[Path, Path, Path]:
    t, d, m = (os.environ.get(k) for k in ("CORELOG_TRAINING", "CORELOG_DATA", "CORELOG_MODELS"))
    if not (t and d and m):
        raise SystemExit("set CORELOG_TRAINING, CORELOG_DATA and CORELOG_MODELS (the training, data and models roots)")
    return Path(t), Path(d) / "corelog" / "ladder" / "runs", Path(m) / "corelog" / "ladder"


def software() -> dict:
    import timm
    import torch
    import torchvision
    try:
        import peft
        pv = peft.__version__
    except ImportError:
        pv = None
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        drv = None
    return {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "timm": timm.__version__, "peft": pv, "numpy": np.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "driver": drv}


# --------------------------------------------------------------------------------------------------------- data

class Data:
    """One variant in memory: its crops, layout, the defect set and the R-LIGHT factors."""

    def __init__(self, training: Path, variant: str):
        arr, members = load_cache(training, variant)
        self.x = np.ascontiguousarray(arr)            # ~5.3 GB of uint8 in memory: random batches without disk reads
        self.lay = S.layout(members, variant)
        narr, nmem = load_cache(training, NOISE[variant])
        keep = ~defect_duplicates(variant, nmem)
        self.noise_x = np.ascontiguousarray(narr[keep])
        pos = {c: k for k, c in enumerate(self.lay.classes)}
        self.noise_y = np.array([pos[m.split("/")[3]] for m, k in zip(nmem, keep) if k], dtype=np.int64)
        self.noise_excluded = int((~keep).sum())
        from pipeline.ladder import light
        self.light_x = light.load(training, variant, len(self.x))   # R-LIGHT, read from disk at evaluation only


def defect_duplicates(variant: str, noise_members: list[str]) -> np.ndarray:
    """The defect images whose bytes equal a base image (measure.json byte_overlap_with_base): left out of R-DEFECT."""
    study = Path(os.environ.get("CORELOG_DCID_CACHE", ""))
    fn = np.load(study / f"features-{NOISE[variant]}.npz")
    fb = np.load(study / f"features-{variant}.npz")
    if list(fn["member"]) != list(noise_members):
        raise ValueError("the study's feature cache and the crop cache list the defect images in different orders")
    return np.isin(fn["sha256"], fb["sha256"])


class Batches:
    """Background gathering of uint8 batches from memory into pinned tensors (one thread, a few batches ahead)."""

    def __init__(self, x: np.ndarray, order: np.ndarray, batch: int, drop_last: bool):
        import torch
        self.torch = torch
        ends = range(0, len(order) - (batch - 1 if drop_last else 0), batch)
        self.chunks = [np.sort(order[s:s + batch]) if not drop_last else order[s:s + batch] for s in ends]
        self.x, self.q = x, queue.Queue(maxsize=4)
        self.t = threading.Thread(target=self._fill, daemon=True)
        self.t.start()

    def _fill(self) -> None:
        for c in self.chunks:
            self.q.put((c, self.torch.from_numpy(self.x[c]).pin_memory()))
        self.q.put(None)

    def __iter__(self):
        while (item := self.q.get()) is not None:
            yield item


def to_gpu(u8) -> "torch.Tensor":  # noqa: F821
    import torch
    return u8.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0).contiguous(
        memory_format=torch.channels_last)


def augment(x, gen):
    """AUGMENT, as one affine resample per image."""
    import torch
    import torch.nn.functional as F
    n, dev = x.shape[0], x.device
    k = torch.randint(0, 4, (n,), device=dev, generator=gen)
    flip = torch.rand(n, device=dev, generator=gen) < 0.5
    area = 0.5 + 0.5 * torch.rand(n, device=dev, generator=gen)
    logr = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * np.log(4 / 3)
    w = torch.sqrt(area * torch.exp(logr)).clamp(max=1.0)
    h = torch.sqrt(area / torch.exp(logr)).clamp(max=1.0)
    tx = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * (1 - w)
    ty = (torch.rand(n, device=dev, generator=gen) * 2 - 1) * (1 - h)
    ang = k.float() * (np.pi / 2)
    c, s = torch.cos(ang), torch.sin(ang)
    fx = torch.where(flip, -1.0, 1.0)
    theta = torch.stack([torch.stack([w * c * fx, -w * s, tx], 1), torch.stack([h * s * fx, h * c, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


# ------------------------------------------------------------------------------------------------------- training

def infer(net, x: np.ndarray, idx: np.ndarray, batch: int = 256):
    import torch
    logits, feats = [], []
    net.eval()
    batches = Batches(x, idx, batch, drop_last=False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk, u8 in batches:
            lo, f = net(to_gpu(u8))
            logits.append(lo.float().cpu().numpy())
            feats.append(f.float().cpu().numpy().astype(np.float16))
    # Batches sorts each chunk for read locality; put the outputs back in the order of idx
    order = np.concatenate(batches.chunks)
    perm = np.argsort(order, kind="stable")
    sel = perm[np.searchsorted(order[perm], idx)]
    return np.concatenate(logits)[sel], np.concatenate(feats)[sel]


def fit(family: str, data: Data, split: str, seed: int, lr: float, null: bool, epochs: int, batch: int, log=print,
        keep: list[int] | None = None):
    """Train one network. `keep`: train on these classes only, relabelled 0..len(keep)-1 in that order (the
    held-out-lithology runs of L-8). Returns the network, the roles, the loss curve, the training seconds, the peak GPU
    memory and the training images used."""
    import torch
    import torch.nn.functional as F

    from pipeline.ladder import models
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    lay = data.lay
    role = S.roles(lay, split)
    tr = np.flatnonzero(role == S.TRAIN)
    y_all = lay.label.copy()
    n_out, remap = len(lay.classes), np.arange(len(lay.classes))
    if keep is not None:
        tr = tr[np.isin(y_all[tr], keep)]
        n_out, remap = len(keep), np.full(len(lay.classes), -1)
        remap[keep] = np.arange(len(keep))
    y_train = remap[y_all[tr]]
    if null:
        y_train = np.random.default_rng(seed + 1000).permutation(y_train)
    ylut = np.zeros(len(y_all), dtype=np.int64)
    ylut[tr] = y_train
    net = models.build(family, n_out).cuda().to(memory_format=torch.channels_last)
    params = [p for p in net.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim > 1]
    rest = [p for p in params if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": RECIPE["weight_decay"]},
                             {"params": rest, "weight_decay": 0.0}], lr=lr)
    steps = epochs * (len(tr) // batch)
    warm = max(1, int(RECIPE["warmup_fraction"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, steps - warm))))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    curve = []
    for ep in range(epochs):
        net.train()
        tot, nb = 0.0, 0
        for chunk, u8 in Batches(data.x, rng.permutation(tr), batch, drop_last=True):
            xb = augment(to_gpu(u8), gen)
            yb = torch.from_numpy(ylut[chunk]).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = net(xb)
            loss = F.cross_entropy(lo.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            nb += 1
        curve.append(round(tot / max(nb, 1), 5))
        log(f"  epoch {ep + 1}/{epochs} loss {curve[-1]:.4f} ({time.time() - t0:.0f} s)")
    train_s = time.time() - t0
    return net, role, curve, train_s, torch.cuda.max_memory_allocated() / 2 ** 20, tr


def run(family: str, data: Data, split: str, seed: int, lr: float, null: bool, epochs: int, batch: int,
        outputs: Path, weights: Path, name: str, extra: dict | None = None, log=print) -> dict:
    import torch

    from pipeline.ladder import models
    t0 = time.time()
    net, role, curve, train_s, peak, tr = fit(family, data, split, seed, lr, null, epochs, batch, log)
    lay = data.lay
    val, test = np.flatnonzero(role == S.VAL), np.flatnonzero(role == S.TEST)
    keep_f = seed == 0 and not null
    out = {"val_idx": val, "test_idx": test}
    out["val_logits"], fv = infer(net, data.x, val)
    out["test_logits"], ft = infer(net, data.x, test)
    if not null:
        out["light_logits"], _ = infer(net, data.light_x, test)
        out["defect_logits"], fd = infer(net, data.noise_x, np.arange(len(data.noise_x)))
        if keep_f:
            _, ftr = infer(net, data.x, tr)
            out.update(f_train=ftr, train_idx=tr, f_val=fv, f_test=ft, f_defect=fd)
    outputs.mkdir(parents=True, exist_ok=True)
    tmp = outputs / f"{name}.tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, outputs / f"{name}.npz")
    sd = net.state_dict()
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().cpu().numpy().tobytes())
    if keep_f:
        weights.mkdir(parents=True, exist_ok=True)
        torch.save(sd, weights / f"{name}.pt")
    fam = models.FAMILIES[family]
    counts = {r: np.bincount(lay.label[role == code], minlength=len(lay.classes)).tolist()
              for r, code in (("train", S.TRAIN), ("validation", S.VAL), ("test", S.TEST))}
    excluded = {r: int((role == code).sum()) for r, code in (("guard", S.GUARD), ("validation_guard", S.VAL_GUARD))}
    man = {
        "schema": "corelog.train-manifest/v1", "run": name, "method": family, "ladder_id": fam.ladder_id,
        "method_name": fam.name, "variant": data.lay.variant, "split": split, "seed": seed, "null": null,
        "classes": lay.classes, "counts_per_class": counts, "excluded": excluded,
        "subset_reason": "the validation block and its guard are taken from the training side (SDD Statistics: "
                         "hyperparameters and the temperature are chosen on it only); the guard images of the block "
                         "split are in neither side by construction",
        "defect_set": {"variant": NOISE[data.lay.variant], "n": int(len(data.noise_x)),
                       "excluded_byte_identical_to_base": data.noise_excluded} if not null else None,
        "light": {**LIGHT, "input": "cache"} if not null else None,
        "preprocessing": {"input": "224 px crops from crops224-<variant> (PIL bicubic from 512 px), RGB in [0, 1], "
                                   "normalised with the ImageNet mean and std", "augment": AUGMENT},
        "hyperparameters": {**RECIPE, "epochs": epochs, "batch": batch, "lr": lr, "weights": fam.weights,
                            **({"lora": models.LORA} if fam.lora else {})},
        "loss_curve": curve, "software": software(), "wall_seconds": round(time.time() - t0, 1),
        "train_seconds": round(train_s, 1), "peak_gpu_mb": round(peak, 1), "splits_sha256": S.splits_sha256(),
        "weights_sha256": h.hexdigest(), "weights_saved": keep_f,
        "outputs": f"<data root>/corelog/ladder/runs/{name}.npz",
        **(extra or {}),
    }
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{name}.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    del net
    torch.cuda.empty_cache()
    return man


def val_macro_f1(outputs: Path, name: str, data: Data) -> float:
    from pipeline.ladder.metrics import confusion, macro_f1
    z = np.load(outputs / f"{name}.npz")
    y = data.lay.label[z["val_idx"]]
    return macro_f1(confusion(y, z["val_logits"].argmax(1), len(data.lay.classes)))


def select(family: str, epochs: int, batch: int) -> dict:
    from pipeline.ladder import models
    training, outputs, weights = roots()
    variant, split, seed = SELECT_ON
    data = Data(training, variant)
    grid = LR_GRID["lora" if models.FAMILIES[family].lora else "default"]
    scores = {}
    for lr in grid:
        name = run_name(family, variant, split, seed, lr=lr)
        if not (MANIFESTS / f"{name}.json").exists():
            print(f"{name}", flush=True)
            run(family, data, split, seed, lr, False, epochs, batch, outputs, weights, name,
                extra={"selection_run": True})
        scores[f"{lr:g}"] = round(val_macro_f1(outputs, name, data), 6)
    best = max(grid, key=lambda lr: scores[f"{lr:g}"])
    rec = {"family": family, "on": {"variant": variant, "split": split, "seed": seed},
           "criterion": "macro-F1 on the validation block", "grid": scores, "lr": best, "epochs": epochs,
           "batch": batch}
    SELECTION.mkdir(parents=True, exist_ok=True)
    (SELECTION / f"{family}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec), flush=True)
    return rec


def runs(family: str, variants: list[str], splits: list[str], seeds: list[int], nulls: bool) -> None:
    training, outputs, weights = roots()
    sel = json.loads((SELECTION / f"{family}.json").read_text(encoding="utf-8"))
    lr, epochs, batch = sel["lr"], sel["epochs"], sel["batch"]
    for variant in variants:
        data = None
        jobs = [(s, sd, False) for s in splits for sd in seeds] + ([(s, 0, True) for s in splits] if nulls else [])
        for split, seed, null in jobs:
            name = run_name(family, variant, split, seed, null)
            if (MANIFESTS / f"{name}.json").exists():
                continue
            src = run_name(family, variant, split, seed, lr=lr)
            if not null and (MANIFESTS / f"{src}.json").exists():   # the selection run of this cell, reused as is
                shutil.copyfile(outputs / f"{src}.npz", outputs / f"{name}.npz")
                if (weights / f"{src}.pt").exists():
                    shutil.copyfile(weights / f"{src}.pt", weights / f"{name}.pt")
                man = json.loads((MANIFESTS / f"{src}.json").read_text(encoding="utf-8"))
                man.update(run=name, outputs=f"<data root>/corelog/ladder/runs/{name}.npz", selection_run=False,
                           reused_from=src)
                (MANIFESTS / f"{name}.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
                continue
            if data is None:
                data = Data(training, variant)
            print(name, flush=True)
            run(family, data, split, seed, lr, null, epochs, batch, outputs, weights, name)


def relight() -> None:
    """Re-score R-LIGHT from the cached lit crops for the runs scored before the cache existed (the first selection
    runs; seed 0, so their weights are saved), so every run reads the same uint8 images."""
    import torch

    from pipeline.ladder import models
    training, outputs, weights = roots()
    data: dict = {}
    for p in sorted(MANIFESTS.glob("*.json")):
        man = json.loads(p.read_text(encoding="utf-8"))
        if man.get("light") is None or man["light"].get("input") == "cache" or man["method"] not in models.FAMILIES:
            continue
        if not man["weights_saved"]:
            raise SystemExit(f"{man['run']}: scored without the lit cache and its weights are not saved; run it again")
        v = man["variant"]
        if v not in data:
            data = {v: Data(training, v)}
        d = data[v]
        net = models.build(man["method"], len(man["classes"])).cuda().to(memory_format=torch.channels_last)
        net.load_state_dict(torch.load(weights / f"{man['run']}.pt", map_location="cuda"))
        z = dict(np.load(outputs / f"{man['run']}.npz"))
        z["light_logits"], _ = infer(net, d.light_x, z["test_idx"])
        np.savez(outputs / f"{man['run']}.tmp.npz", **z)
        os.replace(outputs / f"{man['run']}.tmp.npz", outputs / f"{man['run']}.npz")
        man["light"] = {**LIGHT, "input": "cache"}
        p.write_text(json.dumps(man, indent=1), encoding="utf-8")
        print(f"{man['run']}: R-LIGHT re-scored from the lit cache", flush=True)
        del net
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--family", required=True)
    s.add_argument("--epochs", type=int, default=RECIPE["epochs"])
    s.add_argument("--batch", type=int, default=RECIPE["batch"])
    r = sub.add_parser("runs")
    r.add_argument("--family", required=True)
    r.add_argument("--variants", nargs="*", default=list(VARIANTS))
    r.add_argument("--splits", nargs="*", default=list(SPLITS))
    r.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    r.add_argument("--no-nulls", action="store_true")
    sub.add_parser("relight")
    a = ap.parse_args(argv)
    if a.cmd == "select":
        select(a.family, a.epochs, a.batch)
    elif a.cmd == "relight":
        relight()
    else:
        runs(a.family, a.variants, a.splits, a.seeds, not a.no_nulls)


if __name__ == "__main__":
    main()
