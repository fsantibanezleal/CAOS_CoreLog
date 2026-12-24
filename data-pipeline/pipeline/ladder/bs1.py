"""BS-1: defect-calibrated generator pretraining with correlation alignment (SDD, Beyond the state of the art; L-10;
DL-009), on DCID-512-7 and its five block folds.

Arms (one network family for all, MobileNetV3-Large from ImageNet weights, the browser candidate of L-6):

- ``imagenet``: the baseline, ImageNet weights fine-tuned on the real labels;
- ``cal_coral``: BS-1, pretrained on calibrated analogues with CORAL to unlabelled real crops, then fine-tuned;
- ``cal``: calibration without CORAL;   ``uncal_coral``: CORAL without calibration;   ``uncal``: neither.

Calibrated analogues are drawn from the measured appearance vectors of the fold's training side and of the defect set's
training side (``bs1_calibrate.py``); uncalibrated ones from wide hand-set ranges around a colour chosen from each class
name (``UNCAL``). Pretraining minimises the cross-entropy on the analogues' classes plus, in the CORAL arms, the CORAL
loss of Sun and Saenko 2016 (arXiv:1607.01719), ||C_s - C_t||_F^2 / (4 d^2), between the penultimate features of an
analogue batch and of a batch of unlabelled real crops of the fold's training side (their labels are never read).
Fine-tuning uses k labelled real crops per class from the training side, k in {0, 10, 100, 1000, all}; the same crops for
every arm at a given fold and seed. Scored on the fold's clean test side, under R-LIGHT, and on the defect set's
published test side (the calibration read only its training side).

H1a is tested per label count by a paired bootstrap of the macro-F1 difference (cal_coral minus imagenet) over the test
images, resampled within each fold, averaged over folds and seeds; refuted if no k <= 100 shows a gain whose interval
excludes zero. H1b: the accuracy drop from clean to R-LIGHT and to the defect test side, cal_coral with all labels
against the best ladder method on the same folds. Each ablation is reported with the same test.

Usage (precompute venv): python -m pipeline.ladder.bs1 prepare   (CPU: calibration and analogues, every fold)
                         python -m pipeline.ladder.bs1 all --ladder-best <method>   (GPU, after the ladder's
                         MobileNetV3-Large selection)
                         python -m pipeline.ladder.bs1 manifests   (CPU: a manifest for every run that has an .npz and
                         none, contract corelog.bs1-run/v1)
                         python -m pipeline.ladder.bs1 gap --folds 0 --seeds 0 1 2   (GPU: the feature gap between
                         generated and real crops per arm, files gap-<fold>-s<seed>.json, read by `analyse`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from pipeline.ladder import metrics as M
from pipeline.ladder import split as S
from pipeline.ladder import train as T
from pipeline.ladder.cache import SIZE
from pipeline.ladder.cache import load as load_cache

ROOT = Path(__file__).resolve().parents[3]
FRONTEND = ROOT / "frontend"
RECORD = ROOT / "data" / "derived" / "ladder" / "bs1.json"
MANIFESTS = ROOT / "data" / "derived" / "ladder" / "bs1-runs"
FAMILY = "mobilenetv3_large"
VARIANT = "DCID-512-7"
PER_CLASS = 2000
LABELS = (0, 10, 100, 1000, "all")
ARMS = ("imagenet", "cal_coral", "cal", "uncal_coral", "uncal")
# the contrasts that credit each part of BS-1: calibration with alignment, alignment alone, calibration alone
ABLATION = (("cal_coral", "uncal_coral"), ("cal_coral", "cal"), ("cal", "uncal"))
LADDER_RESULTS = ROOT / "data" / "derived" / "ladder" / "results.json"
PRETRAIN = {"epochs": 4, "batch": 64, "lr": 1e-3, "coral_weight": 1.0}
FINETUNE = {"min_steps": 300, "epochs": 8, "batch": 64}


def pretrain_seed(fold: int, seed: int) -> int:
    """The seed of the pretraining that a fold's fine-tuning seed starts from: one pretraining per fold and seed."""
    return 100 * fold + seed
# a colour per class chosen from its name alone, and wide ranges around it: the uncalibrated generator
UNCAL = {"1.Red sandstone": (150, 85, 70), "2.Light sandstone": (200, 180, 150), "3.Gray siltstone": (125, 125, 125),
         "4.Mudstone": (100, 95, 90), "5.Granite": (180, 165, 160), "6.Basalt": (75, 75, 80),
         "7.Marble": (215, 215, 210)}
UNCAL_RANGES = {"colour": 40, "contrast": (5, 45), "scale": (1, 16), "coherence": (0, 0.3),
                "sharpness_log": (np.log(0.2), np.log(6.0)), "shading": (0, 0.5), "marks_p": 0.3,
                "marks": (0.005, 0.3)}
FAMILIES = {"1.Red sandstone": "bedded", "2.Light sandstone": "bedded", "3.Gray siltstone": "laminated",
            "4.Mudstone": "massive", "5.Granite": "granular", "6.Basalt": "vesicular", "7.Marble": "veined"}


def uncal_record() -> dict:
    """The uncalibrated arm's settings as the record states them: plain numbers, an interval as [low, high]."""
    ranges = {k: [float(x) for x in v] if isinstance(v, tuple) else float(v) for k, v in UNCAL_RANGES.items()}
    return {"colour": UNCAL, "ranges": ranges}


def dirs() -> tuple[Path, Path, Path]:
    training, outputs, weights = T.roots()
    return training / "bs1", outputs.parent.parent / "bs1", weights.parent / "bs1"


# ------------------------------------------------------------------------------------------------ synthetic sets

def plan(kind: str, fold: int, classes: list[str]) -> dict:
    """The appearance vector and seed of every analogue crop of one set."""
    rng = np.random.default_rng(1000 * fold if kind == "cal" else 1)     # one uncalibrated set for every fold
    items = []
    if kind == "cal":
        _, data, _ = dirs()
        cal = json.loads((data / f"calibration-{fold}.json").read_text(encoding="utf-8"))
        for c in classes:
            clean, defect = np.array(cal["clean"][c]), np.array(cal["defect"][c])
            for _ in range(PER_CLASS):
                src = defect if (len(defect) and rng.random() < cal["defect_share"]) else clean
                items.append({"cls": c, "v": src[rng.integers(len(src))].tolist()})
    else:
        r = UNCAL_RANGES
        for c in classes:
            for _ in range(PER_CLASS):
                col = np.clip(np.array(UNCAL[c]) + rng.uniform(-r["colour"], r["colour"], 3), 5, 250)
                marks = rng.uniform(*r["marks"]) if rng.random() < r["marks_p"] else 0.0
                items.append({"cls": c, "v": [*col.tolist(), rng.uniform(*r["contrast"]), rng.uniform(*r["scale"]),
                                              rng.uniform(*r["coherence"]), rng.uniform(-np.pi, np.pi),
                                              float(np.exp(rng.uniform(*r["sharpness_log"]))),
                                              rng.uniform(*r["shading"]), marks]})
    for it in items:
        it["family"] = FAMILIES[it["cls"]]
        it["seed"] = int(rng.integers(1, 2**31 - 1))
    # the uncalibrated set is one file shared by every fold: a fold number in its plan would re-render it per fold
    return {"size": SIZE, "kind": kind, "fold": fold if kind == "cal" else None, "items": items}


source_hash = T.source_hash


def render(kind: str, fold: int, classes: list[str], procs: int) -> tuple[np.ndarray, np.ndarray]:
    """The analogue crops of one set (rendered once, by the page's own generator in Node) and their labels."""
    train_dir, _, _ = dirs()
    train_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{kind}-{fold}" if kind == "cal" else "uncal"
    out, plan_p = train_dir / f"analogues-{tag}.u8", train_dir / f"analogues-{tag}.json"
    p = plan(kind, fold, classes)
    p["generator_sha256"] = source_hash(FRONTEND / "src" / "cv" / "analogues.ts", FRONTEND / "src" / "cv" / "rng.ts",
                                        ROOT / "data-pipeline" / "pipeline" / "science" / "gen_analogues.mjs")
    if not (plan_p.exists() and out.exists() and json.loads(plan_p.read_text(encoding="utf-8")) == p):
        # the plan is the key of the data: the node jobs read it from a temporary name and it is put in place only after
        # the data is, so a render cut off at any step leaves the old key (or none), never a new key over old data
        # (re-review 2026-12-18, N3)
        plan_tmp = plan_p.with_suffix(".json.tmp")
        plan_tmp.write_text(json.dumps(p), encoding="utf-8")
        n = len(p["items"])
        tmp = out.with_suffix(".tmp")
        np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3)).flush()
        t0 = time.time()
        step = -(-n // procs)
        jobs = [subprocess.Popen(["node", "--import", "tsx", "../data-pipeline/pipeline/science/gen_analogues.mjs",
                                  str(plan_tmp), str(tmp), str(s), str(min(s + step, n))], cwd=FRONTEND)
                for s in range(0, n, step)]
        if any(j.wait(timeout=6 * 3600) != 0 for j in jobs):
            raise RuntimeError(f"rendering {tag} failed")
        os.replace(tmp, out)
        os.replace(plan_tmp, plan_p)
        print(f"analogues {tag}: {n} crops in {time.time() - t0:.0f} s", flush=True)
    p = json.loads(plan_p.read_text(encoding="utf-8"))
    pos = {c: k for k, c in enumerate(classes)}
    y = np.array([pos[it["cls"]] for it in p["items"]], dtype=np.int64)
    return np.memmap(out, dtype=np.uint8, mode="r", shape=(len(y), SIZE, SIZE, 3)), y


# ------------------------------------------------------------------------------------------------ run manifests

RUN_NAME = re.compile(r"^(imagenet|cal_coral|cal|uncal_coral|uncal)__k(\d+|all)__block-([0-4])__s(\d+)$")


def chosen_lr(fold: int) -> float:
    """The learning rate the ladder chose on this fold's own validation block."""
    return T.chosen(FAMILY, VARIANT, f"block-{fold}")["lr"]


def fold_labels(fold: int) -> tuple[np.ndarray, np.ndarray]:
    """The fold's role of every crop and the crops' labels (what `labelled` reads)."""
    training, _, _ = T.roots()
    _, members = load_cache(training, VARIANT)
    lay = S.layout(members, VARIANT)
    return S.roles(lay, f"block-{fold}"), lay.label


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def analogue_plan_sha256(kind: str, fold: int) -> str:
    """The SHA-256 of the plan file of an analogue set (its key, written after the set's data): what a pretraining on
    that set records, so it is reused only for the same set."""
    tag = f"{kind}-{fold}" if kind == "cal" else "uncal"
    return sha256_file(dirs()[0] / f"analogues-{tag}.json")


def pretrain_is_current(w: Path, arm: str, fold: int, seed: int, plan_sha: str) -> bool:
    """Whether the weights file `w` are the pretraining of this arm, fold and seed on the analogue set whose plan hashes
    to `plan_sha`, with today's PRETRAIN settings. A record without the keys (written before they existed) is stale
    (re-review 2026-12-18, N5)."""
    meta_p = w.with_suffix(".json")
    if not (w.exists() and meta_p.exists()):
        return False
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    return (meta.get("plan_sha256") == plan_sha and meta.get("settings") == PRETRAIN
            and meta.get("pretrain_seed") == pretrain_seed(fold, seed))


def output_is_current(name: str, lr: float, pretrain_file: str | None) -> bool:
    """Whether the run's .npz is the result of the fine-tuning asked for now: its `corelog.bs1-run/v1` manifest exists
    and records the same learning rate and, for a pretrained arm, the same pretraining file with the same SHA-256 of
    its weights as the file on disk. No manifest, or a disagreement, means the run is redone (re-review N5)."""
    _, data_dir, w_dir = dirs()
    man_p = MANIFESTS / f"{name}.json"
    if not ((data_dir / f"{name}.npz").exists() and man_p.exists()):
        return False
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if man.get("run") != name or not np.isclose(man.get("lr", -1.0), lr):
        return False
    pre = man.get("pretrain")
    if pretrain_file is None:
        return pre is None
    w = w_dir / pretrain_file
    return bool(pre) and w.exists() and pre.get("weights") == pretrain_file and pre.get("weights_sha256") == sha256_file(w)


def run_manifest(name: str, arm: str, k, fold: int, seed: int, lr: float, steps: int, wall_seconds: float,
                 peak_gpu_mb: float | None, labelled_idx: np.ndarray | None, pretrain_file: str | None,
                 software: dict | None = None, at_run_time: bool = True) -> dict:
    """The manifest of one run (corelog.bs1-run/v1). It hashes the run's .npz, so the .npz is written first; a missing
    .npz raises FileNotFoundError."""
    _, data_dir, w_dir = dirs()
    out_p = data_dir / f"{name}.npz"
    if not out_p.exists():
        raise FileNotFoundError(f"{out_p.name}: a run's manifest is written after its .npz")
    pre = None
    if pretrain_file:
        w = w_dir / pretrain_file
        if not w.exists():
            raise SystemExit(f"{name}: its pretraining {pretrain_file} is not in the weights folder")
        pre = {"weights": pretrain_file, "weights_sha256": sha256_file(w), "pretrain_seed": pretrain_seed(fold, seed)}
    return {"schema": "corelog.bs1-run/v1", "run": name, "arm": arm, "k": k, "fold": fold, "seed": seed,
            "family": FAMILY, "variant": VARIANT, "lr": lr, "pretrain": pre,
            "labelled_sha256": None if labelled_idx is None else hashlib.sha256(
                np.sort(labelled_idx).astype(np.int64).tobytes()).hexdigest(),
            "steps": int(steps), "wall_seconds": round(float(wall_seconds), 1),
            "peak_gpu_mb": None if peak_gpu_mb is None else round(float(peak_gpu_mb), 1),
            "software": software if software is not None else T.software(),
            "outputs": f"<data root>/corelog/bs1/{name}.npz", "outputs_sha256": sha256_file(out_p),
            "written_at_run_time": at_run_time}


def write_manifest(man: dict) -> Path:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    p = MANIFESTS / f"{man['run']}.json"
    p.write_text(json.dumps(man, indent=1), encoding="utf-8")
    return p


PRETRAIN_NAME = re.compile(r"pretrain-(imagenet|cal_coral|cal|uncal_coral|uncal)-(\d+)-s(\d+)$")


def backfill_pretrain() -> int:
    """The reuse keys (`plan_sha256`, `settings`) for every pretraining record written before they existed, so a new
    `bs1 all` keeps those pretrainings and the runs fine-tuned from them. A record is completed only when it shows the
    run it describes is the one asked for now: its own settings equal PRETRAIN, its pretrain seed is this fold's and
    seed's, and the analogue set's plan and data both exist and are no newer than the weights (the set was not rendered
    again after the pretraining read it). Anything else is left stale, to be redone. The completed record carries
    `keys_backfilled: true`. Returns the count completed."""
    train_dir, _, w_dir = dirs()
    done = 0
    for meta_p in sorted(w_dir.glob("pretrain-*.json")):
        m = PRETRAIN_NAME.match(meta_p.stem)
        w = meta_p.with_suffix(".pt")
        if not m or not w.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if "plan_sha256" in meta and "settings" in meta:
            continue
        arm, fold, seed = m.group(1), int(m.group(2)), int(m.group(3))
        kind = arm.split("_")[0]
        tag = f"{kind}-{fold}" if kind == "cal" else "uncal"
        plan_p, data_p = train_dir / f"analogues-{tag}.json", train_dir / f"analogues-{tag}.u8"
        own = {key: meta.get(key) for key in PRETRAIN}
        ok = (own == PRETRAIN and meta.get("pretrain_seed") == pretrain_seed(fold, seed)
              and plan_p.exists() and data_p.exists()
              and max(plan_p.stat().st_mtime, data_p.stat().st_mtime) <= w.stat().st_mtime)
        if not ok:
            print(f"{meta_p.name}: left stale, it does not show the analogue set or the settings asked for now",
                  flush=True)
            continue
        meta.update({"plan_sha256": sha256_file(plan_p), "settings": dict(PRETRAIN), "keys_backfilled": True})
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        done += 1
    return done


def backfill() -> int:
    """A manifest for every .npz of the BS-1 outputs that has none (the runs made before manifests existed): the
    hyperparameters are read from the .npz and from the ladder's selection, the labelled crops recomputed with
    `labelled`, the peak GPU memory is unknown (null) and `written_at_run_time` is false. Returns the count written."""
    _, data_dir, _ = dirs()
    software, ctx, written = None, {}, 0
    for npz in sorted(data_dir.glob("*.npz")):
        m = RUN_NAME.match(npz.stem)
        if not m or (MANIFESTS / f"{npz.stem}.json").exists():
            continue
        arm, k, fold, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        k = k if k == "all" else int(k)
        z = np.load(npz)
        pretrain = str(z["pretrain"]) if "pretrain" in z.files else ""
        if arm != "imagenet" and not pretrain:
            print(f"{npz.name}: skipped, it does not name its pretraining", flush=True)
            continue
        if fold not in ctx:
            ctx[fold] = (fold_labels(fold), chosen_lr(fold))
        (role, label), lr = ctx[fold]
        software = software or T.software()
        man = run_manifest(npz.stem, arm, k, fold, seed, lr, int(z["steps"]), float(z["seconds"]), None,
                           None if k == 0 else labelled(role, label, k, seed), pretrain or None, software,
                           at_run_time=False)
        write_manifest(man)
        written += 1
    return written


# ---------------------------------------------------------------------------------------------------- training

def schedule(opt, steps: int):
    """The ladder's schedule (train.RECIPE): a linear warm-up over 5 percent of the steps (at least one), then a
    cosine decay to zero."""
    import torch
    warm = max(1, int(T.RECIPE["warmup_fraction"] * steps))
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: (t + 1) / warm if t < warm else 0.5 * (1 + np.cos(np.pi * (t - warm) / max(1, steps - warm))))


def coral(a, b):
    """Sun and Saenko 2016: the squared Frobenius distance of the two feature covariances over 4 d^2."""
    d = a.shape[1]
    ca = (a - a.mean(0)).T @ (a - a.mean(0)) / (a.shape[0] - 1)
    cb = (b - b.mean(0)).T @ (b - b.mean(0)) / (b.shape[0] - 1)
    return ((ca - cb) ** 2).sum() / (4 * d * d)


def pretrain(syn_x, syn_y, real_x, real_idx, use_coral: bool, seed: int, n_classes: int):
    import torch
    import torch.nn.functional as F

    from pipeline.ladder import models
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    net = models.build(FAMILY, n_classes).cuda().to(memory_format=torch.channels_last)
    opt = T.optimizer(net, PRETRAIN["lr"])
    steps = PRETRAIN["epochs"] * (len(syn_y) // PRETRAIN["batch"])
    sched = schedule(opt, steps)
    curve = []
    for _ in range(PRETRAIN["epochs"]):
        net.train()
        tot = 0.0
        real_iter = iter(T.Batches(real_x, rng.permutation(real_idx), PRETRAIN["batch"], drop_last=True)) \
            if use_coral else None
        for chunk, u8 in T.Batches(syn_x, rng.permutation(len(syn_y)), PRETRAIN["batch"], drop_last=True):
            xb = T.augment(T.to_gpu(u8), gen)
            yb = torch.from_numpy(syn_y[chunk]).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, f = net(xb)
            loss = F.cross_entropy(lo.float(), yb)
            if use_coral:
                try:
                    _, ru8 = next(real_iter)
                except StopIteration:
                    real_iter = iter(T.Batches(real_x, rng.permutation(real_idx), PRETRAIN["batch"], drop_last=True))
                    _, ru8 = next(real_iter)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, fr = net(T.augment(T.to_gpu(ru8), gen))
                loss = loss + PRETRAIN["coral_weight"] * coral(f.float(), fr.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
        curve.append(round(tot / max(1, len(syn_y) // PRETRAIN["batch"]), 5))
    return net, curve


def finetune(net, x, idx, y, lr: float, seed: int, epochs: int | None = None):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    batch = min(FINETUNE["batch"], len(idx))
    per_epoch = max(1, len(idx) // batch)
    steps = max(FINETUNE["min_steps"], FINETUNE["epochs"] * per_epoch) if epochs is None else epochs * per_epoch
    opt = T.optimizer(net, lr)
    sched = schedule(opt, steps)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx] = y
    done = 0
    net.train()
    while done < steps:
        for chunk, u8 in T.Batches(x, rng.permutation(idx), batch, drop_last=True):
            if done >= steps:
                break
            xb = T.augment(T.to_gpu(u8), gen)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo, _ = net(xb)
            loss = F.cross_entropy(lo.float(), torch.from_numpy(lut[chunk]).cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
    return net, steps


def labelled(role, label, k, seed: int) -> np.ndarray:
    tr = np.flatnonzero(role == S.TRAIN)
    if k == "all":
        return tr
    rng = np.random.default_rng(10_000 + seed)
    return np.concatenate([rng.choice(tr[label[tr] == c], size=k, replace=False) for c in np.unique(label)])


def score(net, data: T.Data, test: np.ndarray, defect_test: np.ndarray) -> dict:
    """Logits on the clean test side, under R-LIGHT, and on the defect set's test side."""
    return {cond: T.infer(net, x, idx)[0] for cond, x, idx in (("clean", data.x, test), ("light", data.light_x, test),
                                                                ("defect", data.noise_x, defect_test))}


def prepare(fold: int, procs: int, workers: int = 8) -> None:
    """The CPU part of a fold, ahead of the GPU: the calibration and both analogue sets."""
    training, _, _ = T.roots()
    _, data_dir, _ = dirs()
    _, members = load_cache(training, VARIANT)
    lay = S.layout(members, VARIANT)
    cal_p = data_dir / f"calibration-{fold}.json"
    # a calibration written before the byte-identical defect images were left out is redone
    if not cal_p.exists() or "defect_duplicates_excluded" not in json.loads(cal_p.read_text(encoding="utf-8")):
        from pipeline.ladder import bs1_calibrate
        bs1_calibrate.calibrate(training, data_dir, fold, workers=workers)
    render("cal", fold, lay.classes, procs)
    render("uncal", fold, lay.classes, procs)


def run_fold(fold: int, seeds: list[int], procs: int, lr: float) -> list[dict]:
    import torch

    from pipeline.ladder import models
    training, _, _ = T.roots()
    train_dir, data_dir, w_dir = dirs()
    data = T.Data(training, VARIANT)
    lay, n_c = data.lay, len(data.lay.classes)
    role = S.roles(lay, f"block-{fold}")
    test = np.flatnonzero(role == S.TEST)
    _, nmem = load_cache(training, T.NOISE[VARIANT])
    noise_test_side = np.array([m.split("/")[2] == "test" for m in nmem])
    defect_test = data.noise_idx[noise_test_side[data.noise_idx]]
    pos = {c: k for k, c in enumerate(lay.classes)}
    y_defect = np.array([pos[nmem[i].split("/")[3]] for i in defect_test])
    real_unlab = np.flatnonzero(role == S.TRAIN)
    cal_p = data_dir / f"calibration-{fold}.json"
    # a calibration written before the byte-identical defect images were left out is redone
    if not cal_p.exists() or "defect_duplicates_excluded" not in json.loads(cal_p.read_text(encoding="utf-8")):
        from pipeline.ladder import bs1_calibrate
        bs1_calibrate.calibrate(training, data_dir, fold, workers=8)
    sets = {"cal": render("cal", fold, lay.classes, procs), "uncal": render("uncal", fold, lay.classes, procs)}
    software = T.software()
    rows = []
    for arm in ARMS:
        for seed in seeds:
            if arm == "imagenet":
                base_state = None
            else:
                # one pretraining per fold and seed, so the fold's seeds are independent replicates of the whole arm
                kind, use_coral = arm.split("_")[0], arm.endswith("coral")
                w = w_dir / f"pretrain-{arm}-{fold}-s{seed}.pt"
                plan_sha = analogue_plan_sha256(kind, fold)
                if not pretrain_is_current(w, arm, fold, seed, plan_sha):
                    t0 = time.time()
                    net, curve = pretrain(*sets[kind], data.x, real_unlab, use_coral, seed=pretrain_seed(fold, seed),
                                          n_classes=n_c)
                    w.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(net.state_dict(), w)
                    (w.with_suffix(".json")).write_text(json.dumps({"arm": arm, "fold": fold, "seed": seed,
                                                                    "pretrain_seed": pretrain_seed(fold, seed),
                                                                    "plan_sha256": plan_sha, "settings": PRETRAIN,
                                                                    "loss_curve": curve,
                                                                    "seconds": round(time.time() - t0, 1),
                                                                    **PRETRAIN}), encoding="utf-8")
                    del net
                    print(f"pretrain-{arm}-{fold}-s{seed}", f"{time.time() - t0:.0f} s", flush=True)
                base_state = torch.load(w, map_location="cuda")
            for k in LABELS:
                name = f"{arm}__k{k}__block-{fold}__s{seed}"
                out_p = data_dir / f"{name}.npz"
                # reused only when its manifest records this rate and this pretraining's weights (re-review N5); a
                # result without a manifest, or that disagrees with it, is fine-tuned again
                if output_is_current(name, lr, None if arm == "imagenet" else w.name):
                    rows.append({"arm": arm, "k": k, "fold": fold, "seed": seed, "outputs": out_p.name})
                    continue
                if arm == "imagenet" and k == 0:
                    continue                       # an untrained head: chance by construction, not run
                t0 = time.time()
                torch.cuda.reset_peak_memory_stats()
                net = models.build(FAMILY, n_c).cuda().to(memory_format=torch.channels_last)
                if base_state is not None:
                    net.load_state_dict(base_state)
                steps, idx = 0, None
                if k != 0:
                    idx = labelled(role, lay.label, k, seed)
                    net, steps = finetune(net, data.x, idx, lay.label[idx], lr, seed,
                                          epochs=T.RECIPE["epochs"] if k == "all" else None)
                lo = score(net, data, test, defect_test)
                peak = torch.cuda.max_memory_allocated() / 2**20
                data_dir.mkdir(parents=True, exist_ok=True)
                wall = time.time() - t0
                np.savez(out_p, test_idx=test, clean=lo["clean"], light=lo["light"], defect_idx=defect_test,
                         defect_y=y_defect, defect=lo["defect"], steps=steps, seconds=wall,
                         pretrain="" if arm == "imagenet" else w.name)
                # the manifest goes after the .npz: a run with an .npz and no manifest is one `manifests` completes
                write_manifest(run_manifest(name, arm, k, fold, seed, lr, steps, wall, peak, idx,
                                            None if arm == "imagenet" else w.name, software))
                rows.append({"arm": arm, "k": k, "fold": fold, "seed": seed, "outputs": out_p.name})
                print(name, f"{time.time() - t0:.0f} s", flush=True)
                del net
                torch.cuda.empty_cache()
    return rows


# ------------------------------------------------------------------------------------------------------ the test

def analyse(folds: list[int], seeds: list[int], ladder_best: str | None) -> dict:
    training, outputs, _ = T.roots()
    _, data_dir, _ = dirs()
    _, members = load_cache(training, VARIANT)
    lay = S.layout(members, VARIANT)
    n_c = len(lay.classes)

    def load(arm, k, fold, seed):
        p = data_dir / f"{arm}__k{k}__block-{fold}__s{seed}.npz"
        return np.load(p) if p.exists() else None

    curve = {}
    for arm in ARMS:
        curve[arm] = {}
        for k in LABELS:
            vals = {c: [] for c in ("clean", "light", "defect")}
            f1 = []
            for fold in folds:
                for seed in seeds:
                    z = load(arm, k, fold, seed)
                    if z is None:
                        continue
                    y = lay.label[z["test_idx"]]
                    f1.append(M.macro_f1(M.confusion(y, z["clean"].argmax(1), n_c)))
                    vals["clean"].append(float((z["clean"].argmax(1) == y).mean()))
                    vals["light"].append(float((z["light"].argmax(1) == y).mean()))
                    vals["defect"].append(float((z["defect"].argmax(1) == z["defect_y"]).mean()))
            curve[arm][str(k)] = {"macro_f1": M.mean_ci(f1), **{f"accuracy_{c}": M.mean_ci(v) for c, v in vals.items()}}
    tests = {}
    for arm in ARMS[1:]:
        tests[arm] = {}
        for k in LABELS:
            if k == 0:
                continue
            diffs = boot_f1_diff(arm, "imagenet", k, folds, seeds, lay, n_c, load)
            if diffs:
                tests[arm][str(k)] = diffs
    h1a = [k for k in (10, 100) if tests.get("cal_coral", {}).get(str(k), {}).get("lo", -1) > 0]
    ablation = {}
    for arm, ref in ABLATION:
        # every label count, k = 0 included: the heads after pretraining alone are where calibration matters most
        ablation[f"{arm}_minus_{ref}"] = {str(k): d for k in LABELS
                                         for d in [boot_f1_diff(arm, ref, k, folds, seeds, lay, n_c, load)] if d}
    rec = {"schema": "corelog.bs1/v1", "family": FAMILY, "variant": VARIANT, "folds": folds, "seeds": seeds,
           "pretrain": PRETRAIN, "finetune": FINETUNE, "per_class": PER_CLASS, "uncal": uncal_record(),
           "curve": curve, "macro_f1_gain_over_imagenet": tests, "ablation": ablation,
           "h1a": {"verdict": "supported" if h1a else "refuted", "label_counts_with_a_gain": h1a,
                   "rule": "refuted if no label count of at most 100 per class shows a macro-F1 gain over the ImageNet "
                           "baseline whose paired-bootstrap interval over test images excludes zero"}}
    from pipeline.ladder import bs1_gap
    gap = bs1_gap.summarise(folds, seeds)         # absent without any gap file (`bs1 gap` needs the GPU)
    if gap:
        rec["feature_gap"] = gap
    best = ladder_best_method(ladder_best)
    if best:
        rec["h1b"] = h1b(best, folds, lay, load, outputs, training)
    RECORD.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def ladder_best_method(given: str | None) -> str | None:
    """The ladder method with the highest mean clean macro-F1 on the block folds of DCID-512-7, read from the ladder
    record; an argument that names another method is refused."""
    if not LADDER_RESULTS.exists():
        if given:
            raise SystemExit(f"{LADDER_RESULTS.name} is missing: the best ladder method cannot be checked")
        return None
    best = json.loads(LADDER_RESULTS.read_text(encoding="utf-8")).get("comparisons", {}).get(VARIANT, {}) \
        .get("clean", {}).get("best")
    if given and given != best:
        raise SystemExit(f"--ladder-best {given} is not the ladder record's best method ({best})")
    return best


def boot_f1_diff(arm, ref, k, folds, seeds, lay, n_c, load, n: int = 1000) -> dict:
    """Macro-F1 of `arm` minus `ref` at k labels: resample test images within each fold, average over folds and
    seeds; the 2.5 and 97.5 percent quantiles."""
    pairs = []
    for fold in folds:
        for seed in seeds:
            a, b = load(arm, k, fold, seed), load(ref, k, fold, seed)
            if a is None or b is None:
                continue
            pairs.append((fold, lay.label[a["test_idx"]], a["clean"].argmax(1), b["clean"].argmax(1)))
    if not pairs:
        return {}
    rng = np.random.default_rng(0)

    def stat(sel_by_fold):
        d = []
        for fold, y, pa, pb in pairs:
            s = sel_by_fold[fold]
            d.append(M.macro_f1(M.confusion(y[s], pa[s], n_c)) - M.macro_f1(M.confusion(y[s], pb[s], n_c)))
        return float(np.mean(d))

    size = {fold: len(y) for fold, y, _, _ in pairs}
    point = stat({f: np.arange(m) for f, m in size.items()})
    boots = [stat({f: rng.integers(0, m, m) for f, m in size.items()}) for _ in range(n)]
    return {"diff": round(point, 6), "lo": round(float(np.quantile(boots, 0.025)), 6),
            "hi": round(float(np.quantile(boots, 0.975)), 6), "runs": len(pairs), "resamples": n}


def h1b(ladder_best: str, folds, lay, load, outputs: Path, training: Path, n: int = 1000) -> dict:
    """The accuracy drop from clean to R-LIGHT and to the defect test side: BS-1 with all labels against the best
    ladder method (seed 0, the same folds). The bootstrap is paired: one resample of the clean test images per fold
    (applied to clean and lit images, which are the same images) and one of the defect test images per fold, each
    applied to both methods. H1b holds only when both conditions hold."""
    _, nmem = load_cache(training, T.NOISE[VARIANT])
    keep = np.flatnonzero(~T.defect_duplicates(VARIANT, nmem))
    side = np.array([nmem[i].split("/")[2] == "test" for i in keep])
    per_fold = []
    for fold in folds:
        z = load("cal_coral", "all", fold, 0)
        lp = outputs / f"{T.run_name(ladder_best, VARIANT, f'block-{fold}', 0)}.npz"
        if z is None or not lp.exists():
            continue
        lz = np.load(lp)
        if not np.array_equal(z["test_idx"], lz["test_idx"]):
            raise SystemExit(f"block-{fold}: BS-1 and {ladder_best} were scored on different test images")
        y = lay.label[z["test_idx"]]
        # the ladder's defect scores are of every kept defect image, cache order; BS-1 scored the published test side:
        # the same images, in the same order, or the paired comparison is of different images (re-review N7)
        if not np.array_equal(z["defect_idx"], keep[side]):
            raise SystemExit(f"block-{fold}: BS-1's defect images are not the published test side's "
                             f"({len(z['defect_idx'])} against {int(side.sum())})")
        dl = lz["defect_logits"].argmax(1)[side]
        per_fold.append({"bs1": {"clean": z["clean"].argmax(1) == y, "light": z["light"].argmax(1) == y,
                                 "defect": z["defect"].argmax(1) == z["defect_y"]},
                         "ladder": {"clean": lz["test_logits"].argmax(1) == y, "light": lz["light_logits"].argmax(1) == y,
                                    "defect": dl == z["defect_y"]}})
    out: dict = {"ladder_method": ladder_best, "folds": len(per_fold)}
    if not per_fold:
        return out
    rng = np.random.default_rng(0)

    def gap(ci, oi, cond):
        # the ladder's drop minus BS-1's drop, averaged over folds
        v = []
        for f, d in enumerate(per_fold):
            drop = {m: d[m]["clean"][ci[f]].mean() - d[m][cond][oi[f]].mean() for m in ("bs1", "ladder")}
            v.append(drop["ladder"] - drop["bs1"])
        return float(np.mean(v))

    ident_c = [np.arange(len(d["bs1"]["clean"])) for d in per_fold]
    ident_d = [np.arange(len(d["bs1"]["defect"])) for d in per_fold]
    boots = {"light": [], "defect": []}
    for _ in range(n):
        ci = [rng.integers(0, len(i), len(i)) for i in ident_c]
        di = [rng.integers(0, len(i), len(i)) for i in ident_d]
        boots["light"].append(gap(ci, ci, "light"))
        boots["defect"].append(gap(ci, di, "defect"))
    for cond, oi in (("light", ident_c), ("defect", ident_d)):
        lo, hi = float(np.quantile(boots[cond], 0.025)), float(np.quantile(boots[cond], 0.975))
        out[cond] = {"ladder_drop_minus_bs1_drop": round(gap(ident_c, oi, cond), 6), "lo": round(lo, 6),
                     "hi": round(hi, 6), "resamples": n, "verdict": "supported" if lo > 0 else "refuted"}
    out["verdict"] = "supported" if all(out[c]["verdict"] == "supported" for c in ("light", "defect")) else "refuted"
    out["rule"] = ("supported when BS-1's accuracy drop is smaller than the best ladder method's under both R-LIGHT "
                   "and the defect test side, each with a paired bootstrap interval over test images that excludes "
                   "zero")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "all", "analyse", "manifests", "gap"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--procs", type=int, default=8, help="Node processes that render the analogues")
    ap.add_argument("--ladder-best", default=None,
                    help="optional check: the best ladder method for H1b, read from the ladder record otherwise")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        for f in a.folds:
            prepare(f, a.procs)
        return
    if a.cmd == "manifests":
        print(f"{backfill_pretrain()} pretraining records completed", flush=True)
        print(f"{backfill()} manifests written to {MANIFESTS}", flush=True)
        return
    if a.cmd == "gap":
        from pipeline.ladder import bs1_gap
        for f in a.folds:
            for sd in a.seeds:
                bs1_gap.measure(f, sd, a.procs)
        return
    if a.cmd == "all":
        for f in a.folds:
            run_fold(f, a.seeds, a.procs, chosen_lr(f))
    print(json.dumps(analyse(a.folds, a.seeds, a.ladder_best)["h1a"]), flush=True)


if __name__ == "__main__":
    main()
