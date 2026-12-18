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
"""
from __future__ import annotations

import argparse
import json
import os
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
FAMILY = "mobilenetv3_large"
VARIANT = "DCID-512-7"
PER_CLASS = 2000
LABELS = (0, 10, 100, 1000, "all")
ARMS = ("imagenet", "cal_coral", "cal", "uncal_coral", "uncal")
PRETRAIN = {"epochs": 4, "batch": 64, "lr": 1e-3, "coral_weight": 1.0}
FINETUNE = {"min_steps": 300, "epochs": 8, "batch": 64}
# a colour per class chosen from its name alone, and wide ranges around it: the uncalibrated generator
UNCAL = {"1.Red sandstone": (150, 85, 70), "2.Light sandstone": (200, 180, 150), "3.Gray siltstone": (125, 125, 125),
         "4.Mudstone": (100, 95, 90), "5.Granite": (180, 165, 160), "6.Basalt": (75, 75, 80),
         "7.Marble": (215, 215, 210)}
UNCAL_RANGES = {"colour": 40, "contrast": (5, 45), "scale": (1, 16), "coherence": (0, 0.3),
                "sharpness_log": (np.log(0.2), np.log(6.0)), "shading": (0, 0.5), "marks_p": 0.3,
                "marks": (0.005, 0.3)}
FAMILIES = {"1.Red sandstone": "bedded", "2.Light sandstone": "bedded", "3.Gray siltstone": "laminated",
            "4.Mudstone": "massive", "5.Granite": "granular", "6.Basalt": "vesicular", "7.Marble": "veined"}


def dirs() -> tuple[Path, Path, Path]:
    training, outputs, weights = T.roots()
    return training / "bs1", outputs.parent.parent / "bs1", weights.parent / "bs1"


# ------------------------------------------------------------------------------------------------ synthetic sets

def plan(kind: str, fold: int, classes: list[str]) -> dict:
    """The appearance vector and seed of every analogue crop of one set."""
    rng = np.random.default_rng(1000 * fold + (0 if kind == "cal" else 1))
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
    return {"size": SIZE, "kind": kind, "fold": fold, "items": items}


def render(kind: str, fold: int, classes: list[str], procs: int) -> tuple[np.ndarray, np.ndarray]:
    """The analogue crops of one set (rendered once, by the page's own generator in Node) and their labels."""
    train_dir, _, _ = dirs()
    train_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{kind}-{fold}" if kind == "cal" else "uncal"
    out, plan_p = train_dir / f"analogues-{tag}.u8", train_dir / f"analogues-{tag}.json"
    if not plan_p.exists() or not out.exists():
        p = plan(kind, fold, classes)
        plan_p.write_text(json.dumps(p), encoding="utf-8")
        n = len(p["items"])
        tmp = out.with_suffix(".tmp")
        np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, SIZE, SIZE, 3)).flush()
        t0 = time.time()
        step = -(-n // procs)
        jobs = [subprocess.Popen(["node", "--import", "tsx", "../data-pipeline/pipeline/science/gen_analogues.mjs",
                                  str(plan_p), str(tmp), str(s), str(min(s + step, n))], cwd=FRONTEND)
                for s in range(0, n, step)]
        if any(j.wait(timeout=6 * 3600) != 0 for j in jobs):
            raise RuntimeError(f"rendering {tag} failed")
        os.replace(tmp, out)
        print(f"analogues {tag}: {n} crops in {time.time() - t0:.0f} s", flush=True)
    p = json.loads(plan_p.read_text(encoding="utf-8"))
    pos = {c: k for k, c in enumerate(classes)}
    y = np.array([pos[it["cls"]] for it in p["items"]], dtype=np.int64)
    return np.memmap(out, dtype=np.uint8, mode="r", shape=(len(y), SIZE, SIZE, 3)), y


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
    opt = torch.optim.AdamW(net.parameters(), lr=PRETRAIN["lr"], weight_decay=0.05)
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
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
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
    if not (data_dir / f"calibration-{fold}.json").exists():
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
    if not (data_dir / f"calibration-{fold}.json").exists():
        from pipeline.ladder import bs1_calibrate
        bs1_calibrate.calibrate(training, data_dir, fold, workers=8)
    sets = {"cal": render("cal", fold, lay.classes, procs), "uncal": render("uncal", fold, lay.classes, procs)}
    rows = []
    for arm in ARMS:
        if arm == "imagenet":
            base_state = None
        else:
            kind, use_coral = arm.split("_")[0], arm.endswith("coral")
            w = w_dir / f"pretrain-{arm}-{fold}.pt"
            if not w.exists():
                t0 = time.time()
                net, curve = pretrain(*sets[kind], data.x, real_unlab, use_coral, seed=fold, n_classes=n_c)
                w.parent.mkdir(parents=True, exist_ok=True)
                torch.save(net.state_dict(), w)
                (w.with_suffix(".json")).write_text(json.dumps({"arm": arm, "fold": fold, "loss_curve": curve,
                                                                "seconds": round(time.time() - t0, 1),
                                                                **PRETRAIN}), encoding="utf-8")
                del net
            base_state = torch.load(w, map_location="cuda")
        for k in LABELS:
            for seed in seeds:
                name = f"{arm}__k{k}__block-{fold}__s{seed}"
                out_p = data_dir / f"{name}.npz"
                if out_p.exists():
                    rows.append({"arm": arm, "k": k, "fold": fold, "seed": seed, "outputs": out_p.name})
                    continue
                if arm == "imagenet" and k == 0:
                    continue                       # an untrained head: chance by construction, not run
                t0 = time.time()
                net = models.build(FAMILY, n_c).cuda().to(memory_format=torch.channels_last)
                if base_state is not None:
                    net.load_state_dict(base_state)
                steps = 0
                if k != 0:
                    idx = labelled(role, lay.label, k, seed)
                    net, steps = finetune(net, data.x, idx, lay.label[idx], lr, seed,
                                          epochs=T.RECIPE["epochs"] if k == "all" else None)
                lo = score(net, data, test, defect_test)
                data_dir.mkdir(parents=True, exist_ok=True)
                np.savez(out_p, test_idx=test, clean=lo["clean"], light=lo["light"], defect_idx=defect_test,
                         defect_y=y_defect, defect=lo["defect"], steps=steps, seconds=time.time() - t0)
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
    rec = {"schema": "corelog.bs1/v1", "family": FAMILY, "variant": VARIANT, "folds": folds, "seeds": seeds,
           "pretrain": PRETRAIN, "finetune": FINETUNE, "per_class": PER_CLASS, "uncal": {"colour": UNCAL,
                                                                                       "ranges": str(UNCAL_RANGES)},
           "curve": curve, "macro_f1_gain_over_imagenet": tests,
           "h1a": {"verdict": "supported" if h1a else "refuted", "label_counts_with_a_gain": h1a,
                   "rule": "refuted if no label count of at most 100 per class shows a macro-F1 gain over the ImageNet "
                           "baseline whose paired-bootstrap interval over test images excludes zero"}}
    if ladder_best:
        rec["h1b"] = h1b(ladder_best, folds, lay, load, outputs, training)
    RECORD.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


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


def h1b(ladder_best: str, folds, lay, load, outputs: Path, training: Path) -> dict:
    """The accuracy drop from clean to R-LIGHT and to the defect test side: BS-1 with all labels against the best
    ladder method (seed 0, the same folds), with a bootstrap over the images of each set."""
    _, nmem = load_cache(training, T.NOISE[VARIANT])
    rng = np.random.default_rng(0)
    out = {}
    for cond in ("light", "defect"):
        drops = {"bs1": [], "ladder": []}
        for fold in folds:
            z = load("cal_coral", "all", fold, 0)
            lz = np.load(outputs / f"{T.run_name(ladder_best, VARIANT, f'block-{fold}', 0)}.npz")
            if z is None:
                continue
            y = lay.label[z["test_idx"]]
            c_b, c_l = z["clean"].argmax(1) == y, lz["test_logits"].argmax(1) == lay.label[lz["test_idx"]]
            if cond == "light":
                o_b, o_l = z["light"].argmax(1) == y, lz["light_logits"].argmax(1) == lay.label[lz["test_idx"]]
            else:
                o_b = z["defect"].argmax(1) == z["defect_y"]
                # the ladder scored the whole defect set (cache order, byte-identical images left out); keep its test side
                keep = np.flatnonzero(~T.defect_duplicates(VARIANT, nmem))
                side = np.array([nmem[i].split("/")[2] == "test" for i in keep])
                o_l = lz["defect_logits"].argmax(1)[side] == z["defect_y"]
            drops["bs1"].append((c_b, o_b))
            drops["ladder"].append((c_l, o_l))
        if not drops["bs1"]:
            continue

        def drop(pairs, resample):
            v = []
            for c, o in pairs:
                ci = rng.integers(0, len(c), len(c)) if resample else np.arange(len(c))
                oi = rng.integers(0, len(o), len(o)) if resample else np.arange(len(o))
                v.append(c[ci].mean() - o[oi].mean())
            return float(np.mean(v))

        point = drop(drops["ladder"], False) - drop(drops["bs1"], False)
        boots = [drop(drops["ladder"], True) - drop(drops["bs1"], True) for _ in range(1000)]
        lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
        out[cond] = {"ladder_drop_minus_bs1_drop": round(point, 6), "lo": round(lo, 6), "hi": round(hi, 6),
                     "verdict": "supported" if lo > 0 else "refuted"}
    out["ladder_method"] = ladder_best
    out["rule"] = ("supported when BS-1's accuracy drop is smaller than the best ladder method's with a bootstrap "
                   "interval that excludes zero")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare", "all", "analyse"])
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--procs", type=int, default=8, help="Node processes that render the analogues")
    ap.add_argument("--ladder-best", default=None, help="the best ladder method, for H1b")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        for f in a.folds:
            prepare(f, a.procs)
        return
    sel = json.loads((T.SELECTION / f"{FAMILY}.json").read_text(encoding="utf-8"))
    if a.cmd == "all":
        for f in a.folds:
            run_fold(f, a.seeds, a.procs, sel["lr"])
    print(json.dumps(analyse(a.folds, a.seeds, a.ladder_best)["h1a"]), flush=True)


if __name__ == "__main__":
    main()
