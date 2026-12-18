"""The ladder record (``corelog.ladder/v1``, ``data/derived/ladder/results.json``) from the run manifests and outputs.

For every run with a manifest: the temperature fitted on its validation block, then accuracy, macro-F1, per-class
recall, the confusion matrix and the expected calibration error before and after that temperature, on the clean test
side, under R-LIGHT and on R-DEFECT; and the accuracy of the label-permutation null of its split. Per method, variant,
split family (the five block folds, the published split) and condition: the mean over runs with a 95 percent Student-t
interval. The published DCID results (``published.json``) sit beside it, labelled with their split and resolution and
outside every statistic. The App, the docs and the report read this file, never a retyped number (DL-013).

Usage: python -m pipeline.ladder.record   (reads CORELOG_DATA for the outputs)
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.ladder import metrics as M
from pipeline.ladder import split as S
from pipeline.ladder.train import LIGHT, MANIFESTS, SELECTION

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "derived" / "ladder" / "results.json"
PUBLISHED = ROOT / "data" / "derived" / "ladder" / "published.json"
OOD = ROOT / "data" / "derived" / "ladder" / "ood.json"
CONDITIONS = {
    "clean": "the test side of the split",
    "light": "the test side under the article's combined lighting change (R-LIGHT): " + LIGHT["implementation"],
    "defect": "the variant's defect set (R-DEFECT, noise-512-7 or noise-512-35), every image except those "
              "byte-identical to a base image; the same images for every fold",
}
METRICS = ("accuracy", "macro_f1", "ece", "ece_temperature")


def manifests() -> list[dict]:
    out = []
    for p in sorted(MANIFESTS.glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if not m.get("selection_run"):
            out.append(m)
    return out


def run_metrics(man: dict, outputs: Path, labels: dict) -> dict:
    lay = labels[man["variant"]]
    z = np.load(outputs / f"{man['run']}.npz")
    y_val, y_test = lay["label"][z["val_idx"]], lay["label"][z["test_idx"]]
    n_c = len(man["classes"])
    t = M.fit_temperature(z["val_logits"], y_val)
    r = {"run": man["run"], "variant": man["variant"], "split": man["split"], "seed": man["seed"],
         "temperature": round(t, 6), "temperature_at_bound": M.at_bound(t),
         "clean": M.evaluate(z["test_logits"], y_test, n_c, t)}
    if not man["null"]:
        r["light"] = M.evaluate(z["light_logits"], y_test, n_c, t)
        r["defect"] = M.evaluate(z["defect_logits"], lay["defect_y"], n_c, t)
    return r


def defect_labels(variant: str, classes: list[str]) -> np.ndarray:
    """The labels of the defect set as the runs scored it: every image but the byte-identical ones, cache order."""
    from pipeline.ladder.cache import load as load_cache
    from pipeline.ladder.train import NOISE, defect_duplicates
    _, nmem = load_cache(Path(os.environ["CORELOG_TRAINING"]), NOISE[variant])
    keep = ~defect_duplicates(variant, nmem)
    pos = {c: k for k, c in enumerate(classes)}
    return np.array([pos[m.split("/")[3]] for m, k in zip(nmem, keep) if k], dtype=np.int64)


def build(outputs: Path) -> dict:
    mans = manifests()
    sha = S.splits_sha256()
    if any(m["splits_sha256"] != sha for m in mans):
        raise SystemExit("a manifest was trained on another version of the split file")
    labels = {}
    for v in sorted({m["variant"] for m in mans}):
        from pipeline.ladder.cache import load as load_cache
        _, members = load_cache(Path(os.environ["CORELOG_TRAINING"]), v)
        lay = S.layout(members, v)
        labels[v] = {"label": lay.label, "defect_y": defect_labels(v, lay.classes)}
    by_method: dict = defaultdict(list)
    for m in mans:
        by_method[m["method"]].append(m)
    methods = []
    for method, ms in sorted(by_method.items(), key=lambda kv: (kv[1][0]["ladder_id"], kv[0])):
        nulls = {(m["variant"], m["split"]): run_metrics(m, outputs, labels) for m in ms if m["null"]}
        runs = []
        for m in sorted((m for m in ms if not m["null"]), key=lambda m: (m["variant"], m["split"], m["seed"])):
            r = run_metrics(m, outputs, labels)
            nk = (m["variant"], m["split"])
            if nk in nulls:
                r["null_accuracy"] = nulls[nk]["clean"]["accuracy"]
                r["null_run"] = nulls[nk]["run"]
            runs.append(r)
        sel_p = SELECTION / f"{method}.json"
        methods.append({"method": method, "ladder_id": ms[0]["ladder_id"], "method_name": ms[0]["method_name"],
                        "selection": json.loads(sel_p.read_text(encoding="utf-8")) if sel_p.exists() else {},
                        "runs": runs, "summary": summary(runs)})
    comps = comparisons(methods, outputs, labels)
    pub = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    return {"schema": "corelog.ladder/v1", "splits_sha256": sha, "conditions": CONDITIONS,
            "statistics": {"interval": "mean over runs (folds x seeds) with a 95 percent Student-t interval",
                           "ece_bins": M.ECE_BINS,
                           "temperature": "fitted on the validation block by minimising its negative log-likelihood",
                           "null": "the same method trained on permuted training labels, seed 0 of each split"},
           "methods": methods, "comparisons": comps, "published_reference": pub,
           **({"ood": json.loads(OOD.read_text(encoding="utf-8"))} if OOD.exists() else {})}


BASELINES = ("svm_rbf", "random_forest")


def comparisons(methods: list[dict], outputs: Path, labels: dict) -> dict:
    """Per variant and condition, on the five block folds (seed 0): every method against each L-1 baseline, and the
    method with the highest mean macro-F1 against every other, each by a paired bootstrap of accuracy and of macro-F1
    over test images. The clean and lit test sides are the five folds pooled (each image once); the defect set is the
    same images in every fold, so its per-image outcome is averaged over folds before resampling."""
    out: dict = {}
    for v in labels:
        out[v] = {}
        n_c = int(labels[v]["label"].max()) + 1
        for c in ("clean", "light", "defect"):
            preds = {m["method"]: _predictions(m["method"], v, c, outputs, labels) for m in methods}
            preds = {k: p for k, p in preds.items() if p is not None}
            ranked = [(m["summary"].get(v, {}).get("block", {}).get(c, {}).get("macro_f1", {}).get("mean"), m)
                      for m in methods if m["method"] in preds]
            ranked = sorted([r for r in ranked if r[0] is not None], key=lambda r: -r[0])
            if len(ranked) < 2:
                continue
            best = ranked[0][1]["method"]
            row = {"best": best, "against": [_pair(best, m["method"], preds, c, n_c, m["method"]) for _, m in ranked[1:]],
                   "baselines": {b: [_pair(m["method"], b, preds, c, n_c, m["method"]) for _, m in ranked if m["method"] != b]
                                 for b in BASELINES if b in preds},
                   "reading": "diff is the first method minus the second, in accuracy and in macro-F1; an interval "
                              "that excludes zero is a difference the test images support. The best method is "
                              "picked by its mean macro-F1 on these same test sides, so its row against the others is "
                              "descriptive; the rows against the L-1 baselines are fixed before any result"}
            out[v][c] = row
    return out


def _pair(a: str, b: str, preds: dict, cond: str, n_c: int, method: str) -> dict:
    """Method `a` minus method `b`, from `_predictions`' (truth, prediction, test images) per fold. The two methods must
    have been scored on the same images in every fold: the bootstrap pairs them by position (re-review N10)."""
    pa, pb = preds[a], preds[b]
    for f, ((_, _, ia), (_, _, ib)) in enumerate(zip(pa, pb)):
        if not np.array_equal(ia, ib):
            raise ValueError(f"{a} and {b} were tested on different images in fold {f}")
    shared = cond == "defect"
    acc_a = np.mean([p == y for y, p, _ in pa], axis=0) if shared else np.concatenate([p == y for y, p, _ in pa])
    acc_b = np.mean([p == y for y, p, _ in pb], axis=0) if shared else np.concatenate([p == y for y, p, _ in pb])
    parts = [(y, p, q) for (y, p, _), (_, q, _) in zip(pa, pb)]
    return {"method": method, "first": a, "second": b,
            "accuracy": M.paired_bootstrap(acc_a, acc_b, n=2000, seed=0),
            "macro_f1": M.paired_f1_bootstrap(parts, n_c, shared, n=1000, seed=0)}


def _predictions(method: str, variant: str, cond: str, outputs: Path, labels: dict) -> list | None:
    """(truth, prediction, test images) per block fold for seed 0; None when a fold is missing. The test images of the
    defect set are its kept images in cache order, the same in every fold and method."""
    y = labels[variant]
    parts = []
    for f in range(5):
        p = outputs / f"{method}__{variant}__block-{f}__s0.npz"
        if not p.exists():
            return None
        z = np.load(p)
        if cond == "defect":
            if len(z["defect_logits"]) != len(y["defect_y"]):
                raise ValueError(f"{p.name}: {len(z['defect_logits'])} defect scores for {len(y['defect_y'])} images")
            parts.append((y["defect_y"], z["defect_logits"].argmax(1), np.arange(len(y["defect_y"]))))
        else:
            parts.append((y["label"][z["test_idx"]], z[f"{'test' if cond == 'clean' else 'light'}_logits"].argmax(1),
                          z["test_idx"]))
    return parts


def summary(runs: list[dict]) -> dict:
    out: dict = {}
    for v in sorted({r["variant"] for r in runs}):
        out[v] = {}
        for fam in ("block", "published"):
            rs = [r for r in runs if r["variant"] == v and r["split"].startswith(fam)]
            if not rs:
                continue
            out[v][fam] = {c: {k: M.mean_ci([r[c][k] for r in rs if c in r]) for k in METRICS}
                           for c in ("clean", "light", "defect")}
            # one null per split, shared by its seeds: each null run counts once (review F4)
            nulls = {r["null_run"]: r["null_accuracy"] for r in rs if r.get("null_run")}
            out[v][fam]["null_accuracy"] = M.mean_ci(list(nulls.values()))
            out[v][fam]["null_runs"] = len(nulls)
    return out


def main() -> None:
    data = os.environ.get("CORELOG_DATA")
    if not data or not os.environ.get("CORELOG_TRAINING"):
        raise SystemExit("set CORELOG_DATA and CORELOG_TRAINING (the data and training roots)")
    rec = build(Path(data) / "corelog" / "ladder" / "runs")
    OUT.write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(rec['methods'])} methods, "
          f"{sum(len(m['runs']) for m in rec['methods'])} runs", flush=True)


if __name__ == "__main__":
    main()
