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
         "temperature": round(t, 6), "clean": M.evaluate(z["test_logits"], y_test, n_c, t)}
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


def comparisons(methods: list[dict], outputs: Path, labels: dict) -> dict:
    """Per variant and condition, on the block folds: the method with the highest mean macro-F1 against every other,
    by a paired bootstrap of accuracy over the test images of the five folds pooled (each image once, seed 0)."""
    out: dict = {}
    for v in labels:
        out[v] = {}
        for c in ("clean", "light", "defect"):
            ranked = [(m["summary"].get(v, {}).get("block", {}).get(c, {}).get("macro_f1", {}).get("mean"), m)
                      for m in methods]
            ranked = sorted([r for r in ranked if r[0] is not None], key=lambda r: -r[0])
            if len(ranked) < 2:
                continue
            best = ranked[0][1]
            ref = _correct(best["method"], v, c, outputs, labels)
            rows = []
            for _, m in ranked[1:]:
                other = _correct(m["method"], v, c, outputs, labels)
                if other is None or ref is None or len(other) != len(ref):
                    continue
                rows.append({"method": m["method"], **M.paired_bootstrap(ref, other, n=2000, seed=0)})
            out[v][c] = {"best": best["method"], "against": rows,
                         "reading": "diff is the best method's accuracy minus the other's; an interval that excludes "
                                    "zero is a difference the test images support"}
    return out


def _correct(method: str, variant: str, cond: str, outputs: Path, labels: dict) -> np.ndarray | None:
    """Whether each test image (five block folds pooled, seed 0) was classified right; for the defect set, the defect
    images once per fold."""
    y = labels[variant]
    parts = []
    for f in range(5):
        p = outputs / f"{method}__{variant}__block-{f}__s0.npz"
        if not p.exists():
            return None
        z = np.load(p)
        if cond == "defect":
            parts.append(z["defect_logits"].argmax(1) == y["defect_y"])
        else:
            parts.append(z[f"{'test' if cond == 'clean' else 'light'}_logits"].argmax(1) == y["label"][z["test_idx"]])
    return np.concatenate(parts)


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
            out[v][fam]["null_accuracy"] = M.mean_ci([r.get("null_accuracy") for r in rs])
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
