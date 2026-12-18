"""The result tables (LaTeX, booktabs) and result figures (PDF) of the technical report and the two method manuscripts,
generated from the records and the run outputs and never retyped (DL-013): the ladder record (``corelog.ladder/v1``,
with its comparisons and the out-of-distribution scores), the pretraining record (``corelog.bs1/v1``) with the run
outputs behind it, and the sequence record (``corelog.sequence/v1``). Each item reads what it names in the
``figures/PLANNED.md`` of its document; an item whose record or key does not exist is skipped and named, nothing is
drawn from a guess, and nothing raises.

Usage (from the repository root, with the precompute venv; the run-output items read the roots the pipeline reads,
``CORELOG_TRAINING``, ``CORELOG_DATA`` and ``CORELOG_MODELS``):
    python scripts/manuscript_results.py --doc {corelog-vision,generator-pretraining,contact-localisation,all}
                                         [--records data/derived/ladder] [--out <folder>]
Each document's items go to ``manuscripts/<doc>/figures/``; with ``--out`` they go to ``<out>/<doc>/`` instead. The files
are ``fig-<label>.pdf`` and ``tab-<label>.tex`` (a booktabs tabular; the caption and label live in the document).

corelog-vision        figures: ladder-macrof1 size-latency confusion calibration ood-roc bs1-curve seq-example
                      seq-distance; tables: ladder-7 ladder-35 ladder-published conditions null perclass ood-ladder
                      bs1-curve bs1-gain bs1-ablation seq-main seq-contacts runtimes hypotheses, and baselines-7 and
                      baselines-35 (every method against each colour and texture baseline, paired bootstrap)
generator-pretraining figures: curve gain robust ablation per-class feature-gap; tables: main-curve gain robust
                      ablation per-class cost
contact-localisation  figures: main-lanes differences example-sequence distance-vs-setting per-hole ablation;
                      tables: main-lanes h2 chosen holes ablation-results
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data-pipeline"))
from pipeline.ladder import bs1  # noqa: E402
from pipeline.ladder import metrics as M  # noqa: E402

DOCS = ("corelog-vision", "generator-pretraining", "contact-localisation")
RV, GP, CL = DOCS
V7, V35 = "DCID-512-7", "DCID-512-35"
CONDS = (("clean", "clean"), ("light", "lighting change"), ("defect", "defect set"))
SEQ_METHODS = (("argmax", "crop classifier"), ("majority", "majority smoothing"), ("hmm", "hidden Markov model"),
               ("bs2", "temporal network with boundary branch"))
ARM_NAMES = {"imagenet": "ImageNet initialisation", "cal_coral": "calibrated generator with alignment",
             "cal": "calibrated generator", "uncal_coral": "uncalibrated generator with alignment",
             "uncal": "uncalibrated generator"}
ARM_SHORT = {"imagenet": "ImageNet", "cal_coral": "cal. + align.", "cal": "cal.", "uncal_coral": "uncal. + align.",
             "uncal": "uncal."}
ARMS = tuple(ARM_NAMES)
KS = ("10", "100", "1000", "all")
FAMILY_NAMES = {"held_out_lithologies": "held-out lithologies", "defect_sets": "defect sets",
                "non_core": "non-core textures"}
SCORE_NAMES = {"mahalanobis": "Mahalanobis", "energy": "energy", "knn": "nearest neighbour"}
ABLATION_NAMES = {"argmax_head": "argmax read, no contact cut", "fixed_threshold": "contact threshold fixed at 0.5",
                  "no_boundary_loss": "no boundary loss", "no_smoothing": "no smoothing loss",
                  "one_stage": "one stage", "shallow": "4 layers per stage",
                  "probabilities_input": "class probabilities as input"}
CONTRASTS = ("cal_coral_minus_uncal_coral", "cal_coral_minus_cal", "cal_minus_uncal")
BASELINES = ("svm_rbf", "random_forest")
STYLES = {"imagenet": ("o", "-"), "cal_coral": ("s", "-"), "cal": ("^", "--"), "uncal_coral": ("v", ":"),
          "uncal": ("D", "-.")}
GREYS = ["#000000", "#555555", "#999999", "#dddddd"]
NOTES: list[str] = []


class Skip(Exception):
    """An item whose source is absent: the reason is printed and nothing is written."""


# ------------------------------------------------------------------------------------------------------ formatting

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    return plt


def tex(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def ci(c: dict | None, digits: int = 3) -> str:
    """'0.912 [0.905, 0.919]' from a mean_ci entry; the mean alone when it has no bounds (one run); a dash when nothing
    was measured."""
    if not c or c.get("mean") is None:
        return "--"
    m = f"{c['mean']:.{digits}f}"
    if c.get("lo") is None or c.get("hi") is None:
        return m
    return f"{m} [{c['lo']:.{digits}f}, {c['hi']:.{digits}f}]"


def diff(d: dict | None, digits: int = 3) -> str:
    if not d:
        return "--"
    return f"{d['diff']:+.{digits}f} [{d['lo']:+.{digits}f}, {d['hi']:+.{digits}f}]"


def table(path: Path, caption_key: str, cols: str, header: list[str], rows: list) -> Path:
    """A booktabs tabular only: the caption and label live in the document, so the text reads it where it stands. A
    row that is None is a rule between two blocks."""
    lines = [f"% generated by scripts/manuscript_results.py from {caption_key}; do not edit",
             r"\begin{tabular}{" + cols + "}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [r"\midrule" if r is None else " & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _pt(c: dict | None):
    """(mean, lo, hi) of a mean_ci entry with a missing bound collapsed onto the mean (a point, no bar); None when the
    entry holds no mean."""
    if not c or c.get("mean") is None:
        return None
    lo = c["lo"] if c.get("lo") is not None else c["mean"]
    hi = c["hi"] if c.get("hi") is not None else c["mean"]
    return c["mean"], lo, hi


def _need(rec: dict, *keys):
    cur = rec
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            raise Skip(f"the record has no `{'.'.join(map(str, keys))}`")
        cur = cur[k]
    return cur


def _save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"CreationDate": None, "Producer": None})
    _plt().close(fig)


def _median_range(v: list[float], digits: int = 1) -> str:
    a = np.asarray(v, dtype=np.float64)
    return f"{np.median(a):.{digits}f} [{a.min():.{digits}f}, {a.max():.{digits}f}]"


def _boot(v, n: int = 2000, seed: int = 0) -> dict:
    """Mean over test sequences with a 95 percent percentile-bootstrap interval (seed 0, so a rerun is identical)."""
    v = np.asarray(v, dtype=np.float64)
    if len(v) < 2:
        return {"n": len(v), "mean": float(v.mean()) if len(v) else None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return {"n": len(v), "mean": float(v.mean()), "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975))}


# --------------------------------------------------------------------------------------------- the run outputs

def doc_folder(doc: str) -> Path:
    return ROOT / "manuscripts" / doc / "figures"


def ladder_outputs() -> Path:
    """The ladder's run outputs (``<data root>/corelog/ladder/runs``)."""
    from pipeline.ladder import train as T
    return T.roots()[1]


def split_labels(variant: str) -> tuple[np.ndarray, list[str]]:
    """The label of every cached crop of a variant and the class names, as the runs read them."""
    from pipeline.ladder import split as S
    from pipeline.ladder import train as T
    from pipeline.ladder.cache import load as load_cache
    _, members = load_cache(T.roots()[0], variant)
    lay = S.layout(members, variant)
    return lay.label, list(lay.classes)


def _labels(variant: str):
    try:
        return split_labels(variant)
    except (SystemExit, OSError, KeyError, ValueError) as e:
        raise Skip(f"the crop labels of {variant} are not readable ({type(e).__name__}); set the training root") from e


def _outputs_dir(kind: str) -> Path:
    try:
        d = {"ladder": ladder_outputs, "bs1": lambda: bs1.dirs()[1], "pretrain": lambda: bs1.dirs()[2]}[kind]()
    except SystemExit as e:
        raise Skip("CORELOG_TRAINING, CORELOG_DATA and CORELOG_MODELS are not set: no run outputs") from e
    if not Path(d).is_dir():
        raise Skip(f"no {kind} run-output folder ({Path(d).name})")
    return Path(d)


def _bs1_runs(rec: dict, ks=("0",) + KS):
    """{(arm, k): [npz, ...]} over the record's folds and seeds, for the runs that exist."""
    d = _outputs_dir("bs1")
    out = {}
    for arm in ARMS:
        for k in ks:
            zs = [np.load(p) for f in rec["folds"] for s in rec["seeds"]
                  for p in [d / f"{arm}__k{k}__block-{f}__s{s}.npz"] if p.exists()]
            if zs:
                out[(arm, k)] = zs
    if not out:
        raise Skip("no BS-1 logits (<arm>__k<k>__block-<fold>__s<seed>.npz) in the data folder")
    return out


# --------------------------------------------------------------------------------------------- ladder helpers

def _ls(m: dict, v: str, fam: str = "block", cond: str = "clean") -> dict:
    """The summary of one method, variant, split family and condition ({} when it has none)."""
    return m["summary"].get(v, {}).get(fam, {}).get(cond, {})


def _best(rec: dict, v: str) -> str | None:
    return rec.get("comparisons", {}).get(v, {}).get("clean", {}).get("best")


def _variants(rec: dict) -> list[str]:
    return sorted({v for m in rec["methods"] for v in m["summary"]})


def _block_runs(m: dict, v: str) -> list[dict]:
    return [r for r in m["runs"] if r["variant"] == v and r["split"].startswith("block")]


# ----------------------------------------------------------------------------------------- the report: the ladder

def _tab_ladder(recs, p, v):
    rows = [[tex(m["method_name"])] + [ci(_ls(m, v).get(k)) for k in ("accuracy", "macro_f1", "ece", "ece_temperature")]
            for m in recs["results.json"]["methods"] if _ls(m, v)]
    if not rows:
        raise Skip(f"no block-fold runs of {v} in results.json")
    table(p, f"results.json methods[].summary['{v}'].block.clean", "lllll",
          ["method", "accuracy", "macro-F1", "ECE before", "ECE after $T$"], rows)


def _tab_published(recs, p):
    rec = recs["results.json"]
    rows = []
    for v in _variants(rec):
        for m in rec["methods"]:
            pub, blk = _ls(m, v, "published"), _ls(m, v)
            if pub and blk:
                rows.append([v, tex(m["method_name"]), ci(pub.get("accuracy")), ci(blk.get("accuracy")),
                             ci(pub.get("macro_f1")), ci(blk.get("macro_f1"))])
    ref = rec["published_reference"]
    rows.append(None)
    for r in ref["rows"]:
        for key, v in (("ACC7", V7), ("ACC35", V35)):
            if key in r:
                rows.append([v + " (reference)", tex(r["model"]), f"{r[key]:.3f}", "--", "--", "--"])
    table(p, "results.json methods[].summary[v].published and .block, published_reference.rows; reference split: "
             + ref["split"][:80] + "; resolution: " + ref["resolution"][:60], "llllll",
          ["variant", "method", "accuracy, published split", "accuracy, block folds", "macro-F1, published split",
           "macro-F1, block folds"], rows)


def _tab_conditions(recs, p):
    rec = recs["results.json"]
    rows = []
    for v in _variants(rec):
        for m in rec["methods"]:
            if not _ls(m, v):
                continue
            runs = _block_runs(m, v)
            drops = {c: M.mean_ci([r["clean"]["macro_f1"] - r[c]["macro_f1"] for r in runs if c in r])
                     for c in ("light", "defect")}
            blk = m["summary"][v]["block"]
            rows.append([v, tex(m["method_name"])] + [ci(blk[c].get(k)) for c in ("light", "defect")
                                                      for k in ("accuracy", "macro_f1")]
                        + [ci(drops["light"]), ci(drops["defect"])])
    if not rows:
        raise Skip("no block-fold runs in results.json")
    table(p, "results.json methods[].summary[v].block.{light,defect}; drop = per-run clean minus condition macro-F1 "
             "(mean, 95 percent Student interval over runs)", "llllllll",
          ["variant", "method", "accuracy, lighting", "macro-F1, lighting", "accuracy, defects", "macro-F1, defects",
           "macro-F1 drop, lighting", "macro-F1 drop, defects"], rows)


def _tab_null(recs, p):
    rows = []
    for v in _variants(recs["results.json"]):
        for m in recs["results.json"]["methods"]:
            runs = _block_runs(m, v)
            if not _ls(m, v) or not runs:
                continue
            s = m["summary"][v]["block"]
            rows.append([v, tex(m["method_name"]), ci(s["clean"].get("accuracy")), ci(s.get("null_accuracy")),
                         f"{1 / len(runs[0]['clean']['per_class_recall']):.3f}", str(s.get("null_runs", "--"))])
    if not rows:
        raise Skip("no block-fold runs in results.json")
    table(p, "results.json methods[].summary[v].block.{clean.accuracy,null_accuracy,null_runs}; chance = 1 / classes",
          "llllll", ["variant", "method", "accuracy", "null accuracy", "chance", "null runs"], rows)


def _tab_perclass(recs, p):
    rec = recs["results.json"]
    rows, header = [], []
    for v in _variants(rec):
        best = _best(rec, v)
        names = ([best] if best else []) + [b for b in BASELINES if b != best]
        ms = [m for n in names for m in rec["methods"] if m["method"] == n and _block_runs(m, v)]
        if not ms:
            continue
        cols = [np.nanmean(np.array([[np.nan if x is None else x for x in r["clean"]["per_class_recall"]]
                                     for r in _block_runs(m, v)]), axis=0) for m in ms]
        rows += [[v, str(c + 1)] + ["--" if np.isnan(col[c]) else f"{col[c]:.3f}" for col in cols]
                 for c in range(len(cols[0]))]
        header = ["variant", "class"] + [tex(m["method_name"]) for m in ms]
    if not rows:
        raise Skip("no block-fold runs in results.json")
    table(p, "results.json methods[].runs[].clean.per_class_recall, mean over block-fold runs; the best method of "
             "comparisons[v].clean.best first, then the colour and texture baselines (class = position in the split file)",
          "l" * len(header), header, rows)


def _tab_baselines(recs, p, v):
    rec = recs["results.json"]
    comp = rec.get("comparisons", {}).get(v, {})
    names = {m["method"]: m["method_name"] for m in rec["methods"]}
    rows = [[cname, tex(names.get(q["first"], q["first"])), tex(names.get(base, base)), diff(q["macro_f1"]),
             diff(q["accuracy"])]
            for c, cname in CONDS for base, pairs in comp.get(c, {}).get("baselines", {}).items() for q in pairs]
    if not rows:
        raise Skip(f"no comparisons for {v}")
    table(p, f"results.json comparisons['{v}'] (paired bootstrap over test images)", "lllll",
          ["condition", "method", "baseline", "macro-F1 difference", "accuracy difference"], rows)


def _ood(recs) -> dict:
    rec = recs.get("ood.json") or recs.get("results.json", {}).get("ood")
    if not rec:
        raise Skip("no out-of-distribution record (ood.json, or `ood` in results.json)")
    return rec


def _tab_ood(recs, p):
    ood = _ood(recs)
    rows = []
    for fam, fname in FAMILY_NAMES.items():
        for s, sname in SCORE_NAMES.items():
            r = ood["families"][fam][s]
            cells = []
            for k in ("auroc", "aupr", "fpr_at_95_tpr"):
                v = [n[s][k] for n in ood["families"][fam]["networks"]]
                cells.append(f"{r[k]:.3f} ({min(v):.3f} to {max(v):.3f})")
            rows.append([fname, sname] + cells)
    table(p, "ood.json families.<family>.<score>.{auroc,aupr,fpr_at_95_tpr} (mean over networks, then the range over "
             "families.<family>.networks[])", "lllll",
          ["novel images", "score", "AUROC", "AUPR", "FPR at 95\\% TPR"], rows)


def _runtimes(recs, p):
    d = recs["_dir"] / "runs"
    if not d.is_dir():
        raise Skip("the run manifests (runs/*.json beside the records) are not there")
    by: dict[str, dict] = {}
    for f in sorted(d.glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        if m.get("selection_run") or m.get("null") or "wall_seconds" not in m:
            continue
        g = by.setdefault(m["method"], {"name": m.get("method_name", m["method"]), "wall": [], "train": [], "gpu": []})
        g["wall"].append(m["wall_seconds"])
        if m.get("train_seconds") is not None:
            g["train"].append(m["train_seconds"])
        g["gpu"].append(m["peak_gpu_mb"])
    if not by:
        raise Skip("no run manifest with wall_seconds")
    rows = [[tex(g["name"]), str(len(g["wall"])), _median_range(g["wall"], 0),
             _median_range(g["train"], 0) if g["train"] else "--", _median_range(g["gpu"], 0)]
            for _, g in sorted(by.items())]
    table(p, "runs/*.json wall_seconds, train_seconds, peak_gpu_mb of the non-null, non-selection runs grouped by "
             "method: median [min, max]", "lllll",
          ["method", "runs", "wall seconds", "training seconds", "peak GPU MB"], rows)


def _drop(h: dict, c: str) -> dict:
    return {"diff": h[c]["ladder_drop_minus_bs1_drop"], "lo": h[c]["lo"], "hi": h[c]["hi"]}


def _tab_hypotheses(recs, p):
    rows = []
    b, s = recs.get("bs1.json"), recs.get("sequence.json")
    if b:
        g = b["macro_f1_gain_over_imagenet"]["cal_coral"]
        rows.append(["Hypothesis 1",
                     "with at most 100 labelled crops per class the method has a higher macro-F1 than the ImageNet "
                     "initialisation", "paired bootstrap of the macro-F1 gain at 10 and 100 labels",
                     b["h1a"]["verdict"], "; ".join(f"k = {k}: {diff(g[k])}" for k in ("10", "100") if k in g)])
        h = b.get("h1b", {})
        if "verdict" in h:
            rows.append(["Hypothesis 2",
                         "the accuracy of the method with all labels falls less under the lighting change and on the "
                         "defect test side than that of the best ladder method",
                         "paired bootstrap of the difference of the two drops, both conditions", h["verdict"],
                         "; ".join(f"{n}: {diff(_drop(h, c))}" for c, n in (("light", "lighting"), ("defect", "defects")))])
        else:
            NOTES.append("tab-hypotheses.tex: no row for the second hypothesis (bs1.json has no `h1b` verdict)")
    if s and "h2" in s:
        h = s["h2"]
        rows.append(["Hypothesis 3", "the temporal network places contacts closer to the truth than both baselines",
                     "paired bootstrap of the two-sided contact distance, pooled over the three lanes", h["verdict"],
                     "hidden Markov model: " + diff(h["hmm_minus_bs2_contact_distance"], 2)
                     + "; majority smoothing: " + diff(h["majority_minus_bs2_contact_distance"], 2)])
    elif s:
        NOTES.append("tab-hypotheses.tex: no row for the third hypothesis (sequence.json has no pooled `h2`)")
    if not rows:
        raise Skip("neither bs1.json nor sequence.json exists")
    table(p, "bs1.json h1a, h1b, macro_f1_gain_over_imagenet; sequence.json h2", "lllll",
          ["hypothesis", "statement", "test", "outcome", "interval"], rows)


def _fig_ladder(recs, p):
    rec = recs["results.json"]
    plt = _plt()
    vs = [v for v in _variants(rec) if any(_ls(m, v) for m in rec["methods"])]
    if not vs:
        raise Skip("no block-fold runs in results.json")
    n = len(rec["methods"])
    fig, axes = plt.subplots(len(vs), 1, figsize=(7.0, (0.28 * n + 0.9) * len(vs) + 0.4), squeeze=False)
    marks = {"clean": "o", "light": "s", "defect": "^"}
    for ax, v in zip(axes[:, 0], vs):
        ms = [m for m in rec["methods"] if _ls(m, v)]
        for k, m in enumerate(ms):
            for j, (c, cname) in enumerate(CONDS):
                e = _pt(m["summary"][v]["block"].get(c, {}).get("macro_f1"))
                if e is None:
                    continue
                y = k + (j - 1) * 0.22
                ax.plot([e[1], e[2]], [y, y], color="#000000", lw=0.8)
                ax.plot(e[0], y, marks[c], color="#000000", mfc="#ffffff" if c != "clean" else "#000000", ms=3.5,
                        label=cname if (k == 0 and v == vs[0]) else None)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels([m["method_name"] for m in ms], fontsize=6)
        ax.invert_yaxis()
        ax.set_title(v, fontsize=7, loc="left")
        ax.grid(axis="x", color="#d8d8d8", lw=0.4)
    axes[-1, 0].set_xlabel("macro-F1 on the block folds (mean and 95 percent interval over runs)")
    axes[0, 0].legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=3)
    fig.tight_layout()
    _save(fig, p)


def _best_runs(rec: dict, v: str):
    best = _best(rec, v)
    ms = [m for m in rec["methods"] if m["method"] == best] if best else []
    if not ms:
        raise Skip(f"no best method for {v} in results.json comparisons")
    runs = _block_runs(ms[0], v)
    if not runs:
        raise Skip(f"no block-fold runs of {best} on {v}")
    return best, runs


def _fig_confusion(recs, p):
    _, runs = _best_runs(recs["results.json"], V35)
    cm = sum(np.array(r["clean"]["confusion"], dtype=np.float64) for r in runs)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    im = ax.imshow(cm, cmap="Greys", vmin=0, vmax=1)
    ax.set_xlabel("predicted class (position in the split file)")
    ax.set_ylabel("true class")
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the true class")
    fig.tight_layout()
    _save(fig, p)


def _fig_calibration(recs, p):
    _, runs = _best_runs(recs["results.json"], V7)
    out = _outputs_dir("ladder")
    label, _ = _labels(V7)
    zs = [(np.load(out / f"{r['run']}.npz"), r["temperature"]) for r in runs if (out / f"{r['run']}.npz").exists()]
    if not zs:
        raise Skip(f"no test logits of the best method on {V7} in the ladder outputs")
    y_all = np.concatenate([label[z["test_idx"]] for z, _ in zs])
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    bins = M.ECE_BINS
    edges = np.linspace(0, 1, bins + 1)
    for ax, (title, scaled) in zip(axes, (("before temperature scaling", False), ("after temperature scaling", True))):
        pr = np.concatenate([M.softmax(z["test_logits"], t if scaled else 1.0) for z, t in zs])
        conf, hit = pr.max(1), pr.argmax(1) == y_all
        which = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, bins - 1)
        used = [b for b in range(bins) if (which == b).any()]
        ax.plot([0, 1], [0, 1], color="#999999", lw=0.6, ls="--")
        ax.plot([conf[which == b].mean() for b in used], [hit[which == b].mean() for b in used], "o-",
                color="#000000", ms=3, lw=0.8, mfc="#ffffff")
        ax.set_title(f"{title}: ECE {M.ece(pr, y_all):.3f}", fontsize=7)
        ax.set_xlabel("confidence")
        ax.grid(color="#d8d8d8", lw=0.4)
    axes[0].set_ylabel("accuracy")
    fig.tight_layout()
    _save(fig, p)


def _curve(score_in, score_out):
    """ROC and precision-recall points, novel images positive, higher score more novel."""
    s = np.concatenate([score_in, score_out])
    y = np.concatenate([np.zeros(len(score_in)), np.ones(len(score_out))])[np.argsort(-s, kind="stable")]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    tpr, fpr = tp / max(y.sum(), 1), fp / max((1 - y).sum(), 1)
    return np.r_[0, fpr], np.r_[0, tpr], np.r_[0, tpr], np.r_[1, tp / np.maximum(tp + fp, 1)]


def _fig_ood_roc(recs, p):
    ood = _ood(recs)
    fam = ood["families"]["held_out_lithologies"]
    out = _outputs_dir("ladder")
    files = [out / f"{ood['backbone']}__{V35}__block-0__s0__lolo{g}.npz" for g in range(len(fam["networks"]))]
    files = [f for f in files if f.exists()]
    if not files:
        raise Skip("no held-out-lithology outputs (<backbone>__DCID-512-35__block-0__s0__lolo<g>.npz)")
    label, _ = _labels(V35)
    if "torch" not in sys.modules:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")           # the scores of a figure never need the GPU
    from pipeline.ladder import ood as O
    grid = np.linspace(0, 1, 101)
    curves = {s: {"roc": [], "pr": []} for s in SCORE_NAMES}
    for f in files:
        z = np.load(f)
        novel = np.isin(label[z["test_idx"]], z["held"])
        remap = np.full(int(label.max()) + 1, -1)
        remap[z["keep"]] = np.arange(len(z["keep"]))
        f_tr, y_tr = z["f_train"].astype(np.float32), remap[label[z["train_idx"]]]
        fk, fn = z["f_test"][~novel].astype(np.float32), z["f_test"][novel].astype(np.float32)
        lk, ln = z["test_logits"][~novel], z["test_logits"][novel]
        scores = {"mahalanobis": (O.mahalanobis(f_tr, y_tr, fk), O.mahalanobis(f_tr, y_tr, fn)),
                  "energy": (O.energy(lk), O.energy(ln)), "knn": (O.knn(f_tr, fk), O.knn(f_tr, fn))}
        for s, (a, b) in scores.items():
            fpr, tpr, rec_x, prec = _curve(a, b)
            curves[s]["roc"].append(np.interp(grid, fpr, tpr))
            curves[s]["pr"].append(np.interp(grid, rec_x, prec))
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for (s, sname), ls in zip(SCORE_NAMES.items(), ("-", "--", ":")):
        axes[0].plot(grid, np.mean(curves[s]["roc"], 0), color="#000000", ls=ls, lw=0.9, label=sname)
        axes[1].plot(grid, np.mean(curves[s]["pr"], 0), color="#000000", ls=ls, lw=0.9)
    axes[0].plot([0, 1], [0, 1], color="#999999", lw=0.5)
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    for (s, sname), mk in zip(SCORE_NAMES.items(), ("o", "s", "^")):
        axes[2].plot(range(1, len(fam["networks"]) + 1), [n[s]["auroc"] for n in fam["networks"]], mk + "-",
                     color="#000000", ms=3, lw=0.6, mfc="#ffffff")
    axes[2].set_xlabel("held-out group")
    axes[2].set_ylabel("AUROC")
    axes[2].set_xticks(range(1, len(fam["networks"]) + 1))
    for ax in axes:
        ax.grid(color="#d8d8d8", lw=0.4)
    axes[0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    _save(fig, p)


# ------------------------------------------------------------------------------- pretraining (both documents)

def _tab_curve(recs, p, vision: bool):
    rows = []
    for arm in ARMS:
        for k, e in recs["bs1.json"]["curve"].get(arm, {}).items():
            if e["macro_f1"].get("mean") is None:
                continue
            rows.append([tex(ARM_NAMES[arm]), k, ci(e["macro_f1"])]
                        + ([ci(e["accuracy_light"]), ci(e["accuracy_defect"])] if vision else [str(e["macro_f1"]["n"])]))
    if not rows:
        raise Skip("bs1.json holds no curve point")
    table(p, "bs1.json curve.<arm>.<k>." + ("{macro_f1,accuracy_light,accuracy_defect}" if vision else "macro_f1.{n,mean,lo,hi}"),
          "lllll" if vision else "llll",
          ["arm", "labels per class", "macro-F1", "accuracy, lighting", "accuracy, defects"] if vision
          else ["arm", "labels per class", "macro-F1 (mean and 95\\% interval)", "runs"], rows)


def _tab_gain(recs, p):
    b = recs["bs1.json"]
    rows = [[tex(ARM_NAMES[arm]), k, diff(d), str(d["runs"]), str(d["resamples"])]
            for arm in ARMS[1:] for k, d in b["macro_f1_gain_over_imagenet"].get(arm, {}).items()]
    h = b["h1a"]
    rows += [None, ["first hypothesis", h["verdict"],
                    "label counts with a gain: " + (", ".join(map(str, h["label_counts_with_a_gain"])) or "none"), "", ""]]
    table(p, "bs1.json macro_f1_gain_over_imagenet.<arm>.<k>.{diff,lo,hi,runs,resamples}; h1a.{verdict,label_counts_with_a_gain}",
          "lllll", ["arm", "labels per class", "macro-F1 gain over ImageNet", "runs", "resamples"], rows)


def _tab_ablation(recs, p):
    rows = []
    for name in CONTRASTS:
        a, ref = name.split("_minus_")
        rows += [[f"{tex(ARM_NAMES[a])} minus {tex(ARM_NAMES[ref])}", k, diff(d), str(d["runs"]), str(d["resamples"])]
                 for k, d in recs["bs1.json"]["ablation"].get(name, {}).items()]
    table(p, "bs1.json ablation.<contrast>.<k>.{diff,lo,hi,runs,resamples}", "lllll",
          ["contrast", "labels per class", "macro-F1 difference", "runs", "resamples"], rows)


def _curve_axes(ax, rec, ks, offset_x=0):
    for i, (arm, curve) in enumerate(rec["curve"].items()):
        pts = [(x, _pt(curve[k]["macro_f1"])) for x, k in enumerate(ks) if k in curve]
        pts = [(x, e) for x, e in pts if e is not None]
        if not pts:
            continue
        x = np.array([q[0] for q in pts]) + (i - 2) * 0.06
        m, lo, hi = (np.array([q[1][j] for q in pts]) for j in range(3))
        mk, ls = STYLES.get(arm, ("o", "-"))
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker=mk, ls=ls, color="#000000", ms=3.5, lw=0.8, capsize=1.5,
                    mfc="#ffffff", label=ARM_NAMES.get(arm, arm))


def _fig_bs1_curve(recs, p):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ks = ("0",) + KS
    _curve_axes(ax, recs["bs1.json"], ks)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("labelled real crops per class")
    ax.set_ylabel("macro-F1 (block folds, 95% interval)")
    ax.legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax.grid(color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _fig_curve(recs, p):
    """The learning curves with k = 0 on a broken axis: pretraining alone sits left of the break."""
    plt = _plt()
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 4], "wspace": 0.05})
    _curve_axes(a0, recs["bs1.json"], ("0",))
    _curve_axes(a1, recs["bs1.json"], ("",) + KS)          # position 0 is the k = 0 panel's, left empty here
    a0.set_xticks([0])
    a0.set_xticklabels(["0"])
    a0.set_xlim(-0.5, 0.5)
    a1.set_xticks(range(1, len(KS) + 1))
    a1.set_xticklabels(KS)
    a1.set_xlim(0.5, len(KS) + 0.5)
    a0.spines["right"].set_visible(False)
    a1.spines["left"].set_visible(False)
    a1.tick_params(left=False)
    for ax in (a0, a1):
        ax.grid(color="#d8d8d8", lw=0.4)
    a0.set_ylabel("macro-F1 (block folds, 95% interval)")
    fig.subplots_adjust(bottom=0.2)
    fig.supxlabel("labelled real crops per class", fontsize=8)
    a1.legend(frameon=False, fontsize=6, loc="lower right")
    _save(fig, p)


def _fig_gain(recs, p):
    rec = recs["bs1.json"]
    g = rec["macro_f1_gain_over_imagenet"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    for i, arm in enumerate(ARMS[1:]):
        pts = [(x, g[arm][k]) for x, k in enumerate(KS) if k in g.get(arm, {})]
        if not pts:
            continue
        x = np.array([q[0] for q in pts]) + (i - 1.5) * 0.08
        m, lo, hi = (np.array([q[1][j] for q in pts]) for j in ("diff", "lo", "hi"))
        mk, ls = STYLES[arm]
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker=mk, ls=ls, color="#000000", ms=3.5, lw=0.7, capsize=1.5,
                    mfc="#ffffff", label=ARM_NAMES[arm])
    ax.axhline(0, color="#000000", lw=0.6)
    ax.set_xticks(range(len(KS)))
    ax.set_xticklabels(KS)
    ax.set_xlabel("labelled real crops per class")
    ax.set_ylabel("macro-F1 gain over ImageNet (95% interval)")
    ax.set_title("label counts of at most 100 with a gain: "
                 + (", ".join(map(str, rec["h1a"]["label_counts_with_a_gain"])) or "none"), fontsize=6)
    ax.legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _comparator(recs):
    b, lad = recs["bs1.json"], recs.get("results.json")
    if lad is None:
        raise Skip("the comparator's accuracies come from results.json, which does not exist")
    h = _need(b, "h1b")
    if "light" not in h or "defect" not in h:
        raise Skip("bs1.json h1b holds no tested drops (`light`, `defect`)")
    ms = [m for m in lad["methods"] if m["method"] == h["ladder_method"]]
    s = ms[0]["summary"].get(b["variant"], {}).get("block") if ms else None
    if not s:
        raise Skip(f"results.json holds no block-fold runs of {h['ladder_method']} on {b['variant']}")
    return h, ms[0], s


def _tab_robust(recs, p):
    h, m, s = _comparator(recs)
    pa = recs["bs1.json"]["curve"]["cal_coral"]["all"]
    rows = [[tex(ARM_NAMES["cal_coral"]) + " (all labels)"] + [ci(pa[f"accuracy_{c}"]) for c, _ in CONDS],
            [tex(m["method_name"]) + " (comparator)"] + [ci(s[c]["accuracy"]) for c, _ in CONDS], None,
            ["drop of the comparator minus drop of the method", "--", diff(_drop(h, "light")), diff(_drop(h, "defect"))],
            ["outcome (both conditions, lighting, defects)", h["verdict"], h["light"]["verdict"], h["defect"]["verdict"]]]
    table(p, "bs1.json curve.cal_coral.all.accuracy_*, h1b.{light,defect,verdict}; results.json comparator summary",
          "llll", ["row", "clean", "lighting", "defects"], rows)


def _fig_robust(recs, p):
    h, m, s = _comparator(recs)
    pa = recs["bs1.json"]["curve"]["cal_coral"]["all"]
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [3, 2]})
    for j, (name, get) in enumerate(((ARM_NAMES["cal_coral"], lambda c: pa[f"accuracy_{c}"]),
                                     (m["method_name"], lambda c: s[c]["accuracy"]))):
        for i, (c, _) in enumerate(CONDS):
            e = _pt(get(c))
            if e is None:
                continue
            x = i + (j - 0.5) * 0.25
            ax.plot([x, x], [e[1], e[2]], color="#000000", lw=0.8)
            ax.plot(x, e[0], "os"[j], color="#000000", mfc="#ffffff" if j else "#000000", ms=4,
                    label=name if i == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels([n for _, n in CONDS])
    ax.set_ylabel("accuracy (95% interval)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", color="#d8d8d8", lw=0.4)
    for i, c in enumerate(("light", "defect")):
        bx.plot([i, i], [h[c]["lo"], h[c]["hi"]], color="#000000", lw=0.8)
        bx.plot(i, h[c]["ladder_drop_minus_bs1_drop"], "o", color="#000000", ms=4)
    bx.axhline(0, color="#000000", lw=0.6)
    bx.set_xticks(range(2))
    bx.set_xticklabels(["lighting", "defects"])
    bx.set_xlim(-0.6, 1.6)
    bx.set_ylabel("drop of the comparator minus drop of the method")
    bx.grid(axis="y", color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _fig_ablation_gp(recs, p):
    rec = recs["bs1.json"]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ks = ("0",) + KS
    for i, name in enumerate(CONTRASTS):
        c = rec["ablation"].get(name, {})
        pts = [(x, c[k]) for x, k in enumerate(ks) if k in c]
        if not pts:
            continue
        x = np.array([q[0] for q in pts]) + (i - 1) * 0.08
        m, lo, hi = (np.array([q[1][j] for q in pts]) for j in ("diff", "lo", "hi"))
        a, ref = name.split("_minus_")
        ax.errorbar(x, m, yerr=[m - lo, hi - m], marker="osv"[i], ls=["-", "--", ":"][i], color="#000000", ms=3.5,
                    lw=0.7, capsize=1.5, mfc="#ffffff", label=f"{ARM_SHORT[a]} minus {ARM_SHORT[ref]}")
    ax.axhline(0, color="#000000", lw=0.6)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("labelled real crops per class")
    ax.set_ylabel("macro-F1 difference (95% interval)")
    ax.legend(frameon=False, fontsize=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax.grid(color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _per_class(recs):
    b = recs["bs1.json"]
    runs = _bs1_runs(b, ks=("100", "all"))
    label, names = _labels(b["variant"])
    out = {}
    for key, zs in runs.items():
        rec = []
        for z in zs:
            y, pred = label[z["test_idx"]], z["clean"].argmax(1)
            rec.append([float((pred[y == c] == c).mean()) if (y == c).any() else np.nan for c in range(len(names))])
        out[key] = np.nanmean(np.array(rec), axis=0)
    return out, names


def _tab_per_class(recs, p):
    rec, names = _per_class(recs)
    keys = [(a, k) for k in ("100", "all") for a in ARMS if (a, k) in rec]
    table(p, "run logits of the pretraining arms `clean` at `test_idx` against the split labels: recall per class, mean over folds and seeds",
          "l" * (1 + len(keys)), ["class"] + [f"{ARM_SHORT[a]}, k = {k}" for a, k in keys],
          [[tex(n)] + [f"{rec[key][c]:.3f}" for key in keys] for c, n in enumerate(names)])


def _fig_per_class(recs, p):
    rec, names = _per_class(recs)
    keys = [(a, k) for k in ("100", "all") for a in ARMS if (a, k) in rec]
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(names) + 1.4))
    im = ax.imshow(np.array([rec[key] for key in keys]).T, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{ARM_SHORT[a]}\nk = {k}" for a, k in keys], fontsize=5)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03, label="recall")
    fig.tight_layout()
    _save(fig, p)


def _tab_cost(recs, p):
    pre = _outputs_dir("pretrain")
    runs = _bs1_runs(recs["bs1.json"], ks=KS)
    rows = []
    for arm in ARMS:
        pt = [json.loads(f.read_text(encoding="utf-8"))["seconds"] for f in sorted(pre.glob(f"pretrain-{arm}-*-s*.json"))]
        ft = [_median_range([float(z["seconds"]) for z in runs[(arm, k)]]) if (arm, k) in runs else "--" for k in KS]
        rows.append([tex(ARM_NAMES[arm]), _median_range(pt) if pt else "--"] + ft)
    table(p, "<models root>/bs1/pretrain-<arm>-<fold>-s<seed>.json seconds; the `seconds` of each run output in "
             "<data root>/corelog/bs1 (median [min, max] over folds and seeds)", "l" * (2 + len(KS)),
          ["arm", "pretraining seconds"] + [f"fine-tuning seconds, k = {k}" for k in KS], rows)


def _fig_feature_gap(recs, p):
    g = _need(recs["bs1.json"], "feature_gap")
    per_arm = {a: g["per_arm"][a] for a in ARMS if a in g["per_arm"]}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    w = 0.38
    for i, arm in enumerate(per_arm):
        for j, st in enumerate(("cal", "uncal")):
            if st not in per_arm[arm]:
                continue
            pool = per_arm[arm][st]["pooled"]
            mg, bu = _pt(pool["mean_gap"]), _pt(pool["bures"])
            x = i + (j - 0.5) * w
            ax.bar(x, mg[0], w * 0.9, color="#ffffff" if j else "#999999", edgecolor="#000000", lw=0.5,
                   label="mean gap" if (i == 0 and j == 0) else None)
            ax.bar(x, bu[0], w * 0.9, bottom=mg[0], color="#555555" if j else "#000000", edgecolor="#000000", lw=0.5,
                   label="covariance gap" if (i == 0 and j == 0) else None)
            ax.plot([x, x], [mg[0] + bu[1], mg[0] + bu[2]], color="#000000", lw=0.7)
    ax.set_xticks(range(len(per_arm)))
    ax.set_xticklabels([ARM_SHORT[a] for a in per_arm], fontsize=6, rotation=20)
    ax.set_ylabel("gap between generated and real features")
    ax.set_title("left bar: calibrated set, right bar: uncalibrated set", fontsize=6)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    _save(fig, p)
    share = "; ".join(f"{a}: {c['share']:.3f} of {c['n']}" for a, c in g["cal_closer_than_uncal"].items()
                      if c["share"] is not None)
    p.with_name(p.stem + ".caption.tex").write_text(
        "% generated by scripts/manuscript_results.py from bs1.json feature_gap; do not edit\n"
        f"% cal_closer_than_uncal (share of fold-seed pairs where the calibrated set is closer): {share}\n"
        f"% bound_holds_share {g['bound_holds_share']} of {g['bound_holds_n']}\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------ sequences

def _lanes(rec: dict) -> dict:
    return _need(rec, "variants")


def _tab_seq_main(recs, p):
    rows = []
    for lane, d in _lanes(recs["sequence.json"]).items():
        for k, name in SEQ_METHODS:
            m = d["mean"][k]
            rows.append([tex(lane), name, f"{m['contact_distance']:.2f}", f"{m['contact_error']:.2f}",
                         f"{m['false_contacts_per_100']:.2f}", f"{m['interval_f1']:.3f}", f"{m['accuracy']:.3f}"])
    table(p, "sequence.json variants[].mean", "lllllll",
          ["lane", "method", "contact distance", "contact error", "false contacts / 100", "interval F1",
           "window accuracy"], rows)


def _tab_h2(recs, p):
    rec = recs["sequence.json"]
    tests = [(lane, d["h2"]) for lane, d in _lanes(rec).items()]
    if "h2" in rec:
        tests.append(("all lanes pooled", rec["h2"]))
    else:
        NOTES.append(f"{p.name}: no pooled row (sequence.json has no root `h2`)")
    rows = [[tex(lane), bname, diff(h[f"{base}_minus_bs2_contact_distance"], 2),
             diff(h[f"bs2_minus_{base}_interval_f1"]), str(h["n_sequences"]), h["verdict"]]
            for lane, h in tests for base, bname in (("hmm", "hidden Markov model"), ("majority", "majority smoothing"))]
    table(p, "sequence.json variants[].h2, h2", "llllll",
          ["lane", "baseline", "distance: baseline minus network", "interval F1: network minus baseline", "sequences",
           "verdict"], rows)


def _tab_main_lanes(recs, p):
    rows = []
    for lane, d in _lanes(recs["sequence.json"]).items():
        ps = _need(d, "per_sequence")
        for k, name in SEQ_METHODS:
            rows.append([tex(lane), name] + [ci(_boot(ps[k][m]), 3 if m in ("interval_f1", "accuracy") else 2)
                                             for m in ("contact_distance", "contact_error", "false_contacts_per_100",
                                                       "interval_f1", "accuracy")])
    table(p, "sequence.json variants[].per_sequence.<method>.<metric>: mean over test sequences with a 95 percent "
             "percentile bootstrap interval (2000 resamples, seed 0)", "lllllll",
          ["lane", "method", "contact distance", "contact error", "false contacts / 100", "interval F1",
           "window accuracy"], rows)


def _tab_chosen(recs, p):
    rows = [[tex(lane), str(f["fold"]), str(f["chosen"]["majority_width"]), str(f["chosen"]["hmm_stay"]),
             str(f["chosen"]["bs2_threshold"]), "{train}/{val}/{test}".format(**f["n_sequences_built"]),
             str(f["n_test_sequences"]), str(f["n_test_contacts"])]
            for lane, d in _lanes(recs["sequence.json"]).items() for f in d["folds"]]
    table(p, "sequence.json variants[].folds[].{chosen,n_sequences_built,n_test_sequences,n_test_contacts}", "llllllll",
          ["lane", "fold", "majority width", "hidden Markov stay", "contact threshold",
           "sequences built (train/val/test)", "test sequences", "test contacts"], rows)


def _holes(recs):
    lane = _need(recs["sequence.json"], "variants", "S-SEQ")
    hs = [(f["fold"], h) for f in lane["folds"] for h in f.get("holes", [])]
    if not hs:
        raise Skip("S-SEQ holds no per-hole rows (folds[].holes)")
    return sorted(hs, key=lambda t: (t[1]["suite"], t[1]["quality"], t[0], t[1]["hole"]))


def _tab_holes(recs, p):
    rows = [[str(f), tex(h["hole"]), tex(h["suite"]), tex(h["quality"])]
            + [f"{h[k]['contact_distance']:.2f}" for k in ("majority", "hmm", "bs2")] for f, h in _holes(recs)]
    table(p, "sequence.json variants.S-SEQ.folds[].holes[].{hole,suite,quality,majority,hmm,bs2}.contact_distance",
          "lllllll", ["fold", "hole", "suite", "quality", "majority smoothing", "hidden Markov model",
                      "temporal network"], rows)


def _tab_ablation_results(recs, p):
    rows = []
    for lane, d in _lanes(recs["sequence.json"]).items():
        ab = _need(d, "ablation")
        full = d["mean"]["bs2"]
        rows.append([tex(lane), "full method", f"{full['contact_distance']:.2f}",
                     f"{full['false_contacts_per_100']:.2f}", f"{full['interval_f1']:.3f}", "--"])
        for name, a in ab.items():
            m = a["mean"]
            rows.append([tex(lane), ABLATION_NAMES.get(name, tex(name)), f"{m['contact_distance']:.2f}",
                         f"{m['false_contacts_per_100']:.2f}", f"{m['interval_f1']:.3f}",
                         diff(a["ablation_minus_full_contact_distance"])])
    table(p, "sequence.json variants.<lane>.ablation.<name>.{mean,ablation_minus_full_contact_distance}; the full "
             "method is variants.<lane>.mean.bs2", "llllll",
          ["lane", "variant of the method", "contact distance", "false contacts / 100", "interval F1",
           "distance: variant minus full"], rows)


def _fig_main_lanes(recs, p):
    lanes = _lanes(recs["sequence.json"])
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for j, (k, name) in enumerate(SEQ_METHODS):
        for i, (lane, d) in enumerate(lanes.items()):
            e = _pt(_boot(_need(d, "per_sequence")[k]["contact_distance"]))
            x = i + (j - 1.5) * 0.18
            ax.plot([x, x], [e[1], e[2]], color="#000000", lw=0.8)
            ax.plot(x, e[0], "os^v"[j], color="#000000", mfc=["#000000", "#ffffff", "#999999", "#ffffff"][j], ms=4,
                    label=name if i == 0 else None)
    ax.set_xticks(range(len(lanes)))
    ax.set_xticklabels(list(lanes), fontsize=7)
    ax.set_ylabel("two-sided contact distance (windows)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _fig_differences(recs, p):
    rec = recs["sequence.json"]
    tests = [(lane, d["h2"]) for lane, d in _lanes(rec).items()]
    if "h2" in rec:
        tests.append(("pooled", rec["h2"]))
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    specs = ((axes[0], "contact distance: baseline minus network (windows)",
              (("hmm_minus_bs2_contact_distance", "hidden Markov model"),
               ("majority_minus_bs2_contact_distance", "majority smoothing"))),
             (axes[1], "interval F1: network minus baseline",
              (("bs2_minus_hmm_interval_f1", "hidden Markov model"),
               ("bs2_minus_majority_interval_f1", "majority smoothing"))))
    for ax, xlab, keys in specs:
        for j, (key, name) in enumerate(keys):
            for i, (lane, h) in enumerate(tests):
                d, y = h[key], i + (j - 0.5) * 0.25
                ax.plot([d["lo"], d["hi"]], [y, y], color="#000000", lw=0.8)
                ax.plot(d["diff"], y, "os"[j], color="#000000", mfc="#ffffff" if j else "#000000", ms=4,
                        label=name if i == 0 else None)
        ax.axvline(0, color="#000000", lw=0.6)
        ax.set_xlabel(xlab, fontsize=7)
        ax.grid(axis="x", color="#d8d8d8", lw=0.4)
    axes[0].set_yticks(range(len(tests)))
    axes[0].set_yticklabels([t[0] for t in tests], fontsize=7)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    _save(fig, p)


def _example_panel(ax_c, ax_q, ex, title):
    from pipeline.ladder import sequences as Q
    rows = [("true", ex["label"])] + [(n, ex[k]) for k, n in SEQ_METHODS]
    for y, (_, path) in enumerate(rows):
        ax_c.vlines(Q.contacts_of(np.asarray(path)), y - 0.35, y + 0.35, color="#000000", lw=1.0)
    ax_c.set_yticks(range(len(rows)))
    ax_c.set_yticklabels([r[0] for r in rows], fontsize=6)
    ax_c.invert_yaxis()
    ax_c.set_title(title, fontsize=7, loc="left")
    ax_q.plot(np.arange(len(ex["contact_probability"])), ex["contact_probability"], color="#000000", lw=0.8)
    ax_q.set_ylim(0, 1)
    ax_q.set_ylabel("contact probability", fontsize=6)
    ax_q.set_xlabel("window position along the sequence")
    for ax in (ax_c, ax_q):
        ax.set_xlim(0, len(ex["label"]))
        ax.grid(axis="x", color="#d8d8d8", lw=0.4)


def _examples(rec, lanes):
    got = [(lane, d["examples"][0]) for lane, d in _lanes(rec).items() if lane in lanes and d.get("examples")]
    if not got:
        raise Skip("the record holds no `examples` for " + ", ".join(lanes))
    return got


def _fig_example_sequence(recs, p):
    got = _examples(recs["sequence.json"], [V7, "S-SEQ"])
    plt = _plt()
    fig, axes = plt.subplots(2 * len(got), 1, figsize=(7.0, 3.6 * len(got)),
                             gridspec_kw={"height_ratios": [3, 1] * len(got)}, squeeze=False)
    for i, (lane, ex) in enumerate(got):
        _example_panel(axes[2 * i, 0], axes[2 * i + 1, 0], ex, lane)
    fig.tight_layout()
    _save(fig, p)


def _fig_seq_example(recs, p):
    lane, ex = _examples(recs["sequence.json"], ["S-SEQ"])[0]
    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.6), gridspec_kw={"height_ratios": [3, 1]})
    _example_panel(axes[0], axes[1], ex, lane)
    fig.tight_layout()
    _save(fig, p)


def _fig_seq_distance(recs, p):
    lanes = _lanes(recs["sequence.json"])
    plt = _plt()
    fig, axes = plt.subplots(1, len(lanes), figsize=(7.0, 2.8), sharey=True, squeeze=False)
    for ax, (lane, d) in zip(axes[0], lanes.items()):
        ps = _need(d, "per_sequence")
        bp = ax.boxplot([ps[k]["contact_distance"] for k, _ in SEQ_METHODS], widths=0.5, patch_artist=True,
                        medianprops={"color": "#000000"}, flierprops={"markersize": 2})
        for patch, c in zip(bp["boxes"], GREYS):
            patch.set_facecolor(c)
            patch.set_linewidth(0.5)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(["classifier", "majority", "Markov", "network"], fontsize=5, rotation=25)
        ax.set_title(lane, fontsize=7)
        ax.grid(axis="y", color="#d8d8d8", lw=0.4)
    axes[0][0].set_ylabel("two-sided contact distance (windows)")
    fig.tight_layout()
    _save(fig, p)


def _fig_distance_vs_setting(recs, p):
    lanes = _lanes(recs["sequence.json"])
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    names = (("majority_width", "majority width (windows)"), ("hmm_stay", "hidden Markov stay probability"),
             ("bs2_threshold", "contact threshold"))
    seen = False
    for i, (lane, d) in enumerate(lanes.items()):
        for ax, (key, xl) in zip(axes, names):
            curves = [f["curves"][key] for f in d["folds"] if "curves" in f]
            if not curves:
                continue
            seen = True
            xs = sorted(curves[0], key=float)
            ax.plot([float(x) for x in xs], [np.mean([c[x] for c in curves if x in c]) for x in xs], color="#000000",
                    lw=0.8, ls=["-", "--", ":"][i % 3], label=lane)
            where = {float(x): x for x in xs}
            for f in d["folds"]:
                x = where.get(float(f["chosen"][key]))
                if x is not None:
                    ax.plot(float(x), np.mean([c[x] for c in curves if x in c]), "o", color="#000000", mfc="#ffffff", ms=4)
            ax.set_xlabel(xl, fontsize=7)
    if not seen:
        raise Skip("no fold of the record holds the validation `curves`")
    axes[0].set_ylabel("validation contact distance (windows)")
    axes[0].legend(frameon=False, fontsize=5)
    for ax in axes:
        ax.grid(color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _fig_per_hole(recs, p):
    hs = _holes(recs)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for j, (k, name) in enumerate(SEQ_METHODS[1:]):
        ax.plot(range(len(hs)), [h[k]["contact_distance"] for _, h in hs], "osv"[j], color="#000000",
                mfc=["#000000", "#ffffff", "#999999"][j], ms=3.5, ls="none", label=name)
    ax.set_xticks(range(len(hs)))
    ax.set_xticklabels([f"{h['suite']}\n{h['quality']}" for _, h in hs], fontsize=5, rotation=90)
    ax.set_ylabel("two-sided contact distance (windows)")
    ax.legend(frameon=False, fontsize=6)
    ax.grid(axis="y", color="#d8d8d8", lw=0.4)
    fig.tight_layout()
    _save(fig, p)


def _fig_ablation_cl(recs, p):
    lanes = _lanes(recs["sequence.json"])
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    for i, (lane, d) in enumerate(lanes.items()):
        ab, full = _need(d, "ablation"), d["mean"]["bs2"]
        for r, name in enumerate(n for n in ABLATION_NAMES if n in ab):
            a, y = ab[name], r + (i - 1) * 0.22
            dk, f1 = a["ablation_minus_full_contact_distance"], a["full_minus_ablation_interval_f1"]
            mk = "osv"[i % 3]
            axes[0].plot([dk["lo"], dk["hi"]], [y, y], color="#000000", lw=0.8)
            axes[0].plot(dk["diff"], y, mk, color="#000000", mfc="#ffffff", ms=3.5, label=lane if r == 0 else None)
            axes[1].plot(a["mean"]["false_contacts_per_100"] - full["false_contacts_per_100"], y, mk, color="#000000",
                         mfc="#ffffff", ms=3.5)
            axes[2].plot([-f1["hi"], -f1["lo"]], [y, y], color="#000000", lw=0.8)
            axes[2].plot(-f1["diff"], y, mk, color="#000000", mfc="#ffffff", ms=3.5)
    shown = [n for n in ABLATION_NAMES if any(n in d.get("ablation", {}) for d in lanes.values())]
    axes[0].set_yticks(range(len(shown)))
    axes[0].set_yticklabels([ABLATION_NAMES[n] for n in shown], fontsize=6)
    axes[0].invert_yaxis()
    for ax, xl in zip(axes, ("contact distance", "false contacts per 100", "interval F1")):
        ax.axvline(0, color="#000000", lw=0.6)
        ax.set_xlabel(f"{xl}: variant minus full method", fontsize=6)
        ax.grid(axis="x", color="#d8d8d8", lw=0.4)
    axes[0].legend(frameon=False, fontsize=5)
    fig.tight_layout()
    _save(fig, p)


def _waits_for_parity(recs, p):
    raise Skip("waits for the parity record (corelog.parity/v1, BL-008: model sizes and measured browser latency); "
               "its schema and producer are not written yet")


# ---------------------------------------------------------------------------------------------------- the wiring

_L, _B, _S, _N = ("results.json",), ("bs1.json",), ("sequence.json",), ()
ITEMS: dict[str, list] = {d: [] for d in DOCS}
for _doc, _name, _needs, _fn in [
    (RV, "fig-ladder-macrof1.pdf", _L, _fig_ladder), (RV, "fig-size-latency.pdf", _N, _waits_for_parity),
    (RV, "fig-confusion.pdf", _L, _fig_confusion), (RV, "fig-calibration.pdf", _L, _fig_calibration),
    (RV, "fig-ood-roc.pdf", _N, _fig_ood_roc), (RV, "fig-bs1-curve.pdf", _B, _fig_bs1_curve),
    (RV, "fig-seq-example.pdf", _S, _fig_seq_example), (RV, "fig-seq-distance.pdf", _S, _fig_seq_distance),
    (RV, "tab-ladder-7.tex", _L, lambda r, p: _tab_ladder(r, p, V7)),
    (RV, "tab-ladder-35.tex", _L, lambda r, p: _tab_ladder(r, p, V35)),
    (RV, "tab-ladder-published.tex", _L, _tab_published), (RV, "tab-conditions.tex", _L, _tab_conditions),
    (RV, "tab-null.tex", _L, _tab_null), (RV, "tab-perclass.tex", _L, _tab_perclass),
    (RV, "tab-ood-ladder.tex", _N, _tab_ood), (RV, "tab-bs1-curve.tex", _B, lambda r, p: _tab_curve(r, p, True)),
    (RV, "tab-bs1-gain.tex", _B, _tab_gain), (RV, "tab-bs1-ablation.tex", _B, _tab_ablation),
    (RV, "tab-seq-main.tex", _S, _tab_seq_main), (RV, "tab-seq-contacts.tex", _S, _tab_h2),
    (RV, "tab-runtimes.tex", _L, _runtimes), (RV, "tab-hypotheses.tex", _N, _tab_hypotheses),
    (RV, "tab-baselines-7.tex", _L, lambda r, p: _tab_baselines(r, p, V7)),
    (RV, "tab-baselines-35.tex", _L, lambda r, p: _tab_baselines(r, p, V35)),
    (GP, "fig-curve.pdf", _B, _fig_curve), (GP, "fig-gain.pdf", _B, _fig_gain), (GP, "fig-robust.pdf", _B, _fig_robust),
    (GP, "fig-ablation.pdf", _B, _fig_ablation_gp), (GP, "fig-per-class.pdf", _B, _fig_per_class),
    (GP, "fig-feature-gap.pdf", _B, _fig_feature_gap),
    (GP, "tab-main-curve.tex", _B, lambda r, p: _tab_curve(r, p, False)), (GP, "tab-gain.tex", _B, _tab_gain),
    (GP, "tab-robust.tex", _B, _tab_robust), (GP, "tab-ablation.tex", _B, _tab_ablation),
    (GP, "tab-per-class.tex", _B, _tab_per_class), (GP, "tab-cost.tex", _B, _tab_cost),
    (CL, "fig-main-lanes.pdf", _S, _fig_main_lanes), (CL, "fig-differences.pdf", _S, _fig_differences),
    (CL, "fig-example-sequence.pdf", _S, _fig_example_sequence),
    (CL, "fig-distance-vs-setting.pdf", _S, _fig_distance_vs_setting), (CL, "fig-per-hole.pdf", _S, _fig_per_hole),
    (CL, "fig-ablation.pdf", _S, _fig_ablation_cl), (CL, "tab-main-lanes.tex", _S, _tab_main_lanes),
    (CL, "tab-h2.tex", _S, _tab_h2), (CL, "tab-chosen.tex", _S, _tab_chosen), (CL, "tab-holes.tex", _S, _tab_holes),
    (CL, "tab-ablation-results.tex", _S, _tab_ablation_results),
]:
    ITEMS[_doc].append((_name, _needs, _fn))


def run_doc(doc: str, recs: dict, folder: Path) -> tuple[list[Path], list[str]]:
    folder.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    for name, needs, fn in ITEMS[doc]:
        missing = [n for n in needs if n not in recs]
        if missing:
            skipped.append(f"{doc}/{name}: needs {', '.join(missing)} (no record)")
            continue
        try:
            fn(recs, folder / name)
        except Skip as e:
            skipped.append(f"{doc}/{name}: {e}")
            continue
        except KeyError as e:
            skipped.append(f"{doc}/{name}: the record has no key {e}")
            continue
        done.append(folder / name)
    return done, skipped


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--doc", choices=(*DOCS, "all"), default="all")
    ap.add_argument("--out", type=Path, default=None,
                    help="write to <out>/<doc>/ instead of the document's figures folder")
    ap.add_argument("--records", type=Path, default=ROOT / "data" / "derived" / "ladder")
    a = ap.parse_args(argv)
    recs: dict = {"_dir": a.records}
    for name in ("results.json", "ood.json", "bs1.json", "sequence.json"):
        if (a.records / name).exists():
            recs[name] = json.loads((a.records / name).read_text(encoding="utf-8"))
    NOTES.clear()
    for doc in DOCS if a.doc == "all" else (a.doc,):
        done, skipped = run_doc(doc, recs, (a.out / doc) if a.out else doc_folder(doc))
        for p in done:
            print(f"wrote {p}")
        for s in skipped:
            print(f"skipped {s}")
    for n in NOTES:
        print(f"note {n}")


if __name__ == "__main__":
    main()
