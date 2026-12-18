"""The figures of the technical report and of the two method manuscripts that read data, not results: the block split
along the core, example crops under the three test conditions, one tray of the synthetic sequence lane, the data study,
the generated sets, the schedules and the closed forms of the contacts manuscript. Each figure is drawn from a committed
file, a cache or the code's own constants, never from a number typed here, and written as a PDF.

Usage (from the repository root, with the precompute venv):
    python scripts/manuscript_figures.py <figure> --out <folder> [--training <training root>] [--data <bs1 data folder>]
figures:
  split       data/derived/dcid/splits.json
  crops       the crop caches and the lit and defect caches
  sseq        the S-SEQ strips and their truth
  fidelity    calibrated analogues of fold 0 measured against the vectors they were rendered from
  lag         data/derived/dcid/measure.json (lag_similarity)
  reader      data/derived/dcid/measure.json (block_split.<variant>.nearest_neighbour_reader)
  analogues   real crops, defect crops and the calibrated and uncalibrated analogues of fold 0 (caches, plan files)
  appearance  the ten appearance fields of the real training side and of both generated sets (calibration record, caches)
  schedule    the learning-rate schedules and the alignment weight, from bs1.PRETRAIN, bs1.FINETUNE and train.RECIPE
  rseq        how an R-SEQ sequence is built (splits.json, sequences.build)
  majority    the closed forms of majority smoothing (the equations of the contacts manuscript, bs2.WIDTHS)
The training root holds the caches (default: $CORELOG_TRAINING); the data folder holds calibration-<fold>.json (default:
bs1.dirs(), that is $CORELOG_DATA/corelog/bs1). `all` runs every figure and lists those it skipped for a missing input.

The result figures are drawn by the record scripts once the runs end; this script never reads a run.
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

from pipeline.ladder import sequences as Q  # noqa: E402
from pipeline.ladder import split as S  # noqa: E402

MEASURE = ROOT / "data" / "derived" / "dcid" / "measure.json"
GREYS = ("#000000", "#4d4d4d", "#808080", "#b3b3b3", "#d9d9d9")

# role colours, distinct in grey: train light, validation mid, test dark, guards hatched white
ROLE_STYLE = {S.TRAIN: ("#d9d9d9", "training side"), S.VAL: ("#8c8c8c", "validation block"),
              S.TEST: ("#262626", "test block"), S.GUARD: ("#ffffff", "guard"),
              S.VAL_GUARD: ("#f2f2f2", "validation guard")}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})
    return plt


def short(name: str) -> str:
    """'3.Gray siltstone' to 'Gray siltstone'."""
    return name.split(".", 1)[1] if "." in name else name


def fig_split(out: Path) -> list[Path]:
    """For each variant: the role of every image of every class along its source sequence (rank), fold by fold."""
    plt = _plt()
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    codes = sorted(ROLE_STYLE)
    cmap = ListedColormap([ROLE_STYLE[c][0] for c in codes])
    written = []
    for variant, folds_shown, rows in (("DCID-512-7", range(5), None), ("DCID-512-35", (0,), 35)):
        lay = S.layout(S.members_from_splits(variant), variant)
        n_c = len(lay.classes)
        width = 600                                   # resample each class sequence onto a common axis
        panels = list(folds_shown)
        fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 0.35 + (0.16 * n_c if rows else 0.17 * n_c) * len(panels)),
                                 squeeze=False)
        for ax, f in zip(axes[:, 0], panels):
            role = S.roles(lay, f"block-{f}")
            img = np.zeros((n_c, width), dtype=np.int64)
            for c in range(n_c):
                mine = np.flatnonzero(lay.label == c)
                order = mine[np.argsort(lay.rank[mine])]
                pick = order[np.linspace(0, len(order) - 1, width).round().astype(int)]
                img[c] = role[pick]
            ax.imshow(img, aspect="auto", cmap=cmap, vmin=min(codes), vmax=max(codes), interpolation="nearest")
            ax.set_yticks(range(n_c))
            ax.set_yticklabels([short(c) for c in lay.classes], fontsize=5 if n_c > 10 else 7)
            ax.set_xticks([0, width // 2, width - 1])
            ax.set_xticklabels(["first", "middle", "last"])
            ax.set_ylabel(f"fold {f}", fontsize=8)
            for c in range(n_c + 1):
                ax.axhline(c - 0.5, color="#000000", lw=0.3)
        axes[-1, 0].set_xlabel("position of the image in its class's source sequence (rank, resampled to a common axis)")
        handles = [Patch(facecolor=ROLE_STYLE[c][0], edgecolor="#000000", lw=0.4, label=ROLE_STYLE[c][1]) for c in codes]
        fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.97 if len(panels) > 1 else 0.9))
        p = out / f"fig-split-{variant.lower()}.pdf"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)
    return written


def fig_crops(out: Path, training: Path) -> list[Path]:
    """One crop per class of DCID-512-7: clean, the same crop under the lighting change, and a defect image of that
    class from the defect set's published test side."""
    plt = _plt()
    from pipeline.ladder import light
    from pipeline.ladder.cache import load as load_cache
    from pipeline.ladder.train import NOISE
    variant = "DCID-512-7"
    arr, members = load_cache(training, variant)
    lit = light.load(training, variant, len(members))
    lay = S.layout(members, variant)
    narr, nmem = load_cache(training, NOISE[variant])
    rng = np.random.default_rng(7)
    test0 = S.roles(lay, "block-0") == S.TEST
    n_c = len(lay.classes)
    fig, axes = plt.subplots(3, n_c, figsize=(7.0, 3.3))
    for c, name in enumerate(lay.classes):
        i = int(rng.choice(np.flatnonzero((lay.label == c) & test0)))
        folder = name
        d = [k for k, m in enumerate(nmem) if m.split("/")[2] == "test" and m.split("/")[3] == folder]
        j = int(rng.choice(d))
        for r, (img, title) in enumerate(((arr[i], "clean"), (lit[i], "lighting change"), (narr[j], "defect set"))):
            ax = axes[r, c]
            ax.imshow(np.asarray(img))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(title, fontsize=7)
            if r == 0:
                ax.set_title(short(name), fontsize=7)
    fig.tight_layout(pad=0.3)
    p = out / "fig-crops-conditions.pdf"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return [p]


def fig_sseq(out: Path, training: Path, hole: str = "porphyry-00") -> list[Path]:
    """The first tray of one synthetic hole: its four channels, the true contacts (dashed), the centre of every
    224-pixel window taken every 56 pixels (ticks below each channel) and one window drawn whole (channel 1); the
    lithology at a window's centre column is its label."""
    plt = _plt()
    d = training / "sseq"
    plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    truth = json.loads((d / "truth.json").read_text(encoding="utf-8"))
    width, height = plan["width"], plan["height"]
    n = sum(h["trays"] * h["channels"] for h in plan["holes"])
    strips = np.memmap(d / "strips.u8", dtype=np.uint8, mode="r", shape=(n, height, width, 3))
    start = 0
    for h in plan["holes"]:
        if h["id"] == hole:
            break
        start += h["trays"] * h["channels"]
    channels = next(h for h in plan["holes"] if h["id"] == hole)["channels"]
    fig, axes = plt.subplots(channels, 1, figsize=(7.0, 0.95 * channels))
    for ch in range(channels):
        ax = axes[ch]
        ax.imshow(np.asarray(strips[start + ch]), aspect="equal")
        segs = truth[hole][ch]
        for prev, seg in zip(segs[:-1], segs[1:]):
            if seg["litho"] != prev["litho"]:              # a contact is a change of lithology, not a segment edge
                ax.axvline(seg["x0"], color="#ffffff", lw=1.6)
                ax.axvline(seg["x0"], color="#000000", lw=0.8, ls="--")
        runs = [dict(segs[0])]
        for seg in segs[1:]:
            if seg["litho"] == runs[-1]["litho"]:
                runs[-1]["x1"] = seg["x1"]
            else:
                runs.append(dict(seg))
        for seg in runs:
            ax.text((seg["x0"] + seg["x1"]) / 2, -12, seg["litho"], ha="center", va="bottom", fontsize=6)
        centres = np.arange(height // 2, width - height // 2 + 1, 56)
        ax.plot(centres, np.full(len(centres), height + 10), "|", color="#000000", ms=4, mew=0.6, clip_on=False)
        if ch == 0:                                      # one window drawn whole, with its centre column
            ax.add_patch(plt.Rectangle((56 * 10, 1), height, height - 2, fill=False, ec="#ffffff", lw=1.2))
            ax.axvline(56 * 10 + height // 2, ymin=0.05, ymax=0.95, color="#ffffff", lw=0.6, ls=":")
        ax.set_yticks([])
        ax.set_xticks([0, width // 2, width])
        ax.set_xticklabels(["0", f"{width // 2}", f"{width} px"] if ch == channels - 1 else [])
        ax.set_ylabel(f"ch. {ch + 1}", fontsize=7)
    fig.tight_layout(pad=0.4, h_pad=1.2)
    p = out / "fig-sseq-tray.pdf"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return [p]


FIDELITY_FIELDS = ("mean colour", "contrast", "scale", "coherence", "sharpness", "shading", "marks")


def fig_fidelity(out: Path, training: Path | None = None, data: Path | None = None, fold: int = 0,
                 per_class: int = 50) -> list[Path]:
    """The renderer against its targets: calibrated analogue crops of one fold measured with the calibration's own
    appearance measure and compared with the vector each was rendered from (Pearson correlation per field). Writes the
    figure and the numbers beside it."""
    from pipeline.ladder import bs1, bs1_calibrate
    from pipeline.ladder.cache import SIZE
    plt = _plt()
    train_dir, data_dir = (training / "bs1" if training else bs1.dirs()[0]), (data or bs1.dirs()[1])
    plan = json.loads((train_dir / f"analogues-cal-{fold}.json").read_text(encoding="utf-8"))
    cal = json.loads((data_dir / f"calibration-{fold}.json").read_text(encoding="utf-8"))
    items = plan["items"]
    arr = np.memmap(train_dir / f"analogues-cal-{fold}.u8", dtype=np.uint8, mode="r", shape=(len(items), SIZE, SIZE, 3))
    rng = np.random.default_rng(0)
    pick = []
    for c in cal["classes"]:
        idx = [i for i, it in enumerate(items) if it["cls"] == c]
        pick += sorted(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist())
    target = np.array([items[i]["v"] for i in pick], dtype=np.float64)
    meas = np.array([bs1_calibrate.appearance(np.array(arr[i]), cal["dark_threshold"][items[i]["cls"]])
                     for i in pick], dtype=np.float64)
    col = {f: k for k, f in enumerate(cal["fields"])}

    def pair(field):
        if field == "mean colour":
            return target[:, :3].ravel(), meas[:, :3].ravel()
        return target[:, col[field]], meas[:, col[field]]

    r = {f: round(float(np.corrcoef(*pair(f))[0, 1]), 4) for f in FIDELITY_FIELDS}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for ax, f, label in zip(axes, ("mean colour", "contrast", "scale"),
                            ("mean colour (0 to 255)", "contrast (luma std)", "correlation length (px)")):
        t, m = pair(f)
        ax.scatter(t, m, s=4, c="#404040", alpha=0.6, linewidths=0)
        lo, hi = float(min(t.min(), m.min())), float(max(t.max(), m.max()))
        ax.plot([lo, hi], [lo, hi], color="#999999", lw=0.6)
        ax.set_title(f"{label}\nr = {r[f]:.3f}", fontsize=8)
        ax.set_xlabel("target")
    axes[0].set_ylabel("measured on the rendered crop")
    fig.tight_layout()
    pdf = out / "fig-renderer-fidelity.pdf"
    fig.savefig(pdf)
    plt.close(fig)
    num = out / "fig-renderer-fidelity.json"
    num.write_text(json.dumps({"fold": fold, "crops": len(pick), "per_class": per_class, "pearson_r": r,
                               "measure": "bs1_calibrate.appearance with the class's dark threshold",
                               "source": f"analogues-cal-{fold} and calibration-{fold}"}, indent=1), encoding="utf-8")
    return [pdf, num]




# ------------------------------------------------------------------------------------------------ the data study

def _need(path: Path) -> Path:
    """A figure whose input is absent stops with a message naming the file."""
    if not Path(path).exists():
        raise SystemExit(f"missing input: {path}")
    return Path(path)


def _measure() -> dict:
    return json.loads(_need(MEASURE).read_text(encoding="utf-8"))


def fig_lag(out: Path) -> list[Path]:
    """Cosine similarity of ResNet-50 embeddings of crops `lag` file indices apart, per class, against the similarity of
    random pairs of the same class (data study, `lag_similarity`)."""
    plt = _plt()
    m = _measure()

    def read(variant):
        d = m[variant]["lag_similarity"]
        lags = sorted(int(k) for k in next(iter(d.values()))["lags"])
        sim = np.array([[v["lags"][str(g)] for g in lags] for v in d.values()])
        return list(d), lags, sim, np.array([v["random"] for v in d.values()])

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    names, lags, sim, rnd = read("DCID-512-7")
    marks, styles = "osv^Dxp", ("-", "--", "-.", ":", "-", "--", "-.")
    ax = axes[0]
    for k, name in enumerate(names):
        ax.plot(lags, sim[k] - rnd[k], color=GREYS[k % 3], ls=styles[k], marker=marks[k], ms=3, lw=0.9, label=short(name))
    ax.axhline(0, color="#000000", lw=0.5)
    ax.set_title("(a) DCID-512-7, each class", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=5.5, frameon=False)
    names35, lags35, sim35, rnd35 = read("DCID-512-35")
    ax = axes[1]
    for k in range(len(names35)):
        ax.plot(lags35, sim35[k] - rnd35[k], color="#b3b3b3", lw=0.5)
    ax.plot(lags35, (sim35 - rnd35[:, None]).mean(0), color="#000000", lw=1.4, marker="o", ms=3,
            label="mean of the 35 classes")
    ax.axhline(0, color="#000000", lw=0.5)
    ax.set_title("(b) DCID-512-35, each class", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=5.5, frameon=False)
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xlabel("lag between file indices")
    axes[0].set_ylabel("excess cosine similarity")
    ax = axes[2]
    for (lg, sm, rd), ls, mk, lab in (((lags, sim, rnd), "-", "o", "DCID-512-7"), ((lags35, sim35, rnd35), "--", "s", "DCID-512-35")):
        ax.plot(lg, sm.mean(0), color="#000000", ls=ls, marker=mk, ms=3, lw=1.0, label=f"{lab}, neighbours at the lag")
        ax.axhline(rd.mean(), color="#666666", ls=ls, lw=0.8, label=f"{lab}, random pairs")
    ax.set_xscale("log")
    ax.set_xlabel("lag between file indices")
    ax.set_ylabel("mean cosine similarity")
    ax.set_title("(c) mean over classes", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=5.5, frameon=False)
    fig.tight_layout(w_pad=0.8)
    p = out / "fig-lag-similarity.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return [p]


def fig_reader(out: Path) -> list[Path]:
    """The nearest-neighbour reader on the published split, on random folds of the same size and on the contiguous
    blocks, both variants: error and median similarity to the nearest training crop (`block_split`)."""
    plt = _plt()
    m = _measure()["block_split"]
    kinds = (("published", "published", "#ffffff", ""), ("random_folds_same_size", "random folds, same size", "#a6a6a6", "///"),
             ("block_folds", "contiguous blocks", "#262626", ""))
    variants = ("DCID-512-7", "DCID-512-35")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, key, label in ((axes[0], "accuracy", "error of the reader (percent)"),
                           (axes[1], "nearest_cosine_median", "median nearest-neighbour cosine")):
        for v, variant in enumerate(variants):
            r = m[variant]["nearest_neighbour_reader"]
            for j, (k, name, fc, hatch) in enumerate(kinds):
                x = v + (j - 1) * 0.27
                val = r[k][key]
                y = 100 * (1 - val) if key == "accuracy" else val
                ax.bar(x, y, width=0.25, color=fc, edgecolor="#000000", hatch=hatch, lw=0.6,
                       label=name if v == 0 else None)
                top = max([y] + [100 * (1 - e) for e in r[k].get("accuracy_per_fold", [])]) if key == "accuracy" else y
                ax.text(x, top, f"{y:.2f}" if key == "accuracy" else f"{y:.3f}", ha="center", va="bottom", fontsize=5.5)
                if key == "accuracy" and "accuracy_per_fold" in r[k]:
                    ax.plot([x] * 5, [100 * (1 - a) for a in r[k]["accuracy_per_fold"]], "o", color="#000000" if k == "random_folds_same_size"
                            else "#ffffff", mec="#000000", ms=3, mew=0.6, zorder=3)
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels(variants)
        ax.set_ylabel(label, fontsize=7)
    axes[1].set_ylim(0.9, 0.95)
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.12)
    axes[0].set_title("(a) error; dots are the five folds", fontsize=8)
    axes[1].set_title("(b) similarity to the nearest training crop", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    p = out / "fig-nn-reader.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return [p]


# ------------------------------------------------------------------------------------------------------- R-SEQ

def fig_rseq(out: Path, variant: str = "DCID-512-7", fold: int = 0, max_classes: int = 3) -> list[Path]:
    """One real-texture sequence of fold `fold` built by `sequences.build` from the test side: the ordered crops of the
    classes it uses, with the role of every crop, the stretch each interval was cut from, and the sequence below with
    its contacts. The seed is the first one that gives three contacts among at most `max_classes` classes."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    plt = _plt()
    _need(S.SPLITS)
    lay = S.layout(S.members_from_splits(variant), variant)
    role = S.roles(lay, f"block-{fold}")
    seq = seed = None
    for seed in range(1000):
        cand = Q.build(lay.label, lay.rank, role, S.TEST, 1, seed)
        if cand and len(cand[0].contacts) == 3 and len(set(cand[0].label.tolist())) <= max_classes:
            seq = cand[0]
            break
    if seq is None:
        raise SystemExit(f"no sequence with three contacts among {max_classes} classes in 1000 seeds")
    bounds = [0, *seq.contacts.tolist(), len(seq.idx)]
    classes = list(dict.fromkeys(seq.label.tolist()))
    codes = sorted(ROLE_STYLE)
    cmap = ListedColormap([ROLE_STYLE[c][0] for c in codes])
    fills = ("#ffffff", "#bfbfbf", "#7f7f7f")
    hatches = ("", "//", "..")
    fig = plt.figure(figsize=(7.0, 3.6))
    gs = fig.add_gridspec(len(classes) + 1, 1, height_ratios=[1] * len(classes) + [1.7], hspace=1.1)
    for r, c in enumerate(classes):
        ax = fig.add_subplot(gs[r])
        mine = np.flatnonzero(lay.label == c)
        order = mine[np.argsort(lay.rank[mine])]
        inv = {int(i): k for k, i in enumerate(order)}
        ax.imshow(role[order][None, :], aspect="auto", cmap=cmap, vmin=min(codes), vmax=max(codes), interpolation="nearest",
                  extent=(0, len(order), 0, 1))
        for j in range(len(bounds) - 1):
            if seq.label[bounds[j]] != c:
                continue
            pos = [inv[int(i)] for i in seq.idx[bounds[j]:bounds[j + 1]]]
            mid = (min(pos) + max(pos) + 1) / 2
            ax.axvline(mid, color="#ffffff", lw=1.8)
            ax.axvline(mid, color="#000000", lw=0.6)
            ax.text(mid, 1.15, str(j + 1), ha="center", va="bottom", fontsize=7)
        ax.set_yticks([])
        ax.set_xlim(0, len(order))
        ax.set_ylabel(short(lay.classes[c]), rotation=0, ha="right", va="center", fontsize=7)
        ax.set_xticks([0, len(order)])
        ax.set_xticklabels(["first crop", f"last crop ({len(order):,})"] if r == len(classes) - 1 else ["", ""], fontsize=6)
        ax.tick_params(length=2)
    ax = fig.add_subplot(gs[len(classes)])
    for j in range(len(bounds) - 1):
        c = int(seq.label[bounds[j]])
        k = classes.index(c)
        ax.barh(0, bounds[j + 1] - bounds[j], left=bounds[j], height=0.8, color=fills[k], hatch=hatches[k],
                edgecolor="#000000", lw=0.6)
        ax.text((bounds[j] + bounds[j + 1]) / 2, 0.55, str(j + 1), ha="center", va="bottom", fontsize=7)
        ax.text((bounds[j] + bounds[j + 1]) / 2, 0, f"{short(lay.classes[c])}, {bounds[j + 1] - bounds[j]} crops", ha="center",
                va="center", fontsize=5.5, bbox={"fc": "#ffffff", "ec": "none", "pad": 0.6})
    for k in seq.contacts.tolist():
        ax.axvline(k, color="#000000", lw=0.8, ls="--")
        ax.text(k, -0.55, str(k), ha="center", va="top", fontsize=6)
    ax.set_xlim(0, len(seq.idx))
    ax.set_ylim(-0.5, 0.9)
    ax.set_yticks([])
    ax.set_xlabel("position in the sequence (crop); the figures under the bar are the contacts", fontsize=7, labelpad=10)
    ax.set_ylabel("sequence", rotation=0, ha="right", va="center", fontsize=7)
    handles = [Patch(facecolor=ROLE_STYLE[c][0], edgecolor="#000000", lw=0.4, label=ROLE_STYLE[c][1]) for c in codes]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    p = out / "fig-rseq-construction.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    note = out / "fig-rseq-construction.json"
    note.write_text(json.dumps({"variant": variant, "fold": fold, "seed": seed, "contacts": seq.contacts.tolist(),
                                "length": len(seq.idx), "classes": [lay.classes[c] for c in classes],
                                "source": "pipeline.ladder.sequences.build on the test side of the split record"},
                               indent=1), encoding="utf-8")
    return [p, note]


# --------------------------------------------------------------------------------------- majority smoothing

def majority_curves(q, w):
    """The two closed forms of the contacts manuscript's Theory section for a classifier correct with probability `q`
    at each position, and a centred majority of width `w`: the bound on the false contacts per window in a long run,
    2 exp(-2 w (q - 1/2)^2) (Proposition majority-noise), and the displacement of the placed contact,
    sqrt(q (1 - q) w) / (2 q - 1) (Eq. displacement)."""
    q, w = np.asarray(q, dtype=float), np.asarray(w, dtype=float)
    return 2 * np.exp(-2 * w * (q - 0.5) ** 2), np.sqrt(q * (1 - q) * w) / (2 * q - 1)


def min_interval(w):
    """The shortest interval a majority window of width `w` can represent between agreeing neighbours: h + 1 with
    w = 2h + 1 (Proposition majority-exact)."""
    return (np.asarray(w) + 1) // 2


def fig_majority(out: Path) -> list[Path]:
    """The three effects of the width of majority smoothing, from the equations: false contacts fall, the displacement
    of a contact grows, the shortest representable interval grows; the widths of the search grid are marked."""
    from pipeline.ladder import bs2
    plt = _plt()
    w = np.arange(1, 52, 2)
    qs = (0.6, 0.7, 0.8, 0.9)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for q, g, ls, mk in zip(qs, ("#bfbfbf", "#808080", "#404040", "#000000"), ("-", "--", "-.", ":"), "osv^"):
        bound, shift = majority_curves(q, w)
        axes[0].plot(w, bound, color=g, ls=ls, marker=mk, ms=2.5, lw=1.0, label=f"$q={q}$")
        axes[1].plot(w, shift, color=g, ls=ls, marker=mk, ms=2.5, lw=1.0, label=f"$q={q}$")
    axes[2].plot(w, min_interval(w), color="#000000", marker="o", ms=2.5, lw=1.0)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-5, 3)
    axes[0].set_ylabel("false contacts per window, bound")
    axes[1].set_ylabel("displacement (windows)")
    axes[2].set_ylabel("shortest interval (windows)")
    for ax, t in zip(axes, ("(a) false contacts", "(b) placement", "(c) short intervals")):
        ax.set_xlabel("majority width $w$")
        ax.set_title(t, fontsize=8)
        ax.plot(bs2.WIDTHS, [ax.get_ylim()[0]] * len(bs2.WIDTHS), "|", color="#000000", ms=5, mew=0.8, clip_on=False)
    fig.tight_layout(w_pad=0.8, rect=(0, 0.09, 1, 1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7)
    p = out / "fig-majority-tradeoff.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return [p]


# ------------------------------------------------------------------------------------------------- schedules

def lr_factors(steps: int) -> list[float]:
    """The factor of the peak learning rate at each of `steps` optimiser steps, evaluated by `bs1.schedule`, the
    scheduler of pretraining and of fine-tuning alike (a linear warm-up over 5 percent of the steps, then a cosine to
    zero)."""
    import torch

    from pipeline.ladder import bs1
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = bs1.schedule(opt, steps)
    out = []
    for _ in range(steps):
        out.append(float(opt.param_groups[0]["lr"]))
        opt.step()
        sched.step()
    return out


def finetune_steps(n: int) -> int:
    """The steps of one fine-tuning on `n` labelled crops: the formula of bs1.finetune (batch min(64, n), a floor of
    300 steps), which needs a GPU to call."""
    from pipeline.ladder import bs1
    batch = min(bs1.FINETUNE["batch"], n)
    return max(bs1.FINETUNE["min_steps"], bs1.FINETUNE["epochs"] * max(1, n // batch))


def fig_schedule(out: Path, variant: str = "DCID-512-7", fold: int = 0) -> list[Path]:
    """The two schedules: pretraining (one run of `PRETRAIN["epochs"]` epochs over the generated set, with the
    alignment weight of the arms that align and of those that do not) and fine-tuning at each label count."""
    from pipeline.ladder import bs1, train
    plt = _plt()
    _need(S.SPLITS)
    lay = S.layout(S.members_from_splits(variant), variant)
    n_c = len(lay.classes)
    steps = bs1.PRETRAIN["epochs"] * (bs1.PER_CLASS * n_c // bs1.PRETRAIN["batch"])
    f = np.array(lr_factors(steps)) * bs1.PRETRAIN["lr"]
    warm = max(1, int(train.RECIPE["warmup_fraction"] * steps))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ax = axes[0]
    ax.plot(f, color="#000000", lw=1.2, label="learning rate")
    ax.axvline(warm, color="#808080", lw=0.6, ls=":")
    ax.text(warm + 8, f.max() * 0.04, f"warm-up, {warm} steps", fontsize=6, va="bottom")
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("learning rate")
    ax.set_title(f"(a) pretraining, {steps} steps", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot([0, steps - 1], [bs1.PRETRAIN["coral_weight"]] * 2, color="#808080", lw=1.2, ls="--", label="alignment weight, aligning arms")
    ax2.plot([0, steps - 1], [0, 0], color="#808080", lw=1.2, ls=":", label="alignment weight, other arms")
    ax2.set_ylim(-0.1, 1.6)
    ax2.set_ylabel("alignment weight $\\lambda$")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.4), fontsize=6, frameon=False, ncol=1)
    n_all = int((S.roles(lay, f"block-{fold}") == S.TRAIN).sum())
    groups: dict[int, list[str]] = {}
    for k in bs1.LABELS:
        if k == 0:                                   # no label: nothing is fine-tuned
            continue
        n = n_all if k == "all" else int(k) * n_c
        groups.setdefault(finetune_steps(n), []).append("all" if k == "all" else str(k))
    ax = axes[1]
    for (st, ks), g, ls in zip(sorted(groups.items()), GREYS, ("-", "--", "-.", ":")):
        ax.plot(lr_factors(st), color=g if g != "#b3b3b3" else "#808080", ls=ls, lw=1.2,
                label=f"$k$ = {', '.join(ks)} labelled crops per class: {st} steps")
    ax.set_xlabel("optimiser step")
    ax.set_ylabel("learning rate / peak")
    ax.set_title("(b) fine-tuning", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.4), fontsize=6, frameon=False)
    fig.tight_layout(w_pad=1.0)
    p = out / "fig-schedule.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return [p]


# ------------------------------------------------------------------------------------------ generated sets

def _bs1_paths(training: Path, data: Path | None, fold: int) -> dict:
    t = Path(training) / "bs1"
    if data is None:
        if not os.environ.get("CORELOG_DATA"):
            raise SystemExit("pass --data or set CORELOG_DATA (the calibration record is read from <data>/corelog/bs1)")
        data = Path(os.environ["CORELOG_DATA"]) / "corelog" / "bs1"
    return {"cal_plan": _need(t / f"analogues-cal-{fold}.json"), "cal_u8": _need(t / f"analogues-cal-{fold}.u8"),
            "unc_plan": _need(t / "analogues-uncal.json"), "unc_u8": _need(t / "analogues-uncal.u8"),
            "calib": _need(Path(data) / f"calibration-{fold}.json")}


def _analogues(plan_p: Path, u8_p: Path):
    from pipeline.ladder.cache import SIZE
    items = json.loads(plan_p.read_text(encoding="utf-8"))["items"]
    return items, np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(len(items), SIZE, SIZE, 3))


def fig_analogues(out: Path, training: Path, data: Path | None = None, fold: int = 0, per_class: int = 2) -> list[Path]:
    """Per class of DCID-512-7: real clean crops of the fold's training side, real crops of the defect set's training
    side, calibrated analogues of the fold and uncalibrated analogues (seeded draws from each)."""
    from pipeline.ladder import train
    from pipeline.ladder.cache import load as load_cache
    plt = _plt()
    pth = _bs1_paths(training, data, fold)
    variant = "DCID-512-7"
    _need(Path(training) / f"crops224-{variant}.u8")
    arr, members = load_cache(Path(training), variant)
    narr, nmem = load_cache(Path(training), train.NOISE[variant])
    lay = S.layout(members, variant)
    role = S.roles(lay, f"block-{fold}")
    cal_items, cal = _analogues(pth["cal_plan"], pth["cal_u8"])
    unc_items, unc = _analogues(pth["unc_plan"], pth["unc_u8"])
    rng = np.random.default_rng(3)
    rows = (("real, clean", "real"), ("real, defect set", "defect"), ("calibrated", "cal"), ("uncalibrated", "unc"))
    n_c = len(lay.classes)
    fig, axes = plt.subplots(len(rows) * per_class, n_c, figsize=(7.0, 0.93 * len(rows) * per_class + 0.35))
    for c, name in enumerate(lay.classes):
        real = rng.choice(np.flatnonzero((lay.label == c) & (role == S.TRAIN)), per_class, replace=False)
        dj = [k for k, mem in enumerate(nmem) if mem.split("/")[2] == "train" and mem.split("/")[3] == name]
        dfx = rng.choice(dj, per_class, replace=False)
        cj = rng.choice([i for i, it in enumerate(cal_items) if it["cls"] == name], per_class, replace=False)
        uj = rng.choice([i for i, it in enumerate(unc_items) if it["cls"] == name], per_class, replace=False)
        for r, (src, idx) in enumerate((("real", real), ("defect", dfx), ("cal", cj), ("unc", uj))):
            for e in range(per_class):
                ax = axes[r * per_class + e, c]
                img = {"real": arr, "defect": narr, "cal": cal, "unc": unc}[src][int(idx[e])]
                ax.imshow(np.asarray(img))
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.4)
                if r == 0 and e == 0:
                    ax.set_title(short(name), fontsize=6.5)
                if c == 0 and e == 0:
                    ax.set_ylabel(rows[r][0], fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)
    fig.subplots_adjust(left=0.13, right=0.995, top=0.95, bottom=0.005, wspace=0.04, hspace=0.04)
    p = out / "fig-analogues.pdf"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return [p]


APPEARANCE_NAMES = {"mean_r": "mean red", "mean_g": "mean green", "mean_b": "mean blue", "contrast": "contrast",
                    "scale": "correlation length (px)", "coherence": "coherence", "angle": "orientation (rad)",
                    "sharpness": "sharpness", "shading": "shading", "marks": "dark-pixel share"}


def fig_appearance(out: Path, training: Path, data: Path | None = None, fold: int = 0, per_class: int = 60) -> list[Path]:
    """The ten appearance fields per class: median and interquartile range of the real clean crops and the defect crops
    of the training side (the calibration record) against those measured with `bs1_calibrate.appearance` on
    `per_class` calibrated and `per_class` uncalibrated analogues of each class; below, the contrast-sharpness pairs."""
    from pipeline.ladder import bs1_calibrate
    plt = _plt()
    pth = _bs1_paths(training, data, fold)
    cal = json.loads(pth["calib"].read_text(encoding="utf-8"))
    fields, classes = cal["fields"], cal["classes"]
    sets = {}
    rng = np.random.default_rng(5)
    for tag, plan_p, u8_p in (("cal", pth["cal_plan"], pth["cal_u8"]), ("unc", pth["unc_plan"], pth["unc_u8"])):
        items, arr = _analogues(plan_p, u8_p)
        sets[tag] = {}
        for c in classes:
            pick = sorted(rng.choice([i for i, it in enumerate(items) if it["cls"] == c], per_class, replace=False).tolist())
            sets[tag][c] = np.array([bs1_calibrate.appearance(np.array(arr[i]), cal["dark_threshold"][c]) for i in pick])
    src = (("real, clean", lambda c: np.asarray(cal["clean"][c]), "o", "#000000", "#000000"),
           ("real, defect set", lambda c: np.asarray(cal["defect"][c]), "s", "#000000", "#ffffff"),
           ("calibrated analogues", lambda c: sets["cal"][c], "^", "#7f7f7f", "#7f7f7f"),
           ("uncalibrated analogues", lambda c: sets["unc"][c], "D", "#7f7f7f", "#ffffff"))
    shown = [classes[k] for k in (0, 2, 3, 5, 6)]
    fig = plt.figure(figsize=(7.0, 6.3))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.35, 1.35, 1.0], hspace=0.55, wspace=0.12)
    for f, field in enumerate(fields):
        ax = fig.add_subplot(gs[f // 5, f % 5])
        for s, (label, rows, mk, ec, fc) in enumerate(src):
            for k, c in enumerate(classes):
                col = rows(c)[:, f]
                q1, med, q3 = np.percentile(col, [25, 50, 75])
                y = k + (s - 1.5) * 0.19
                ax.plot([q1, q3], [y, y], color=ec, lw=0.7)
                ax.plot(med, y, mk, ms=2.6, mec=ec, mfc=fc, mew=0.6, label=label if k == 0 else None)
        ax.set_ylim(len(classes) - 0.4, -0.6)
        ax.set_title(APPEARANCE_NAMES.get(field, field), fontsize=7)
        ax.tick_params(labelsize=5.5, length=2)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels([short(c) for c in classes] if f % 5 == 0 else [], fontsize=5.5)
        if field == "sharpness":
            ax.set_xscale("log")
    cx, cy = fields.index("contrast"), fields.index("sharpness")
    for j, c in enumerate(shown):
        ax = fig.add_subplot(gs[2, j])
        for label, rows, mk, ec, fc in src[:1] + src[2:]:
            v = rows(c)
            v = v[rng.choice(len(v), min(per_class, len(v)), replace=False)]
            ax.plot(v[:, cx], v[:, cy], mk, ms=2.2, mec=ec, mfc=fc, mew=0.4, alpha=0.8, ls="none")
        ax.set_yscale("log")
        ax.set_title(short(c), fontsize=7)
        ax.set_xlabel("contrast", fontsize=6)
        ax.tick_params(labelsize=5.5, length=2)
        if j == 0:
            ax.set_ylabel("sharpness", fontsize=6)
    h, lab = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    p = out / "fig-appearance.pdf"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    # the reading of the figure in numbers: per field, the median offset of each generated set from the real clean crops,
    # in units of the real interquartile range, averaged over the classes (null where a class has a real range of zero)
    gap = {}
    for label, rows, *_ in src[1:]:
        gap[label] = {}
        for f, field in enumerate(fields):
            d = []
            for c in classes:
                real = np.asarray(cal["clean"][c])[:, f]
                q1, q3 = np.percentile(real, [25, 75])
                d.append(abs(float(np.median(rows(c)[:, f])) - float(np.median(real))) / (q3 - q1) if q3 - q1 > 1e-6 else None)
            gap[label][field] = round(float(np.mean(d)), 3) if None not in d else None   # None: a real IQR of zero
    num = out / "fig-appearance.json"
    num.write_text(json.dumps({"fold": fold, "per_class": per_class, "classes_in_scatter": shown,
                               "median_offset_from_real_clean_in_real_iqr": gap,
                               "source": f"calibration-{fold} and the analogue sets, measured with bs1_calibrate.appearance"},
                              indent=1), encoding="utf-8")
    return [p, num]


FIGURES = ("split", "lag", "reader", "rseq", "majority", "schedule", "crops", "sseq", "fidelity", "analogues", "appearance")
NEEDS_TRAINING = {"crops", "sseq", "fidelity", "analogues", "appearance"}


def _draw(name: str, a) -> list[Path]:
    if name in NEEDS_TRAINING and not a.training:
        raise SystemExit(f"the {name} figure reads the caches: pass --training or set CORELOG_TRAINING")
    t = Path(a.training) if a.training else None
    d = Path(a.data) if a.data else None
    return {"split": lambda: fig_split(a.out), "lag": lambda: fig_lag(a.out), "reader": lambda: fig_reader(a.out),
            "rseq": lambda: fig_rseq(a.out), "majority": lambda: fig_majority(a.out),
            "schedule": lambda: fig_schedule(a.out), "crops": lambda: fig_crops(a.out, t),
            "sseq": lambda: fig_sseq(a.out, t), "fidelity": lambda: fig_fidelity(a.out, t, d),
            "analogues": lambda: fig_analogues(a.out, t, d), "appearance": lambda: fig_appearance(a.out, t, d)}[name]()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=[*FIGURES, "all"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--training", type=Path, default=os.environ.get("CORELOG_TRAINING"))
    ap.add_argument("--data", type=Path, default=None, help="folder of calibration-<fold>.json (default $CORELOG_DATA/corelog/bs1)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    for name in (FIGURES if a.figure == "all" else (a.figure,)):
        try:
            done += _draw(name, a)
        except (SystemExit, FileNotFoundError) as e:
            msg = e.code if isinstance(e, SystemExit) else f"missing input: {e.filename}"
            if a.figure != "all":
                raise SystemExit(msg) from e
            skipped.append((name, msg))
    for p in done:
        print(p)
    for name, msg in skipped:
        print(f"skipped {name}: {msg}")


if __name__ == "__main__":
    main()
