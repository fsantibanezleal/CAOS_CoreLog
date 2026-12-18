"""The figures of the technical report and of the two method manuscripts that read data, not results: the block split
along the core, example crops under the three test conditions, and one tray of the synthetic sequence lane. Each figure
is drawn from the committed split file and the crop caches, never by hand, and written as a PDF.

Usage (from the repository root, with the precompute venv):
    python scripts/manuscript_figures.py <figure> --out <folder> [--training <training root>]
figures: split (data/derived/dcid/splits.json), crops (the crop caches and the lit and defect caches),
sseq (the S-SEQ strips and their truth). The training root holds the caches (default: $CORELOG_TRAINING).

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

from pipeline.ladder import split as S  # noqa: E402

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
        fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 0.35 + (0.16 * n_c if rows else 0.25 * n_c) * len(panels)),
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=["split", "crops", "sseq", "all"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--training", type=Path, default=os.environ.get("CORELOG_TRAINING"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    done = []
    if a.figure in ("split", "all"):
        done += fig_split(a.out)
    if a.figure in ("crops", "sseq", "all") and not a.training:
        raise SystemExit("the crops and sseq figures read the caches: pass --training or set CORELOG_TRAINING")
    if a.figure in ("crops", "all"):
        done += fig_crops(a.out, a.training)
    if a.figure in ("sseq", "all"):
        done += fig_sseq(a.out, a.training)
    for p in done:
        print(p)


if __name__ == "__main__":
    main()
