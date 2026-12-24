"""The manuscripts' result tables and figures come from the records (DL-013): planted records that satisfy the schemas
are turned into every planned figure and table of the three documents, with the numbers of the records; a missing record
or optional key skips its items with a printed line and never raises; two runs give byte-identical tables."""
import importlib.util
import json

import numpy as np
import pytest

from pipeline.ladder import bs1, bs2, record

from ._records import ROOT, schema

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location("manuscript_results", ROOT / "scripts" / "manuscript_results.py")
MR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MR)

V7, V35, N_C = "DCID-512-7", "DCID-512-35", 3
ARMS = ("imagenet", "cal_coral", "cal", "uncal_coral", "uncal")
KS = ("10", "100", "1000", "all")
CLASSES = ["1.red", "2.light", "3.gray"]
INTERNAL = ("classical", "state of the art", "SOTA", "beyond", "BS-1", "BS-2", "L-1", "L-3", "L-8", "H1a", "H1b")

FIGURES = {
    "generator-pretraining": ["curve", "gain", "robust", "ablation", "per-class", "feature-gap"],
    "contact-localisation": ["main-lanes", "differences", "example-sequence", "distance-vs-setting", "per-hole",
                             "ablation"],
    "corelog-vision": ["ladder-macrof1", "confusion", "calibration", "ood-roc", "bs1-curve", "seq-example",
                       "seq-distance"]}
TABLES = {
    "generator-pretraining": ["main-curve", "gain", "robust", "ablation", "per-class", "cost"],
    "contact-localisation": ["main-lanes", "h2", "chosen", "holes", "ablation-results"],
    "corelog-vision": ["ladder-7", "ladder-35", "ladder-published", "conditions", "null", "perclass", "ood-ladder",
                       "bs1-curve", "bs1-gain", "bs1-ablation", "seq-main", "seq-contacts", "runtimes", "hypotheses"]}


def _cond(acc, n_c=N_C):
    cm = [[5 if i == j else 0 for j in range(n_c)] for i in range(n_c)]
    return {"n": 5 * n_c, "accuracy": acc, "macro_f1": acc, "per_class_recall": [acc] * n_c, "confusion": cm,
            "ece": 0.05, "ece_temperature": 0.02}


def _ladder():
    methods = []
    for name, lid, label, acc in (("svm_rbf", "L-1", "RBF SVM", 0.80), ("random_forest", "L-1", "random forest", 0.78),
                                  ("resnet50", "L-3", "ResNet-50", 0.90)):
        runs = []
        for v in (V7, V35):
            for split in [f"block-{f}" for f in range(5)] + ["published"]:
                f = int(split[-1]) if split != "published" else 0
                runs.append({"run": f"{name}__{v}__{split}__s0", "variant": v, "split": split, "seed": 0,
                             "temperature": 1.2, "temperature_at_bound": False, "clean": _cond(acc + 0.01 * f),
                             "light": _cond(acc - 0.1), "defect": _cond(acc - 0.2 - 0.01 * f), "null_accuracy": 0.33,
                             "null_run": f"{name}__{v}__{split}__s0__null"})
        methods.append({"method": name, "ladder_id": lid, "method_name": label, "selection": {}, "runs": runs,
                        "summary": record.summary(runs)})
    pair = {"diff": 0.1, "lo": 0.05, "hi": 0.15, "resamples": 1000}
    row = {"method": "resnet50", "first": "resnet50", "second": "svm_rbf", "accuracy": pair, "macro_f1": pair}
    comps = {v: {c: {"best": "resnet50", "against": [row],
                     "baselines": {"svm_rbf": [row], "random_forest": [{**row, "second": "random_forest"}]},
                     "reading": ""} for c in ("clean", "light", "defect")} for v in (V7, V35)}
    sc = {"auroc": 0.9, "aupr": 0.8, "fpr_at_95_tpr": 0.3}
    fam = {s: sc for s in ("mahalanobis", "energy", "knn")}
    ood = {"schema": "corelog.ood-ladder/v1", "backbone": "resnet50", "scores": {k: "" for k in fam},
           "non_core_source": "DTD",
           "families": {f: {**fam, "networks": [{"network": f"n{g}", "group": g, **{
               s: {**sc, "auroc": 0.8 + 0.02 * g} for s in fam}} for g in range(5)]}
                        for f in ("held_out_lithologies", "defect_sets", "non_core")}}
    pub = {"source": "Li et al. 2025", "split": "the dataset's own 8:2 split of every class", "resolution": "32 px",
           "in_statistics": False, "rows": [{"model": "VGG-11", "ACC7": 0.996, "ACC35": 0.979}]}
    return {"schema": "corelog.ladder/v1", "splits_sha256": "0" * 64,
            "conditions": {c: "" for c in ("clean", "light", "defect")}, "statistics": {}, "methods": methods,
            "comparisons": comps, "published_reference": pub, "ood": ood}


def _ci(m=0.8, lo=0.78, hi=0.82, n=15):
    return {"n": n, "mean": m, "lo": lo, "hi": hi}


def _bs1(with_gap=True, with_h1b=True):
    gain = {"diff": 0.02, "lo": 0.01, "hi": 0.03, "runs": 15, "resamples": 1000}
    point = {"macro_f1": _ci(), "accuracy_clean": _ci(0.81), "accuracy_light": _ci(0.7), "accuracy_defect": _ci(0.6)}
    curve = {a: {k: dict(point) for k in ("0",) + KS} for a in ARMS}
    curve["uncal"]["10"] = {**point, "macro_f1": _ci(0.5, None, None, 1)}          # one run: no interval
    drop = {"ladder_drop_minus_bs1_drop": 0.03, "lo": 0.01, "hi": 0.05, "resamples": 1000, "verdict": "supported"}
    rec = {"schema": "corelog.bs1/v1", "family": "mobilenetv3_large", "variant": V7, "folds": [0], "seeds": [0],
           "pretrain": {}, "finetune": {}, "per_class": 2000, "uncal": bs1.uncal_record(), "curve": curve,
           "macro_f1_gain_over_imagenet": {a: {k: gain for k in KS} for a in ARMS[1:]},
           "ablation": {n: {k: gain for k in ("0",) + KS} for n in ("cal_coral_minus_uncal_coral", "cal_coral_minus_cal",
                                                                     "cal_minus_uncal")},
           "h1a": {"verdict": "supported", "label_counts_with_a_gain": [10], "rule": "x" * 50}}
    if with_h1b:
        rec["h1b"] = {"ladder_method": "resnet50", "folds": 5, "light": drop, "defect": drop, "verdict": "supported",
                      "rule": "x" * 50}
    if with_gap:
        gs = {m: _ci(0.5 + 0.1 * i) for i, m in enumerate(("w2", "mean_gap", "bures", "coral"))}
        gset = {"pooled": gs, "per_class": {"1.red": gs}}
        rec["feature_gap"] = {
            "per_arm": {a: {"cal": gset, "uncal": {**gset, "pooled": {**gs, "mean_gap": _ci(0.9), "bures": _ci(0.4)}}}
                        for a in ARMS[1:]},
            "cal_closer_than_uncal": {"cal_coral": {"share": 0.75, "n": 4, "w2_diff": _ci(0.1)}},
            "bound_holds_share": 1.0, "bound_holds_n": 4, "folds": [0], "seeds": [0],
            "per_class_n": {"cap": 100, "min_real": 50, "min_gen": 50}, "feature_dim": 8, "classes": CLASSES}
    return rec


def _metrics(d, f1=0.8, fc=0.5):
    return {"contact_distance": d, "contact_error": 1.0, "false_contacts_per_100": fc, "interval_f1": f1,
            "accuracy": 0.9}


def _sequence():
    rng = np.random.default_rng(0)
    means = (("argmax", 9.0), ("majority", 4.0), ("hmm", 3.0), ("bs2", 1.0))
    rows = {k: [_metrics(float(d + rng.normal(0, 0.1))) for _ in range(40)] for k, d in means}
    h2 = bs2.h2_test(rows)
    mean = {k: bs2.mean(v) for k, v in rows.items()}
    ablation = {n: {"change": "x" * 25, "question": "y" * 25, "mean": _metrics(2.0 + i), "per_fold": [_metrics(2.0)],
                    "threshold": [0.5, None],
                    **{k: {"diff": 0.5, "lo": 0.1, "hi": 0.9, "resamples": 2000} for k in (
                        "ablation_minus_full_contact_distance", "full_minus_ablation_interval_f1",
                        "ablation_minus_full_contact_error")}} for i, n in enumerate(bs2.ABLATIONS)}
    per_seq = {"fold": [0] * 40, "n_windows": [60] * 40, "n_contacts": [2] * 40,
               **{k: {m: [r[m] for r in rows[k]] for m in rows[k][0]} for k in rows}}
    label = [0] * 20 + [1] * 20 + [2] * 20
    ex = {"label": label, "argmax": [0, 1] * 30, "majority": [0] * 18 + [1] * 24 + [2] * 18,
          "hmm": [0] * 19 + [1] * 20 + [2] * 21, "bs2": label, "contact_probability": [0.1] * 19 + [0.9, 0.9] + [0.1] * 39}
    holes = [{"hole": f"h{i}", "suite": s, "quality": q, **{k: _metrics(d + i) for k, d in means[1:]}}
             for i, (s, q) in enumerate((("alternating", "clean"), ("alternating", "worn"), ("massive", "clean")))]
    curves = {"majority_width": {"1": 5.0, "3": 4.0, "5": 4.5}, "hmm_stay": {"0.9": 3.5, "0.99": 3.0},
              "bs2_threshold": {"0.3": 1.5, "0.5": 1.0, "0.7": 1.2}}

    def lane(is_s=False):
        folds = [{"fold": f, "chosen": {"majority_width": 3, "hmm_stay": 0.9, "bs2_threshold": 0.5},
                  "n_sequences_built": {"train": 1, "val": 1, "test": 40}, "n_test_sequences": 40,
                  "n_test_contacts": 80, **mean, "curves": curves, "bs2_loss_curve": [1.0, 0.5], **({"holes": holes} if is_s else {})}
                 for f in range(2)]
        return {"folds": folds, "mean": mean, "h2": h2, "per_sequence": per_seq, "examples": [ex], "ablation": ablation}
    return {"schema": "corelog.sequence/v1", "record_version": "1.2.0", "family": "resnet50", "arch": bs2.ARCH,
            "n_sequences_requested": bs2.N_SEQ, "selection_criterion": "contact_distance",
            "metrics": {k: "" for k in ("contact_error", "false_contacts_per_100", "contact_distance", "interval_f1")},
            "variants": {V7: lane(), V35: lane(), "S-SEQ": lane(True)},
            "synthetic": {"suites": ["alternating", "massive"], "qualities": ["clean", "worn"]},
            "h2": {**h2, "lanes": [V7, V35, "S-SEQ"], "scope": "pooled"}}


def _write(d, name, rec, sch=None):
    jsonschema = pytest.importorskip("jsonschema")
    if sch:
        # the ladder schema points at ood.schema.json by name; the out-of-distribution part is validated on its own
        jsonschema.validate({k: v for k, v in rec.items() if k != "ood"}, schema(sch))
    (d / name).write_text(json.dumps(rec), encoding="utf-8")


@pytest.fixture()
def records(tmp_path):
    d = tmp_path / "records"
    d.mkdir()
    lad = _ladder()
    _write(d, "results.json", lad, "ladder.schema.json")
    pytest.importorskip("jsonschema").validate(lad["ood"], schema("ood.schema.json"))
    _write(d, "ood.json", lad["ood"], "ood.schema.json")
    _write(d, "bs1.json", _bs1(), "bs1.schema.json")
    _write(d, "sequence.json", _sequence(), "sequence.schema.json")
    return d


def _label_layout(n=200):
    rng = np.random.default_rng(1)
    return rng.integers(0, N_C, n).astype(np.int64)


@pytest.fixture()
def runs(tmp_path, monkeypatch, records):
    """Planted run outputs: BS-1 logits and pretraining records, the ladder's test logits and held-out-lithology
    features, and the run manifests, in tmp folders the script is redirected to."""
    rng = np.random.default_rng(2)
    label = _label_layout()
    data, models, outputs = tmp_path / "bs1-data", tmp_path / "bs1-models", tmp_path / "ladder-out"
    for d in (data, models, outputs):
        d.mkdir()
    test_idx = np.arange(60)
    defect_y = rng.integers(0, N_C, 30)

    def logits(y, acc):
        z = rng.normal(0, 1, (len(y), N_C))
        hit = rng.random(len(y)) < acc
        z[np.arange(len(y))[hit], y[hit]] += 4
        return z.astype(np.float32)
    for arm in ARMS:
        for k in ("0",) + KS:
            y = label[test_idx]
            np.savez(data / f"{arm}__k{k}__block-0__s0.npz", test_idx=test_idx, clean=logits(y, 0.8),
                     light=logits(y, 0.7), defect_idx=np.arange(30), defect_y=defect_y, defect=logits(defect_y, 0.6),
                     steps=np.int64(300), seconds=np.float64(40 + len(k)))
        if arm != "imagenet":
            (models / f"pretrain-{arm}-0-s0.json").write_text(json.dumps(
                {"seconds": 120.5, "loss_curve": [1.0, 0.5], "epochs": 4, "batch": 64, "lr": 0.001}), encoding="utf-8")
    lad = json.loads((records / "results.json").read_text(encoding="utf-8"))
    for m in lad["methods"]:
        for r in m["runs"]:
            np.savez(outputs / f"{r['run']}.npz", test_idx=test_idx, test_logits=logits(label[test_idx], 0.8))
    names = [f"{c[0]}.{c[2:]}" for c in ("1.a", "2.b", "3.c", "4.d", "5.e")]
    lab5 = rng.integers(0, 5, 200).astype(np.int64)
    for g in range(5):
        keep = np.array([c for c in range(5) if c != g])
        tr = np.arange(100, 200)
        f = rng.normal(0, 1, (200, 6)).astype(np.float32)
        np.savez(outputs / f"resnet50__{V35}__block-0__s0__lolo{g}.npz", train_idx=tr, f_train=f[100:],
                 test_idx=np.arange(100), test_logits=rng.normal(0, 1, (100, 4)).astype(np.float32), f_test=f[:100],
                 keep=keep, held=np.array([g]))
    man = records / "runs"
    man.mkdir()
    for i, (meth, wall) in enumerate((("svm_rbf", 10.0), ("svm_rbf", 14.0), ("resnet50", 600.0))):
        (man / f"{meth}__{V7}__block-{i}__s0.json").write_text(json.dumps(
            {"run": f"{meth}__{V7}__block-{i}__s0", "method": meth, "method_name": meth, "null": False,
             "wall_seconds": wall, "train_seconds": wall - 1, "peak_gpu_mb": 100.0 * (i + 1)}), encoding="utf-8")
    (man / "resnet50__sel.json").write_text(json.dumps({"run": "sel", "method": "resnet50", "selection_run": True,
                                                         "null": False, "wall_seconds": 1e9}), encoding="utf-8")
    monkeypatch.setattr(bs1, "dirs", lambda: (tmp_path, data, models))
    monkeypatch.setattr(MR, "ladder_outputs", lambda: outputs)

    def split_labels(variant):
        return (lab5, names) if variant == V35 else (label, CLASSES)
    monkeypatch.setattr(MR, "split_labels", split_labels)
    return tmp_path


def _all(records, out, *extra):
    MR.main(["--doc", "all", "--out", str(out), "--records", str(records), *extra])


def test_every_planned_label_has_its_file(records, runs, tmp_path):
    out = tmp_path / "out"
    _all(records, out)
    blocked = {("corelog-vision", "fig-size-latency.pdf")}
    for doc, figs in FIGURES.items():
        for f in figs:
            assert (out / doc / f"fig-{f}.pdf").stat().st_size > 1000, (doc, f)
    for doc, tabs in TABLES.items():
        for t in tabs:
            assert (out / doc / f"tab-{t}.tex").read_text(encoding="utf-8").count(r"\bottomrule") == 1, (doc, t)
    assert not (out / "corelog-vision" / "fig-size-latency.pdf").exists() and ("corelog-vision", "x") not in blocked


def test_no_internal_name_reaches_an_output(records, runs, tmp_path):
    out = tmp_path / "out"
    _all(records, out)
    for p in out.rglob("*.tex"):
        text = p.read_text(encoding="utf-8")
        body = "\n".join(line for line in text.splitlines() if not line.startswith("%"))
        for w in INTERNAL:
            assert w not in body, (p.name, w)
    for src in (ROOT / "scripts" / "manuscript_results.py",):
        lit = src.read_text(encoding="utf-8")
        for w in ("classical", "state of the art", "SOTA"):
            assert w not in lit


def test_tables_carry_the_records_numbers(records, runs, tmp_path):
    out = tmp_path / "out"
    _all(records, out)
    lad = json.loads((records / "results.json").read_text(encoding="utf-8"))
    b = json.loads((records / "bs1.json").read_text(encoding="utf-8"))
    s = json.loads((records / "sequence.json").read_text(encoding="utf-8"))
    rv, gp, cl = (out / d for d in ("corelog-vision", "generator-pretraining", "contact-localisation"))
    t7 = (rv / "tab-ladder-7.tex").read_text(encoding="utf-8")
    best = lad["methods"][2]["summary"][V7]["block"]["clean"]
    assert "ResNet-50" in t7 and MR.ci(best["macro_f1"]) in t7 and MR.ci(best["ece_temperature"]) in t7
    assert MR.ci(lad["methods"][2]["summary"][V35]["block"]["clean"]["accuracy"]) in (
        rv / "tab-ladder-35.tex").read_text(encoding="utf-8")
    pub = (rv / "tab-ladder-published.tex").read_text(encoding="utf-8")
    assert MR.ci(lad["methods"][2]["summary"][V7]["published"]["clean"]["macro_f1"]) in pub and "0.996" in pub
    assert "0.900" in (rv / "tab-ood-ladder.tex").read_text(encoding="utf-8")
    assert "0.330" in (rv / "tab-null.tex").read_text(encoding="utf-8")
    gain = (gp / "tab-gain.tex").read_text(encoding="utf-8")
    assert "+0.020 [+0.010, +0.030]" in gain and "supported" in gain and "1000" in gain
    assert MR.ci(b["curve"]["cal_coral"]["100"]["macro_f1"]) in (gp / "tab-main-curve.tex").read_text(encoding="utf-8")
    assert "+0.030 [+0.010, +0.050]" in (gp / "tab-robust.tex").read_text(encoding="utf-8")
    assert "+0.020 [+0.010, +0.030]" in (gp / "tab-ablation.tex").read_text(encoding="utf-8")
    assert "0.500" in (rv / "tab-bs1-curve.tex").read_text(encoding="utf-8")
    main = (cl / "tab-main-lanes.tex").read_text(encoding="utf-8")
    assert f"{s['variants']['S-SEQ']['mean']['bs2']['contact_distance']:.2f}" in main
    h2 = s["variants"]["S-SEQ"]["h2"]["hmm_minus_bs2_contact_distance"]
    h2t = (cl / "tab-h2.tex").read_text(encoding="utf-8")
    assert MR.diff(h2, 2) in h2t and "all lanes pooled" in h2t
    assert MR.diff(s["h2"]["hmm_minus_bs2_contact_distance"], 2) in (rv / "tab-seq-contacts.tex").read_text(
        encoding="utf-8")
    assert "0.9" in (cl / "tab-chosen.tex").read_text(encoding="utf-8")
    holes = (cl / "tab-holes.tex").read_text(encoding="utf-8")
    assert "alternating" in holes and "worn" in holes and "h2" in holes
    ab = (cl / "tab-ablation-results.tex").read_text(encoding="utf-8")
    assert "+0.500 [+0.100, +0.900]" in ab and "fixed at 0.5" in ab
    cost = (gp / "tab-cost.tex").read_text(encoding="utf-8")
    assert "120.5" in cost and "43" in cost
    assert "600" in (rv / "tab-runtimes.tex").read_text(encoding="utf-8")
    assert "1e9" not in (rv / "tab-runtimes.tex").read_text(encoding="utf-8")
    hyp = (rv / "tab-hypotheses.tex").read_text(encoding="utf-8")
    assert hyp.count("supported") >= 3


def test_a_null_bound_is_a_point_not_a_crash(records, runs, tmp_path):
    out = tmp_path / "out"
    _all(records, out)
    assert "0.500" in (out / "generator-pretraining" / "tab-main-curve.tex").read_text(encoding="utf-8")
    assert MR.ci({"n": 1, "mean": 0.5, "lo": None, "hi": None}) == "0.500"


def test_per_class_recall_is_recomputed_from_the_logits(records, runs, tmp_path):
    out = tmp_path / "out"
    _all(records, out)
    text = (out / "generator-pretraining" / "tab-per-class.tex").read_text(encoding="utf-8")
    z = np.load(bs1.dirs()[1] / "cal_coral__k100__block-0__s0.npz")
    y = _label_layout()[z["test_idx"]]
    hit = z["clean"].argmax(1) == y
    expect = float(hit[y == 0].mean())
    assert f"{expect:.3f}" in text and "1.red" in text


def test_missing_records_and_optional_keys_skip_with_a_line(tmp_path, records, capsys, runs):
    out = tmp_path / "empty-out"
    MR.main(["--doc", "all", "--out", str(out), "--records", str(tmp_path / "nothing")])
    printed = capsys.readouterr().out
    assert not list(out.rglob("*.tex")) and not list(out.rglob("*.pdf"))
    assert "skipped" in printed and "results.json" in printed and "bs1.json" in printed and "sequence.json" in printed
    # optional keys absent: the gap, the robustness test and the pooled test
    b = _bs1(with_gap=False, with_h1b=False)
    _write(records, "bs1.json", b, "bs1.schema.json")
    s = _sequence()
    s.pop("h2")
    _write(records, "sequence.json", s)
    out2 = tmp_path / "out2"
    _all(records, out2)
    printed = capsys.readouterr().out
    gp = out2 / "generator-pretraining"
    assert not (gp / "fig-feature-gap.pdf").exists() and "feature_gap" in printed
    assert not (gp / "tab-robust.tex").exists() and "h1b" in printed and not (gp / "fig-robust.pdf").exists()
    assert (gp / "tab-gain.tex").exists()
    assert "all lanes pooled" not in (out2 / "contact-localisation" / "tab-h2.tex").read_text(encoding="utf-8")


def test_no_run_outputs_skips_the_items_that_read_them(tmp_path, records, capsys, monkeypatch):
    monkeypatch.setattr(bs1, "dirs", lambda: (tmp_path, tmp_path / "none", tmp_path / "none2"))
    monkeypatch.setattr(MR, "ladder_outputs", lambda: tmp_path / "none3")
    out = tmp_path / "out"
    _all(records, out)
    printed = capsys.readouterr().out
    gp = out / "generator-pretraining"
    assert (gp / "tab-gain.tex").exists() and not (gp / "tab-per-class.tex").exists()
    assert not (gp / "tab-cost.tex").exists() and "tab-per-class.tex" in printed
    assert not (out / "corelog-vision" / "fig-ood-roc.pdf").exists() and "fig-ood-roc.pdf" in printed
    assert "fig-size-latency.pdf" in printed and "parity" in printed


def test_a_run_gives_byte_identical_tables(records, runs, tmp_path):
    _all(records, tmp_path / "a")
    _all(records, tmp_path / "b")
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*.tex"))
    assert len(names) >= 25
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n


def test_doc_selects_one_document(records, runs, tmp_path):
    out = tmp_path / "out"
    MR.main(["--doc", "contact-localisation", "--out", str(out), "--records", str(records)])
    assert [p.name for p in out.iterdir()] == ["contact-localisation"]


def test_the_default_folder_is_the_documents_figures_folder():
    assert MR.doc_folder("generator-pretraining") == ROOT / "manuscripts" / "generator-pretraining" / "figures"
