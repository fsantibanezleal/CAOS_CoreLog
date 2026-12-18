"""The manuscripts' result tables and figures come from the records (DL-013): planted records that satisfy the four
schemas are turned into tables whose numbers are the records' numbers, and a missing record writes nothing."""
import importlib.util
import json

import numpy as np
import pytest

from pipeline.ladder import bs2, record

from ._records import ROOT, schema

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location("manuscript_results", ROOT / "scripts" / "manuscript_results.py")
MR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MR)


def _cond(acc, n_c=3):
    cm = [[5 if i == j else 0 for j in range(n_c)] for i in range(n_c)]
    return {"n": 5 * n_c, "accuracy": acc, "macro_f1": acc, "per_class_recall": [acc] * n_c, "confusion": cm,
            "ece": 0.05, "ece_temperature": 0.02}


def _ladder():
    methods = []
    for name, acc in (("svm_rbf", 0.80), ("resnet50", 0.90)):
        runs = [{"run": f"{name}__V__block-{f}__s0", "variant": "V", "split": f"block-{f}", "seed": 0,
                 "temperature": 1.2, "temperature_at_bound": False, "clean": _cond(acc + 0.01 * f),
                 "light": _cond(acc - 0.1), "defect": _cond(acc - 0.2), "null_accuracy": 0.33,
                 "null_run": f"{name}__V__block-{f}__s0__null"} for f in range(5)]
        methods.append({"method": name, "ladder_id": "L-1" if name == "svm_rbf" else "L-3",
                        "method_name": "RBF SVM" if name == "svm_rbf" else "ResNet-50", "selection": {},
                        "runs": runs, "summary": record.summary(runs)})
    pair = {"diff": 0.1, "lo": 0.05, "hi": 0.15, "resamples": 1000}
    comps = {"V": {c: {"best": "resnet50", "against": [], "reading": "",
                       "baselines": {"svm_rbf": [{"method": "resnet50", "first": "resnet50", "second": "svm_rbf",
                                                  "accuracy": pair, "macro_f1": pair}]}}
                   for c in ("clean", "light", "defect")}}
    sc = {"auroc": 0.9, "aupr": 0.8, "fpr_at_95_tpr": 0.3}
    fam = {s: sc for s in ("mahalanobis", "energy", "knn")}
    ood = {"schema": "corelog.ood-ladder/v1", "backbone": "resnet50", "scores": {k: "" for k in fam}, "non_core_source": "DTD",
           "families": {f: {**fam, "networks": [{"network": "n", **fam}]}
                        for f in ("held_out_lithologies", "defect_sets", "non_core")}}
    pub = {"source": "Li et al. 2025", "split": "DCID's own 8:2 split", "resolution": "32 px", "in_statistics": False,
           "rows": [{"model": "x"}]}
    return {"schema": "corelog.ladder/v1", "splits_sha256": "0" * 64, "conditions": {c: "" for c in ("clean", "light", "defect")},
            "statistics": {}, "methods": methods, "comparisons": comps, "published_reference": pub, "ood": ood}


def _bs1():
    ci = {"n": 15, "mean": 0.8, "lo": 0.78, "hi": 0.82}
    gain = {"diff": 0.02, "lo": 0.01, "hi": 0.03, "runs": 15, "resamples": 1000}
    ks = ("10", "100", "1000", "all")
    point = {"macro_f1": ci, "accuracy_clean": ci, "accuracy_light": ci, "accuracy_defect": ci}
    drop = {"ladder_drop_minus_bs1_drop": 0.03, "lo": 0.01, "hi": 0.05, "resamples": 1000, "verdict": "supported"}
    return {"schema": "corelog.bs1/v1", "family": "mobilenetv3_large", "variant": "DCID-512-7", "folds": [0], "seeds": [0],
            "pretrain": {}, "finetune": {}, "per_class": 2000, "uncal": {},
            "curve": {a: {k: point for k in ("0",) + ks} for a in ("imagenet", "cal_coral", "cal", "uncal_coral", "uncal")},
            "macro_f1_gain_over_imagenet": {a: {k: gain for k in ks} for a in ("cal_coral", "cal", "uncal_coral", "uncal")},
            "ablation": {n: {k: gain for k in ks} for n in ("cal_coral_minus_uncal_coral", "cal_coral_minus_cal",
                                                           "cal_minus_uncal")},
            "h1a": {"verdict": "supported", "label_counts_with_a_gain": [10], "rule": "x" * 50},
            "h1b": {"ladder_method": "resnet50", "folds": 5, "light": drop, "defect": drop, "verdict": "supported",
                    "rule": "x" * 50}}


def _sequence():
    rng = np.random.default_rng(0)
    rows = {k: [{"contact_distance": float(d + rng.normal(0, 0.1)), "contact_error": 1.0, "false_contacts_per_100": 0.5,
                 "interval_f1": 0.8, "accuracy": 0.9} for _ in range(40)]
            for k, d in (("argmax", 9.0), ("majority", 4.0), ("hmm", 3.0), ("bs2", 1.0))}
    h2 = bs2.h2_test(rows)
    mean = {k: bs2.mean(v) for k, v in rows.items()}
    fold = {"fold": 0, "chosen": {"majority_width": 3, "hmm_stay": 0.9, "bs2_threshold": 0.5},
            "n_sequences_built": {"train": 1, "val": 1, "test": 40}, "n_test_sequences": 40, "n_test_contacts": 80, **mean}
    lane = {"folds": [fold], "mean": mean, "h2": h2}
    return {"schema": "corelog.sequence/v1", "family": "resnet50", "arch": bs2.ARCH, "n_sequences_requested": bs2.N_SEQ,
            "selection_criterion": "contact_distance",
            "metrics": {k: "" for k in ("contact_error", "false_contacts_per_100", "contact_distance", "interval_f1")},
            "variants": {"DCID-512-7": lane, "DCID-512-35": lane, "S-SEQ": lane},
            "h2": {**h2, "lanes": ["DCID-512-7", "DCID-512-35", "S-SEQ"], "scope": "pooled"}}


@pytest.fixture()
def records(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    d = tmp_path / "records"
    d.mkdir()
    for name, rec, sch in (("results.json", _ladder(), None), ("bs1.json", _bs1(), "bs1.schema.json"),
                           ("sequence.json", _sequence(), "sequence.schema.json")):
        if sch:
            jsonschema.validate(rec, schema(sch))
        (d / name).write_text(json.dumps(rec), encoding="utf-8")
    jsonschema.validate(_ladder()["ood"], schema("ood.schema.json"))
    return d


def test_tables_carry_the_records_numbers(records, tmp_path):
    out = tmp_path / "out"
    MR.main(["--out", str(out), "--records", str(records)])
    lad = (out / "tab-ladder-v.tex").read_text(encoding="utf-8")
    rec = json.loads((records / "results.json").read_text(encoding="utf-8"))
    m = rec["methods"][1]["summary"]["V"]["block"]["clean"]["macro_f1"]
    assert MR.ci(m) in lad and "ResNet-50" in lad and r"\toprule" in lad
    assert "+0.100 [+0.050, +0.150]" in (out / "tab-baselines-v.tex").read_text(encoding="utf-8")
    assert "0.900" in (out / "tab-ood.tex").read_text(encoding="utf-8")
    seq = (out / "tab-sequence-tests.tex").read_text(encoding="utf-8")
    assert "all lanes pooled" in seq and "supported" in seq
    assert "supported" in (out / "tab-bs1-robustness.tex").read_text(encoding="utf-8")
    for f in ("fig-ladder-v.pdf", "fig-recall-v.pdf", "fig-bs1-curve.pdf", "fig-sequence.pdf"):
        assert (out / f).stat().st_size > 1000, f


def test_a_missing_record_writes_nothing(tmp_path, capsys):
    out = tmp_path / "out"
    MR.main(["--out", str(out), "--records", str(tmp_path)])
    assert not list(out.iterdir())
    assert "results.json, bs1.json, sequence.json" in capsys.readouterr().out
