"""A ladder record built by the producing code (`record.build`) from planted runs: no GPU, no archive, no data root.

Three methods (the two L-1 baselines and one network family) on one variant, the five block folds at seed 0, each with a
label-permutation null, scored on 60 test images per fold, a defect set of 30 images, three classes. The methods differ
in how many images they get right, so the best method and the paired contrasts are known."""
import json
import types

import numpy as np

from pipeline.ladder import record

VARIANT = "DCID-512-7"
N_TEST, N_VAL, N_DEFECT, N_C, FOLDS = 60, 20, 30, 3, 5
RIGHT = {"svm_rbf": 0.55, "random_forest": 0.70, "resnet50": 0.90}      # the share of images each method gets right


def logits_for(y: np.ndarray, right: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    wrong = rng.random(len(y)) > right
    cls = np.where(wrong, (y + 1 + rng.integers(0, N_C - 1, len(y))) % N_C, y)
    return np.eye(N_C)[cls] * 4.0 + rng.normal(0, 0.3, (len(y), N_C))


def plant(tmp_path, monkeypatch, with_ood: bool = True) -> dict:
    """Write the planted manifests and outputs under tmp_path, point `record` at them and return `record.build`'s record."""
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    n = FOLDS * (N_TEST + N_VAL)
    label = np.arange(n) % N_C
    defect_y = np.arange(N_DEFECT) % N_C
    mans = []
    for method, right in RIGHT.items():
        for f in range(FOLDS):
            test_idx = np.arange(f * N_TEST, (f + 1) * N_TEST)
            val_idx = FOLDS * N_TEST + np.arange(f * N_VAL, (f + 1) * N_VAL)
            for null in (False, True):
                name = f"{method}__{VARIANT}__block-{f}__s0" + ("__null" if null else "")
                acc = 1 / N_C if null else right
                seed = 100 * f + (1 if null else 0) + 7 * list(RIGHT).index(method)
                np.savez(outputs / f"{name}.npz", val_idx=val_idx, val_logits=logits_for(label[val_idx], acc, seed),
                         test_idx=test_idx, test_logits=logits_for(label[test_idx], acc, seed + 1),
                         light_logits=logits_for(label[test_idx], acc - 0.1, seed + 2),
                         defect_logits=logits_for(defect_y, acc - 0.2, seed + 3))
                mans.append({"run": name, "variant": VARIANT, "split": f"block-{f}", "seed": 0, "method": method,
                             "ladder_id": "L-1" if method in ("svm_rbf", "random_forest") else "L-3",
                             "method_name": method, "null": null, "classes": [f"c{k}" for k in range(N_C)],
                             "splits_sha256": "a" * 64})
    pub = tmp_path / "published.json"
    pub.write_text(json.dumps({"source": "planted", "split": "an 8:2 split of every class, as in the article",
                               "resolution": "32 px", "in_statistics": False, "rows": [{"model": "published model"}]}))
    ood = tmp_path / "ood.json"
    if with_ood:
        ood.write_text(json.dumps(planted_ood()))
    monkeypatch.setenv("CORELOG_TRAINING", str(tmp_path))
    monkeypatch.setattr(record, "manifests", lambda: mans)
    monkeypatch.setattr(record, "PUBLISHED", pub)
    monkeypatch.setattr(record, "OOD", ood)
    monkeypatch.setattr(record, "SELECTION", tmp_path / "selection")
    monkeypatch.setattr(record.S, "splits_sha256", lambda: "a" * 64)
    monkeypatch.setattr("pipeline.ladder.cache.load", lambda training, v: (None, [f"m{k}" for k in range(n)]))
    monkeypatch.setattr(record.S, "layout", lambda members, v: types.SimpleNamespace(
        label=label, classes=[f"c{k}" for k in range(N_C)]))
    monkeypatch.setattr(record, "defect_labels", lambda v, classes: defect_y)
    return record.build(outputs)


def planted_ood() -> dict:
    score = {"auroc": 0.9, "aupr": 0.8, "fpr_at_95_tpr": 0.3}
    three = {s: dict(score) for s in ("mahalanobis", "energy", "knn")}
    fam = {**three, "networks": [{"network": "n0", **three}]}
    return {"schema": "corelog.ood-ladder/v1", "backbone": "resnet50", "scores": {s: "" for s in three},
            "non_core_source": "planted", "families": {k: fam for k in ("held_out_lithologies", "defect_sets", "non_core")}}
