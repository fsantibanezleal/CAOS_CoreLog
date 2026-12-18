"""Planted-answer checks of the decision paths of the ladder, BS-1 and BS-2 (review 2026-12-18, F16): each builds inputs
whose verdict is known and asserts the code reaches it, so a test cannot pass by repeating the code's own rule on the
code's own numbers."""
import json
import types

import numpy as np
import pytest

from pipeline.ladder import bs1, bs2, record
from pipeline.ladder import metrics as M
from pipeline.ladder import train as T


# ------------------------------------------------------------------------------------------------------------ metrics

def test_aupr_ties_do_not_depend_on_order():
    # all scores tie: precision is the positive share whatever the order (3 of 5)
    assert M.aupr(np.zeros(2), np.zeros(3)) == pytest.approx(0.6)
    assert M.aupr(np.ones(2), np.ones(3)) == pytest.approx(0.6)
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 4, 200).astype(float), rng.integers(1, 5, 150).astype(float)
    want = sk.average_precision_score(np.r_[np.zeros(200), np.ones(150)], np.r_[a, b])
    assert M.aupr(a, b) == pytest.approx(want)


def test_temperature_at_bound_is_flagged():
    assert M.at_bound(0.05) and M.at_bound(19.9) and not M.at_bound(1.3)
    # logits that are all wrong and confident: the NLL falls as T grows, so the fit runs to the upper bound
    lo = np.tile(np.array([[10.0, 0.0]]), (50, 1))
    t = M.fit_temperature(lo, np.ones(50, dtype=int))
    assert M.at_bound(t)


def test_paired_f1_bootstrap_counts_a_shared_image_once():
    y = np.array([0, 1] * 50)
    good, bad = y.copy(), 1 - y
    # five folds of the same 100 images: the interval is the one of 100 images, not of 500
    r = M.paired_f1_bootstrap([(y, good, bad)] * 5, 2, shared=True, n=200)
    assert r["diff"] == pytest.approx(1.0) and r["lo"] > 0.9
    with pytest.raises(ValueError):
        M.paired_f1_bootstrap([(y, good, bad), (y[:10], good[:10], bad[:10])], 2, shared=True)
    # pooled folds of different images: same answer on a perfect against an all-wrong predictor
    r = M.paired_f1_bootstrap([(y, good, bad), (y[:40], good[:40], bad[:40])], 2, shared=False, n=200)
    assert r["diff"] == pytest.approx(1.0)


# -------------------------------------------------------------------------------------------------------------- train

def test_infer_reorder_returns_the_order_of_the_index():
    idx = np.array([42, 7, 19, 3, 88, 5, 61])
    chunks = [np.sort(idx[s:s + 3]) for s in range(0, len(idx), 3)]     # as Batches sorts each chunk
    out = np.concatenate(chunks)                                        # the rows the network returns, in chunk order
    assert out[T.restore_order(chunks, idx)].tolist() == idx.tolist()


def test_select_cell_adopts_a_matching_run_and_retrains_the_rest(tmp_path, monkeypatch):
    man_dir, sel_dir, outputs, weights = (tmp_path / d for d in ("runs", "selection", "out", "w"))
    for d in (man_dir, sel_dir, outputs, weights):
        d.mkdir()
    monkeypatch.setattr(T, "MANIFESTS", man_dir)
    monkeypatch.setattr(T, "SELECTION", sel_dir)
    monkeypatch.setattr(T, "LR_GRID", {"default": (1e-4, 3e-4, 1e-3), "lora": (1e-3,)})
    from pipeline.ladder import models
    monkeypatch.setattr(models, "FAMILIES", {"fam": types.SimpleNamespace(lora=False)})
    cell = T.run_name("fam", "V", "block-0", 0)
    # an old seed-0 cell trained at 3e-4: it is adopted as that rate's run, not trained again
    (man_dir / f"{cell}.json").write_text(json.dumps({"run": cell, "hyperparameters": {"lr": 3e-4, "epochs": 5}}))
    np.savez(outputs / f"{cell}.npz", val_idx=np.arange(4))
    trained = []

    def fake_run(family, data, split, seed, lr, null, epochs, batch, outputs_, weights_, name, extra=None):
        trained.append(lr)
        (man_dir / f"{name}.json").write_text(json.dumps({"run": name, "hyperparameters": {"lr": lr, "epochs": epochs},
                                                          **(extra or {})}))
        np.savez(outputs_ / f"{name}.npz", val_idx=np.arange(4))

    score = {1e-4: 0.5, 3e-4: 0.9, 1e-3: 0.7}
    monkeypatch.setattr(T, "run", fake_run)
    monkeypatch.setattr(T, "val_macro_f1", lambda o, name, data: score[next(lr for lr in score
                                                                           if name.endswith(f"__lr{lr:g}"))])
    lr = T.select_cell("fam", None, "V", "block-0", 5, 8, outputs, weights)
    assert lr == pytest.approx(3e-4)
    assert sorted(trained) == [1e-4, 1e-3]
    adopted = json.loads((man_dir / f"{T.run_name('fam', 'V', 'block-0', 0, lr=3e-4)}.json").read_text())
    assert adopted["adopted_from"] == cell and adopted["selection_run"] is True
    assert T.chosen("fam", "V", "block-0")["lr"] == pytest.approx(3e-4)
    with pytest.raises(SystemExit):
        T.chosen("fam", "V", "block-1")


# --------------------------------------------------------------------------------------------------------------- BS-1

def _fake_load(results):
    def load(arm, k, fold, seed):
        return results.get((arm, k, fold, seed))
    return load


def test_boot_f1_diff_finds_a_planted_gain():
    y = np.array([0, 1, 2] * 40)
    lay = types.SimpleNamespace(label=y)
    eye = np.eye(3)
    res = {}
    for fold in (0, 1):
        res[("cal_coral", 10, fold, 0)] = {"test_idx": np.arange(len(y)), "clean": eye[y]}
        res[("imagenet", 10, fold, 0)] = {"test_idx": np.arange(len(y)), "clean": eye[(y + 1) % 3]}
    d = bs1.boot_f1_diff("cal_coral", "imagenet", 10, [0, 1], [0], lay, 3, _fake_load(res), n=200)
    assert d["diff"] == pytest.approx(1.0) and d["lo"] > 0.9 and d["runs"] == 2
    # no gain: the same predictions on both sides give zero with zero width
    res2 = {k: v for k, v in res.items() if k[0] == "cal_coral"}
    res2.update({("imagenet", 10, f, 0): res[("cal_coral", 10, f, 0)] for f in (0, 1)})
    d = bs1.boot_f1_diff("cal_coral", "imagenet", 10, [0, 1], [0], lay, 3, _fake_load(res2), n=200)
    assert d["diff"] == 0 and d["lo"] == 0 and d["hi"] == 0


def _h1b_setup(tmp_path, monkeypatch, ladder_light_ok, ladder_defect_ok):
    n, nd = 200, 100
    y = np.arange(n) % 2
    dy = np.arange(nd) % 2
    nmem = [f"x/noise/{'test' if i < nd else 'train'}/{c}/{i}.png" for i, c in enumerate(["a", "b"] * nd)]
    monkeypatch.setattr(bs1, "load_cache", lambda training, v: (None, nmem))
    monkeypatch.setattr(T, "defect_duplicates", lambda v, m: np.zeros(len(m), dtype=bool))
    eye = np.eye(2)
    # BS-1: right everywhere, so its drop is zero under both conditions
    bs = {"test_idx": np.arange(n), "clean": eye[y], "light": eye[y], "defect": eye[dy], "defect_y": dy}
    # the ladder: right on clean, wrong on a condition where it is told to fail
    full_defect_y = np.r_[dy, dy]
    lad = {"test_idx": np.arange(n), "test_logits": eye[y], "light_logits": eye[y if ladder_light_ok else 1 - y],
           "defect_logits": eye[full_defect_y if ladder_defect_ok else 1 - full_defect_y]}
    for fold in (0, 1):
        np.savez(tmp_path / f"{T.run_name('lad', bs1.VARIANT, f'block-{fold}', 0)}.npz", **lad)
    res = {("cal_coral", "all", f, 0): bs for f in (0, 1)}
    return types.SimpleNamespace(label=y), _fake_load(res)


@pytest.mark.parametrize("light_ok, defect_ok, light, defect, overall", [
    (False, False, "supported", "supported", "supported"),
    (False, True, "supported", "refuted", "refuted"),
    (True, False, "refuted", "supported", "refuted"),
])
def test_h1b_needs_both_conditions(tmp_path, monkeypatch, light_ok, defect_ok, light, defect, overall):
    lay, load = _h1b_setup(tmp_path, monkeypatch, light_ok, defect_ok)
    out = bs1.h1b("lad", [0, 1], lay, load, tmp_path, tmp_path, n=200)
    assert out["light"]["verdict"] == light and out["defect"]["verdict"] == defect and out["verdict"] == overall
    assert out["folds"] == 2


def test_ladder_best_is_read_from_the_record(tmp_path, monkeypatch):
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"comparisons": {bs1.VARIANT: {"clean": {"best": "resnet50"}}}}))
    monkeypatch.setattr(bs1, "LADDER_RESULTS", p)
    assert bs1.ladder_best_method(None) == "resnet50"
    assert bs1.ladder_best_method("resnet50") == "resnet50"
    with pytest.raises(SystemExit):
        bs1.ladder_best_method("svm_rbf")


# --------------------------------------------------------------------------------------------------------------- BS-2

def test_refine_cuts_at_the_planted_boundary():
    prob = np.zeros((20, 2))
    prob[:8, 0] = prob[8:, 1] = 1.0
    pb = np.full(19, 0.05)
    pb[7] = 0.95                                  # the contact between window 7 and window 8
    pb[3] = 0.6                                   # a weaker peak, inside the first unit
    path = bs2.refine(prob, pb, 0.5)
    assert path[:8].tolist() == [0] * 8 and path[8:].tolist() == [1] * 12
    # above every peak: no cut, one class for the whole sequence
    assert len(set(bs2.refine(prob, pb, 0.99).tolist())) == 1


def _rows(bs2_dist, base_dist, bs2_f1, base_f1, n=60):
    r = lambda d, f: {"contact_distance": d, "contact_error": d, "false_contacts_per_100": 0.0,  # noqa: E731
                      "interval_f1": f, "accuracy": 0.9}
    rng = np.random.default_rng(0)
    jit = rng.normal(0, 0.1, n)
    return {"bs2": [r(bs2_dist + j, bs2_f1) for j in jit], "hmm": [r(base_dist + j, base_f1) for j in jit],
            "majority": [r(base_dist + 0.5 + j, base_f1) for j in jit], "argmax": [r(9.0, 0.1) for _ in jit]}


def test_h2_supported_only_when_both_baselines_lose():
    assert bs2.h2_test(_rows(1.0, 3.0, 0.8, 0.7))["verdict"] == "supported"
    # BS-2's distance is lower but its interval F1 falls clearly below the baselines'
    assert bs2.h2_test(_rows(1.0, 3.0, 0.4, 0.8))["verdict"] == "refuted"
    # BS-2 is worse on distance
    assert bs2.h2_test(_rows(3.0, 1.0, 0.8, 0.8))["verdict"] == "refuted"


# ------------------------------------------------------------------------------------------------------------- record

def test_record_pair_on_the_defect_set_averages_folds():
    y = np.array([0, 1] * 30)
    right, wrong = (y, y), (y, 1 - y)
    preds = {"a": [right] * 5, "svm_rbf": [wrong] * 5}
    r = record._pair("a", "svm_rbf", preds, "defect", 2, "a")
    assert r["accuracy"]["diff"] == pytest.approx(1.0) and r["macro_f1"]["diff"] == pytest.approx(1.0)
    assert r["first"] == "a" and r["second"] == "svm_rbf"


def test_null_summary_counts_each_null_once():
    runs = [{"variant": "V", "split": f"block-{f}", "seed": s, "null_run": f"n{f}", "null_accuracy": 0.1 * (f + 1),
             **{c: {k: 0.5 for k in record.METRICS} for c in ("clean", "light", "defect")}}
            for f in range(2) for s in range(3)]
    out = record.summary(runs)["V"]["block"]
    assert out["null_runs"] == 2 and out["null_accuracy"]["n"] == 2
    assert out["null_accuracy"]["mean"] == pytest.approx(0.15)


def test_uncalibrated_plan_is_one_set_for_every_fold():
    # the uncalibrated analogues are one file shared by the folds: their plan must not depend on the fold
    classes = sorted(bs1.FAMILIES)[:3]
    assert bs1.plan("uncal", 0, classes) == bs1.plan("uncal", 3, classes)


def test_each_fold_and_seed_has_its_own_pretraining():
    # the 15 runs of an arm and label count are independent replicates only if no two share a pretraining
    seeds = {bs1.pretrain_seed(f, s) for f in range(5) for s in range(3)}
    assert len(seeds) == 15


class _Flaky:
    """An array whose reads fail: `short` times with a memory shortage, then for good if `fatal`."""

    def __init__(self, x, short=0, fatal=False):
        self.x, self.short, self.fatal = x, short, fatal

    def __getitem__(self, i):
        if self.fatal:
            raise ValueError("unreadable")
        if self.short:
            self.short -= 1
            raise MemoryError
        return self.x[i]


def test_batches_wait_out_a_memory_shortage(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("pinned memory needs CUDA")
    monkeypatch.setattr(T.Batches, "WAIT", 0.01)
    x = np.arange(10 * 2, dtype=np.uint8).reshape(10, 2)
    got = [c for c, _ in T.Batches(_Flaky(x, short=3), np.arange(10), 4, drop_last=False)]
    assert [list(c) for c in got] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]


def test_batches_report_a_failed_gather_instead_of_hanging():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("pinned memory needs CUDA")
    x = np.zeros((6, 2), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="gathering a batch failed"):
        list(T.Batches(_Flaky(x, fatal=True), np.arange(6), 3, drop_last=False))
