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


def _h1b_files(tmp_path, monkeypatch, bs_clean, bs_light, lad_clean, lad_light, bs_def, lad_def_test, lad_def_train=None,
               folds=(0, 1), defect_idx=None, n_train_side=None):
    """Planted outputs of BS-1 and of a ladder method on the same folds. Each argument is a boolean 'right' vector: the
    clean and lit test images (length n), the defect test images (length nd) and the ladder's defect scores of the
    published test side and of the training side (the ladder scores the whole defect set, test side first). The
    published defect test images are indices 0..nd-1 of the defect cache unless `defect_idx` says otherwise."""
    n, nd = len(bs_clean), len(bs_def)
    n_tr = nd if n_train_side is None else n_train_side
    lad_def_train = np.zeros(n_tr, dtype=bool) if lad_def_train is None else lad_def_train
    y, dy = np.arange(n) % 2, np.arange(nd) % 2
    nmem = [f"x/noise/{'test' if i < nd else 'train'}/{c}/{i}.png" for i, c in enumerate(["a", "b"] * ((nd + n_tr) // 2 + 1))]
    nmem = nmem[:nd + n_tr]
    monkeypatch.setattr(bs1, "load_cache", lambda training, v: (None, nmem))
    monkeypatch.setattr(T, "defect_duplicates", lambda v, m: np.zeros(len(m), dtype=bool))
    eye = np.eye(2)

    def lo(right, truth):
        return eye[np.where(right, truth, 1 - truth)]
    bs = {"test_idx": np.arange(n), "clean": lo(bs_clean, y), "light": lo(bs_light, y), "defect": lo(bs_def, dy),
          "defect_y": dy, "defect_idx": np.arange(nd) if defect_idx is None else defect_idx}
    ty = np.r_[dy, np.arange(n_tr) % 2]
    lad = {"test_idx": np.arange(n), "test_logits": lo(lad_clean, y), "light_logits": lo(lad_light, y),
           "defect_logits": lo(np.r_[lad_def_test, lad_def_train], ty)}
    for fold in folds:
        np.savez(tmp_path / f"{T.run_name('lad', bs1.VARIANT, f'block-{fold}', 0)}.npz", **lad)
    res = {("cal_coral", "all", f, 0): bs for f in folds}
    return types.SimpleNamespace(label=y), _fake_load(res)


def _h1b_setup(tmp_path, monkeypatch, ladder_light_ok, ladder_defect_ok, n_defect_train=100):
    """BS-1 right everywhere (its drop is zero under both conditions); the ladder right on clean and wrong where told to
    be. The ladder's scores of the defect set's training side are the opposite of its test side's, so choosing the wrong
    side changes the verdict."""
    n, nd = 200, 100
    yes, no = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    d_yes, d_no = np.ones(nd, dtype=bool), np.zeros(nd, dtype=bool)
    ok = d_yes if ladder_defect_ok else d_no
    return _h1b_files(tmp_path, monkeypatch, yes, yes, yes, yes if ladder_light_ok else no, d_yes, ok,
                      lad_def_train=np.where(ok[:1], False, True).repeat(n_defect_train), n_train_side=n_defect_train)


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
    idx = np.arange(len(y))
    right, wrong = (y, y, idx), (y, 1 - y, idx)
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


# ------------------------------------------------------------------------------------------- BS-2 ablation (2026-12-18)

def _world(n_c=3, per=1000, seed=0):
    """Crops of n_c classes in stretches, each class cut into train, validation and test crops, and sequences on them."""
    from pipeline.ladder import sequences as Q
    from pipeline.ladder import split as S
    label = np.repeat(np.arange(n_c), per)
    rank = np.tile(np.arange(per), n_c)
    role = np.tile(np.r_[np.full(400, S.TRAIN), np.full(200, S.VAL), np.full(400, S.TEST)], n_c)
    seqs = {p: Q.build(label, rank, role, code, n, seed=seed + k)
            for k, (p, code, n) in enumerate((("train", S.TRAIN, 12), ("val", S.VAL, 8), ("test", S.TEST, 10)))}
    return label, seqs


def _soft_of(label, n_c, flip=0.2):
    def soft(q):
        rng = np.random.default_rng(int(q.idx[0]) + 7)
        wrong = rng.random(len(q.idx)) < flip
        cls = np.where(wrong, (q.label + 1) % n_c, q.label)
        return np.eye(n_c)[cls] * 0.8 + 0.2 / n_c
    return soft


def _fake_infer(net, seqs, feats):
    """What a trained network would return: a sharp contact peak at every true contact, shifted two windows when the
    network is marked bad, and the classes of the sequence with a few wrong positions."""
    out = []
    for q in seqs:
        prob = np.eye(3)[q.label] * 0.9 + 0.1 / 3
        pb = np.full(len(q.label) - 1, 0.05)
        shift = 2 if net.bad else 0
        for c in q.contacts:
            pb[min(c - 1 + shift, len(pb) - 1)] = 0.9
        out.append((prob, pb))
    return out


def _fake_train(seqs, feats, n_classes, seed, arch=None):
    arch = bs2.ARCH if arch is None else arch
    return types.SimpleNamespace(loss_curve=[1.0, 0.5, 0.25], arch=arch, bad=arch["layers"] == 4,
                                 channels_are_classes=feats.shape[1] == n_classes)


def test_there_are_exactly_seven_ablations_with_a_change_and_a_question():
    assert list(bs2.ABLATIONS) == ["argmax_head", "fixed_threshold", "no_boundary_loss", "no_smoothing", "one_stage",
                                   "shallow", "probabilities_input"]
    for spec in bs2.ABLATIONS.values():
        assert len(spec["change"]) > 20 and len(spec["question"]) > 20 and spec["read"] in ("argmax", "fixed", "chosen")
    # read without cuts: no threshold; read with cuts: chosen on validation, except the fixed one
    assert {n for n, s in bs2.ABLATIONS.items() if s["read"] == "argmax"} == {"argmax_head", "no_boundary_loss"}
    assert bs2.ABLATIONS["fixed_threshold"]["read"] == "fixed"


def test_retrained_ablations_change_only_what_they_name():
    base = dict(bs2.ARCH)
    assert bs2.ablation_arch("no_boundary_loss") == {**base, "boundary_weight": 0.0}
    assert bs2.ablation_arch("no_smoothing") == {**base, "smooth_weight": 0.0}
    assert bs2.ablation_arch("one_stage") == {**base, "stages": 1}
    assert bs2.ablation_arch("shallow") == {**base, "layers": 4}
    for n in ("argmax_head", "fixed_threshold", "probabilities_input"):
        assert bs2.ablation_arch(n) == base
    assert bs2.ARCH["layers"] == 8 and bs2.ARCH["stages"] == 2          # the global is never edited


def test_shallow_has_four_layers_and_one_stage_has_no_refinement():
    full = bs2.network(16, 3)
    assert len(full.first.layers) == 8 and len(full.refine) == 1
    shallow = bs2.network(16, 3, bs2.ablation_arch("shallow"))
    assert len(shallow.first.layers) == 4 and len(shallow.refine[0].layers) == 4
    one = bs2.network(16, 3, bs2.ablation_arch("one_stage"))
    assert len(one.refine) == 0 and len(one.first.layers) == 8
    # receptive field 2^(L+1) - 1 windows: dilations 1 .. 2^(L-1) on kernel 3
    dil = [m.conv.dilation[0] for m in shallow.first.layers]
    assert dil == [1, 2, 4, 8] and 1 + 2 * sum(dil) == 31


def test_probabilities_input_has_one_channel_per_class():
    label, seqs = _world(n_c=3)
    soft = _soft_of(label, 3)
    emb = np.random.default_rng(0).normal(size=(len(label), 64)).astype(np.float32)
    table = bs2.ablation_input("probabilities_input", emb, soft, seqs, 3)
    assert table.shape == (len(label), 3)
    q = seqs["test"][0]
    np.testing.assert_allclose(table[q.idx], soft(q), atol=1e-6)
    assert bs2.ablation_input("shallow", emb, soft, seqs, 3) is emb          # every other ablation reads the embedding


def test_reads_without_cuts_have_no_threshold_and_chosen_ones_pick_by_validation():
    label, seqs = _world()
    net_good, net_bad = types.SimpleNamespace(bad=False), types.SimpleNamespace(bad=True)
    outs = _fake_infer(net_good, seqs["test"], np.zeros((1, 3)))
    paths, t, vals = bs2.read_out("argmax", outs, [], [])
    assert t is None and vals == {} and all(p.tolist() == q.label.tolist() for p, q in zip(paths, seqs["test"]))
    paths, t, _ = bs2.read_out("fixed", outs, [], [])
    assert t == 0.5 and len(paths) == len(seqs["test"])
    # a chosen read: the validation outputs peak at 0.9, so every threshold up to 0.7 cuts; the choice is by criterion
    v_out = _fake_infer(net_good, seqs["val"], np.zeros((1, 3)))
    paths, t, vals = bs2.read_out("chosen", outs, v_out, seqs["val"])
    assert t in bs2.THRESH and set(vals) == set(bs2.THRESH) and vals[t] == min(vals.values())
    assert vals[t] == 0.0                                                    # planted peaks sit on the true contacts
    paths, t, vals = bs2.read_out("chosen", _fake_infer(net_bad, seqs["test"], np.zeros((1, 3))),
                                  _fake_infer(net_bad, seqs["val"], np.zeros((1, 3))), seqs["val"])
    assert vals[t] > 0.0


def test_every_ablation_is_paired_with_the_full_model():
    # planted: the ablation misplaces every contact by two windows, the full model by none
    n = 40
    full = [{"contact_error": 0.0, "contact_distance": 0.0, "false_contacts_per_100": 0.0, "interval_f1": 0.9,
             "accuracy": 0.95} for _ in range(n)]
    abl = [{"contact_error": 2.0, "contact_distance": 2.0 + 0.1 * (k % 3), "false_contacts_per_100": 1.0,
            "interval_f1": 0.5, "accuracy": 0.9} for k in range(n)]
    rec = bs2.ablation_record("shallow", [abl[:20], abl[20:]], [0.5, 0.4], full)
    d = rec["ablation_minus_full_contact_distance"]
    assert d["diff"] > 0 and d["lo"] > 0 and d["resamples"] == 2000          # the removed part helps: a positive interval
    assert rec["full_minus_ablation_interval_f1"]["lo"] > 0 and rec["ablation_minus_full_contact_error"]["lo"] > 0
    assert rec["mean"]["contact_distance"] == pytest.approx(2.1, abs=0.01) and rec["threshold"] == [0.5, 0.4]
    assert len(rec["per_fold"]) == 2 and len(rec["change"]) > 20 and len(rec["question"]) > 20
    # the reverse: an ablation that is better yields a negative interval
    better = bs2.ablation_record("shallow", [full[:20], full[20:]], [None, None], abl)
    assert better["ablation_minus_full_contact_distance"]["hi"] < 0
    # not the same sequences: refused, never a silent truncation
    with pytest.raises(ValueError):
        bs2.ablation_record("shallow", [abl[:10]], [0.5], full)


def _fake_folds(n_folds=2):
    label, _ = _world()
    for fold in range(n_folds):
        _, seqs = _world(seed=10 * fold)
        feats = np.random.default_rng(fold).normal(size=(len(label), 8)).astype(np.float32)
        prior = np.full(3, 1 / 3)
        yield fold, 3, feats, _soft_of(label, 3), prior, seqs, lambda res: {}


def test_lane_records_curves_per_sequence_examples_and_ablations(monkeypatch):
    monkeypatch.setattr(bs2, "train_model", _fake_train)
    monkeypatch.setattr(bs2, "infer", _fake_infer)
    out = bs2.lane(_fake_folds())
    assert [f["fold"] for f in out["folds"]] == [0, 1]
    for f in out["folds"]:
        assert set(f["curves"]) == {"majority_width", "hmm_stay", "bs2_threshold"}
        assert set(f["curves"]["bs2_threshold"]) == {str(t) for t in bs2.THRESH}
        assert set(f["curves"]["majority_width"]) == {str(w) for w in bs2.WIDTHS}
        assert f["bs2_loss_curve"] == [1.0, 0.5, 0.25]
        assert f["chosen"]["bs2_threshold"] == float(min(f["curves"]["bs2_threshold"],
                                                         key=f["curves"]["bs2_threshold"].get))
    ps = out["per_sequence"]
    n = sum(f["n_test_sequences"] for f in out["folds"])
    assert ps["fold"] == [0] * out["folds"][0]["n_test_sequences"] + [1] * out["folds"][1]["n_test_sequences"]
    assert len(ps["n_windows"]) == len(ps["n_contacts"]) == n
    for m in ("argmax", "majority", "hmm", "bs2"):
        assert {"contact_distance", "contact_error", "false_contacts_per_100", "interval_f1"} <= set(ps[m])
        assert all(len(v) == n for v in ps[m].values())
    ex = out["examples"]
    assert len(ex) == 3
    for e in ex:
        assert len(e["contact_probability"]) == len(e["label"]) - 1
        assert all(len(e[k]) == len(e["label"]) for k in ("argmax", "majority", "hmm", "bs2"))
    assert set(out["ablation"]) == set(bs2.ABLATIONS)
    for name, a in out["ablation"].items():
        assert len(a["per_fold"]) == 2 and len(a["threshold"]) == 2, name
        thr = a["threshold"]
        assert all(t is None for t in thr) == (bs2.ABLATIONS[name]["read"] == "argmax"), name
    # the bad network (shallow) misplaces contacts by two windows: positive, so the removed part helps
    assert out["ablation"]["shallow"]["ablation_minus_full_contact_distance"]["lo"] > 0
    # the same sequences, in the same order, for the full model and every ablation (the pairing)
    assert out["ablation"]["one_stage"]["ablation_minus_full_contact_distance"]["diff"] == 0.0


def test_lane_without_ablations_has_no_ablation_key(monkeypatch):
    monkeypatch.setattr(bs2, "train_model", _fake_train)
    monkeypatch.setattr(bs2, "infer", _fake_infer)
    out = bs2.lane(_fake_folds(1), ablations=())
    assert "ablation" not in out and "per_sequence" in out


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
