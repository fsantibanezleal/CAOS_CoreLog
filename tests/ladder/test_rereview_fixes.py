"""The re-review of 2026-12-18 (wip/corelog/rereview-ladder-fixes-2026-12-18.md): one test per new defect (N1 to N10)
and per surviving mutation of its section D4, each built so that the defect or the mutation fails it."""
import copy
import json
import os
import types

import numpy as np
import pytest

from pipeline.ladder import bs1, bs2, record, sseq
from pipeline.ladder import metrics as M
from pipeline.ladder import train as T

from . import _planted_ladder as PL
from ._records import SCHEMAS, registry, schema

jsonschema = pytest.importorskip("jsonschema")
BASE = "https://github.com/fsantibanezleal/CAOS_CoreLog/docs/contracts/schemas/"


def _validate(rec, name="ladder.schema.json"):
    jsonschema.Draft202012Validator(schema(name), registry=registry()).validate(rec)


# ------------------------------------------------------------------------------------------------------ N1 and D3

def test_every_schema_has_an_absolute_id_and_keeps_its_contract_name():
    for p in sorted(SCHEMAS.glob("*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        assert s["$id"] == BASE + p.name, p.name
        name = s.get("properties", {}).get("schema", {}).get("const")
        if name:                       # the contract name lives in the `schema` const, not in the $id
            assert name.startswith("corelog.") and "/v" in name, p.name


@pytest.fixture(scope="module")
def _planted_once(tmp_path_factory):
    """`record.build` over the planted runs, once for the module (its bootstraps take seconds); tests copy it."""
    with pytest.MonkeyPatch.context() as mp:
        yield PL.plant(tmp_path_factory.mktemp("ladder"), mp)


@pytest.fixture()
def planted(_planted_once):
    return copy.deepcopy(_planted_once)


def test_a_planted_ladder_record_with_an_ood_block_validates(planted):
    assert "ood" in planted and planted["schema"] == "corelog.ladder/v1"
    _validate(planted)


def test_a_broken_ood_block_inside_the_ladder_record_fails(planted):
    bad = copy.deepcopy(planted)
    del bad["ood"]["families"]["non_core"]
    with pytest.raises(jsonschema.ValidationError):
        _validate(bad)
    bad = copy.deepcopy(planted)
    bad["ood"]["families"]["defect_sets"]["energy"]["auroc"] = 1.5
    with pytest.raises(jsonschema.ValidationError):
        _validate(bad)


def test_the_ladder_record_without_an_ood_block_still_validates(tmp_path, monkeypatch):
    rec = PL.plant(tmp_path, monkeypatch, with_ood=False)
    assert "ood" not in rec
    _validate(rec)


def test_the_comparisons_schema_describes_what_the_record_writes(planted):
    comps = planted["comparisons"][PL.VARIANT]
    assert set(comps) == {"clean", "light", "defect"}
    assert comps["clean"]["best"] == "resnet50"                       # the field BS-1 reads for H1b
    assert {b for b in comps["clean"]["baselines"]} == set(record.BASELINES)
    for cond in ("clean", "light", "defect"):
        for pair in comps[cond]["against"] + [p for v in comps[cond]["baselines"].values() for p in v]:
            assert {"method", "first", "second", "accuracy", "macro_f1"} <= set(pair)


@pytest.mark.parametrize("path", [("best",), ("reading",), ("against",), ("baselines",),
                                  ("against", 0, "accuracy"), ("against", 0, "macro_f1", "lo"),
                                  ("baselines", "svm_rbf", 0, "second")])
def test_a_comparison_missing_a_field_fails(planted, path):
    bad = copy.deepcopy(planted)
    node = bad["comparisons"][PL.VARIANT]["clean"]
    for k in path[:-1]:
        node = node[k]
    del node[path[-1]]
    with pytest.raises(jsonschema.ValidationError):
        _validate(bad)


def test_a_ladder_record_without_comparisons_or_with_a_wrong_condition_fails(planted):
    bad = copy.deepcopy(planted)
    del bad["comparisons"]
    with pytest.raises(jsonschema.ValidationError):
        _validate(bad)
    bad = copy.deepcopy(planted)
    bad["comparisons"][PL.VARIANT]["sunny"] = bad["comparisons"][PL.VARIANT]["clean"]
    with pytest.raises(jsonschema.ValidationError):
        _validate(bad)


def test_the_planted_ladder_best_is_what_bs1_reads(planted, tmp_path, monkeypatch):
    p = tmp_path / "results.json"
    p.write_text(json.dumps(planted))
    monkeypatch.setattr(bs1, "LADDER_RESULTS", p)
    assert bs1.VARIANT == PL.VARIANT and bs1.ladder_best_method(None) == "resnet50"


# ----------------------------------------------------------------------------------------------------------------- N3

class _Interrupt(RuntimeError):
    pass


def _fail_on(monkeypatch, module, *names):
    """`os.replace` that raises when the destination is one of `names` (the step after which a render is cut off)."""
    real = os.replace

    def replace(src, dst, *a, **k):
        if os.path.basename(str(dst)) in names:
            raise _Interrupt(dst)
        return real(src, dst, *a, **k)
    monkeypatch.setattr(module.os, "replace", replace)
    return real


class _Done:
    """A rendering job that has finished well: bs1's writes nothing (the memory map already holds the zeros)."""

    def __init__(self, cmd, **kw):
        self.cmd = cmd

    def wait(self, timeout=None):
        return 0


class _Failed(_Done):
    def wait(self, timeout=None):
        return 1


@pytest.fixture()
def bs1_world(tmp_path, monkeypatch):
    train_d = tmp_path / "train"
    monkeypatch.setattr(bs1, "dirs", lambda: (train_d, tmp_path / "data", tmp_path / "w"))
    monkeypatch.setattr(bs1, "PER_CLASS", 2)
    monkeypatch.setattr(bs1, "SIZE", 8)
    monkeypatch.setattr(bs1.subprocess, "Popen", _Done)
    return types.SimpleNamespace(train=train_d, classes=sorted(bs1.FAMILIES)[:3])


def _key(bs1_world):
    p = bs1_world.train / "analogues-uncal.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def test_a_bs1_render_writes_its_key_last_and_a_second_call_reuses_it(bs1_world, monkeypatch):
    x, y = bs1.render("uncal", 0, bs1_world.classes, 2)
    assert x.shape == (6, 8, 8, 3) and len(y) == 6 and _key(bs1_world)["kind"] == "uncal"
    assert not list(bs1_world.train.glob("*.tmp"))
    monkeypatch.setattr(bs1.subprocess, "Popen", _Failed)           # a second render would fail: it is not started
    bs1.render("uncal", 3, bs1_world.classes, 2)


@pytest.mark.parametrize("cut", ["a job fails", "the data file cannot be put in place", "the key cannot be put in place"])
def test_an_interrupted_bs1_render_leaves_no_new_key_over_old_data(bs1_world, monkeypatch, cut):
    bs1.render("uncal", 0, bs1_world.classes, 2)
    old_key = _key(bs1_world)
    old_data = (bs1_world.train / "analogues-uncal.u8").read_bytes()
    monkeypatch.setattr(bs1, "source_hash", lambda *p: "the generator changed")      # a new plan: a re-render starts
    real_replace = os.replace
    if cut == "a job fails":
        monkeypatch.setattr(bs1.subprocess, "Popen", _Failed)
        exc = RuntimeError
    else:
        _fail_on(monkeypatch, bs1, "analogues-uncal.u8" if "data" in cut else "analogues-uncal.json")
        exc = _Interrupt
    with pytest.raises(exc):
        bs1.render("uncal", 0, bs1_world.classes, 2)
    key = _key(bs1_world)
    assert key == old_key and "the generator changed" not in json.dumps(key)       # never the new key over old data
    if cut != "the key cannot be put in place":
        assert (bs1_world.train / "analogues-uncal.u8").read_bytes() == old_data
    # the next call finds a key that does not match the plan and renders again, to completion
    monkeypatch.setattr(bs1.os, "replace", real_replace)
    monkeypatch.setattr(bs1.subprocess, "Popen", _Done)
    bs1.render("uncal", 0, bs1_world.classes, 2)
    assert _key(bs1_world)["generator_sha256"] == "the generator changed"


def test_an_interrupted_first_bs1_render_leaves_no_key(bs1_world, monkeypatch):
    _fail_on(monkeypatch, bs1, "analogues-uncal.u8")
    with pytest.raises(_Interrupt):
        bs1.render("uncal", 0, bs1_world.classes, 2)
    assert _key(bs1_world) is None


class _HoleJob(_Done):
    """gen_holes.mjs: writes a part of the truth next to the strips file it was given."""

    def __init__(self, cmd, **kw):
        super().__init__(cmd)
        plan, tmp, start = cmd[-4], cmd[-3], cmd[-2]
        hole = json.loads(open(plan, encoding="utf-8").read())["holes"][int(start)]["id"]
        open(f"{tmp}.truth-{start}.json", "w", encoding="utf-8").write(json.dumps({hole: [[{"x0": 0, "x1": 1}]]}))


@pytest.fixture()
def sseq_world(tmp_path, monkeypatch):
    monkeypatch.setattr(T, "roots", lambda: (tmp_path / "train", tmp_path / "out", tmp_path / "w"))
    one = {"width": sseq.WIDTH, "height": sseq.HEIGHT,
           "holes": [{"id": "h0", "suite": "s", "quality": "q", "seed": 1, "trays": 1, "channels": 1, "fold": 0}]}
    monkeypatch.setattr(sseq, "plan", lambda: copy.deepcopy(one))
    monkeypatch.setattr(sseq.subprocess, "Popen", _HoleJob)
    return tmp_path / "train" / "sseq"


@pytest.mark.parametrize("cut", ["strips.u8", "truth.json", "plan.json"])
def test_an_interrupted_sseq_render_leaves_no_new_plan_over_old_strips(sseq_world, monkeypatch, cut):
    sseq.render(1)
    old_plan = (sseq_world / "plan.json").read_text(encoding="utf-8")
    assert all((sseq_world / f).exists() for f in ("strips.u8", "truth.json", "plan.json"))
    real_hash = sseq.T.source_hash
    monkeypatch.setattr(sseq.T, "source_hash", lambda *p: "a new generator" if len(p) > 1 else real_hash(*p))
    real_replace = _fail_on(monkeypatch, sseq, cut)
    with pytest.raises(_Interrupt):
        sseq.render(1)
    assert (sseq_world / "plan.json").read_text(encoding="utf-8") == old_plan      # the key is still the old one
    assert "a new generator" not in (sseq_world / "plan.json").read_text(encoding="utf-8")
    monkeypatch.setattr(sseq.os, "replace", real_replace)
    sseq.render(1)                                                                # the next call renders to the end
    assert "a new generator" in (sseq_world / "plan.json").read_text(encoding="utf-8")


def test_the_sseq_render_is_reused_when_nothing_changed(sseq_world, monkeypatch):
    sseq.render(1)
    monkeypatch.setattr(sseq.subprocess, "Popen", _Failed)
    strips, truth, p = sseq.render(1)
    assert strips.shape[0] == 1 and "h0" in truth and p["holes"][0]["id"] == "h0"
    assert not list(sseq_world.glob("*.tmp"))


# --------------------------------------------------------------------------------------------- H1a (analyse) and H1b

def _right(rng, n, p):
    return rng.random(n) < p


@pytest.fixture()
def bs1_outputs(tmp_path, monkeypatch):
    """A planted BS-1 outputs folder: `put(arm, k, fold, seed, clean_right)`, three classes, 300 test images per fold."""
    data_d = tmp_path / "data"
    data_d.mkdir()
    n = 300
    y = np.arange(n) % 3
    monkeypatch.setattr(bs1, "dirs", lambda: (tmp_path / "train", data_d, tmp_path / "w"))
    monkeypatch.setattr(T, "roots", lambda: (tmp_path / "train", tmp_path / "out", tmp_path / "w"))
    monkeypatch.setattr(bs1, "load_cache", lambda training, v: (None, [f"m{i}" for i in range(n)]))
    monkeypatch.setattr(bs1.S, "layout", lambda members, v: types.SimpleNamespace(label=y, classes=["a", "b", "c"]))
    monkeypatch.setattr(bs1, "RECORD", tmp_path / "bs1.json")
    monkeypatch.setattr(bs1, "LADDER_RESULTS", tmp_path / "no-results.json")
    eye = np.eye(3)

    def put(arm, k, fold, seed, right):
        pred = np.where(right, y, (y + 1) % 3)
        np.savez(data_d / f"{arm}__k{k}__block-{fold}__s{seed}.npz", test_idx=np.arange(n), clean=eye[pred],
                 light=eye[pred], defect=eye[pred[:30]], defect_y=y[:30], defect_idx=np.arange(30))
    return types.SimpleNamespace(put=put, n=n)


def _plant_gain(world, ks_with_gain, folds=(0, 1), p_base=0.7, gain=0.04):
    """imagenet is right on a random 70 percent; cal_coral on the same images plus 4 percent more (corrected ones) at the
    label counts in `ks_with_gain`, and exactly the same elsewhere: the gain is small and the two arms are correlated."""
    for fold in folds:
        rng = np.random.default_rng(fold)
        base = _right(rng, world.n, p_base)
        fix = np.zeros(world.n, dtype=bool)
        wrong = np.flatnonzero(~base)
        fix[rng.choice(wrong, int(gain * world.n), replace=False)] = True
        for k in bs1.LABELS:
            if k == 0:
                continue
            world.put("imagenet", k, fold, 0, base)
            world.put("cal_coral", k, fold, 0, base | fix if k in ks_with_gain else base)


def test_h1a_is_supported_by_a_small_paired_gain_that_an_unpaired_test_would_miss(bs1_outputs):
    _plant_gain(bs1_outputs, ks_with_gain=(10, 100))
    rec = bs1.analyse([0, 1], [0], None)
    t = rec["macro_f1_gain_over_imagenet"]["cal_coral"]
    assert t["10"]["lo"] > 0 and t["100"]["lo"] > 0 and t["1000"]["lo"] == 0 == t["1000"]["hi"]
    assert rec["h1a"]["verdict"] == "supported" and rec["h1a"]["label_counts_with_a_gain"] == [10, 100]


def test_h1a_is_judged_at_10_and_100_only(bs1_outputs):
    _plant_gain(bs1_outputs, ks_with_gain=(1000, "all"))                 # a clear gain, but only where H1a does not look
    rec = bs1.analyse([0, 1], [0], None)
    t = rec["macro_f1_gain_over_imagenet"]["cal_coral"]
    assert t["1000"]["lo"] > 0 and t["all"]["lo"] > 0
    assert rec["h1a"]["verdict"] == "refuted" and rec["h1a"]["label_counts_with_a_gain"] == []


def test_h1a_refuted_when_there_is_no_gain_at_all(bs1_outputs):
    _plant_gain(bs1_outputs, ks_with_gain=())
    rec = bs1.analyse([0, 1], [0], None)
    assert rec["h1a"]["verdict"] == "refuted"
    assert all(v["diff"] == 0 for v in rec["macro_f1_gain_over_imagenet"]["cal_coral"].values())


def test_the_ablation_contrasts_include_k_equal_zero(bs1_outputs):
    # an arm that is right after pretraining alone (k = 0) against one that is not: the contrast must exist at k = 0
    for fold in (0, 1):
        for arm, p in (("cal_coral", 0.9), ("uncal_coral", 0.5), ("cal", 0.7), ("uncal", 0.4)):
            for j, k in enumerate(bs1.LABELS):
                bs1_outputs.put(arm, k, fold, 0, _right(np.random.default_rng(10 * fold + j), 300, p))
    rec = bs1.analyse([0, 1], [0], None)
    assert set(rec["ablation"]) == {f"{a}_minus_{b}" for a, b in bs1.ABLATION}
    for name, rows in rec["ablation"].items():
        assert set(rows) == {str(k) for k in bs1.LABELS}, name           # k = 0 included
    assert rec["ablation"]["cal_coral_minus_uncal_coral"]["0"]["lo"] > 0


def test_the_k0_contrast_is_in_the_schema_and_the_gain_table_still_leaves_it_out(bs1_outputs):
    for fold in (0, 1):
        for arm in ("imagenet", "cal_coral", "cal", "uncal_coral", "uncal"):
            for k in bs1.LABELS:
                if not (arm == "imagenet" and k == 0):
                    bs1_outputs.put(arm, k, fold, 0, _right(np.random.default_rng(fold), 300, 0.6))
    rec = bs1.analyse([0, 1], [0], None)
    assert "0" not in rec["macro_f1_gain_over_imagenet"]["cal_coral"]       # no ImageNet run at k = 0: no gain over it
    jsonschema.Draft202012Validator(schema("bs1.schema.json"), registry=registry()).validate(json.loads(json.dumps(rec)))


def test_h1b_pairs_the_clean_and_lit_images_so_a_small_drop_is_seen(tmp_path, monkeypatch):
    """The ladder method is better than BS-1 on a third of the images, clean and lit alike, and loses 4 percent of the
    images under R-LIGHT (BS-1 loses none). With one resample for the clean and the lit copies of the same images the
    third cancels and the 4 percent is seen; with an independent resample of the lit copies its sampling noise (about
    three times as wide) hides it."""
    from .test_planted import _h1b_files
    rng = np.random.default_rng(7)
    n, nd = 400, 100
    bs = _right(rng, n, 0.55)
    ahead = ~bs & (rng.random(n) < 0.67)                  # the images the ladder method gets right and BS-1 does not
    ladder = bs | ahead
    lit_ladder = ladder.copy()
    lit_ladder[rng.choice(np.flatnonzero(ladder), 16, replace=False)] = False
    d_yes, d_no = np.ones(nd, dtype=bool), np.zeros(nd, dtype=bool)
    lay, load = _h1b_files(tmp_path, monkeypatch, bs_clean=bs, bs_light=bs, lad_clean=ladder, lad_light=lit_ladder,
                           bs_def=d_yes, lad_def_test=d_no, folds=(0,))
    out = bs1.h1b("lad", [0], lay, load, tmp_path, tmp_path, n=1000)
    assert out["light"]["ladder_drop_minus_bs1_drop"] == pytest.approx(0.04)
    assert out["light"]["lo"] > 0.01 and out["light"]["verdict"] == "supported"
    assert out["light"]["hi"] - out["light"]["lo"] < 0.05                  # an independent resample is more than 0.1 wide
    assert out["verdict"] == "supported"


def test_h1b_refuses_two_methods_scored_on_different_test_images(tmp_path, monkeypatch):
    from .test_planted import _h1b_setup
    lay, load = _h1b_setup(tmp_path, monkeypatch, False, False)
    p = tmp_path / f"{T.run_name('lad', bs1.VARIANT, 'block-1', 0)}.npz"
    z = dict(np.load(p))
    z["test_idx"] = z["test_idx"][::-1].copy()
    np.savez(p, **z)
    with pytest.raises(SystemExit, match="different test images"):
        bs1.h1b("lad", [0, 1], lay, load, tmp_path, tmp_path, n=100)


@pytest.mark.parametrize("n_train_side, bs_defect_idx", [(100, np.arange(100, 200)),          # equal sides, the train side
                                                         (140, np.arange(100, 200)),          # unequal sides, train side
                                                         (140, np.arange(0, 100)[::-1].copy())])   # right side, wrong order
def test_h1b_refuses_a_defect_side_that_is_not_the_published_test_side(tmp_path, monkeypatch, n_train_side,
                                                                      bs_defect_idx):
    from .test_planted import _h1b_files
    n, nd = 200, 100
    yes, d_yes = np.ones(n, dtype=bool), np.ones(nd, dtype=bool)
    lay, load = _h1b_files(tmp_path, monkeypatch, yes, yes, yes, yes, d_yes, d_yes, n_train_side=n_train_side,
                           defect_idx=bs_defect_idx)
    with pytest.raises(SystemExit, match="defect"):
        bs1.h1b("lad", [0, 1], lay, load, tmp_path, tmp_path, n=100)


def test_h1b_scores_the_ladder_on_the_published_test_side_of_the_defect_set(tmp_path, monkeypatch):
    from .test_planted import _h1b_setup
    # the ladder is right on the test side and wrong on the training side: its defect drop is zero, BS-1's is zero
    lay, load = _h1b_setup(tmp_path, monkeypatch, True, True, n_defect_train=100)
    out = bs1.h1b("lad", [0, 1], lay, load, tmp_path, tmp_path, n=200)
    assert out["defect"]["ladder_drop_minus_bs1_drop"] == pytest.approx(0.0) and out["defect"]["verdict"] == "refuted"
    lay, load = _h1b_setup(tmp_path, monkeypatch, True, False, n_defect_train=100)    # wrong on test, right on train
    out = bs1.h1b("lad", [0, 1], lay, load, tmp_path, tmp_path, n=200)
    assert out["defect"]["ladder_drop_minus_bs1_drop"] == pytest.approx(1.0) and out["defect"]["verdict"] == "supported"


# ----------------------------------------------------------------------------------------------------------------- N9

def test_the_interval_gate_accepts_an_interval_that_does_not_contain_its_point_estimate():
    from ._records import interval_ok
    skewed = {"diff": 0.9, "lo": 0.1, "hi": 0.4, "resamples": 2000}       # a percentile interval of a skewed statistic
    assert interval_ok(skewed)
    assert not interval_ok({"diff": 0.2, "lo": 0.5, "hi": 0.1, "resamples": 2000})        # reversed
    assert not interval_ok({"diff": 0.2, "lo": 0.1, "hi": 0.5})                            # no resample count recorded
    assert not interval_ok({"diff": 0.2, "lo": 0.1, "hi": 0.5, "resamples": 10})          # too few resamples


# --------------------------------------------------------------------------------------- N10 and the paired ladder rows

def _fold(y, pred, idx=None):
    return (y, pred, np.arange(len(y)) if idx is None else idx)


def test_a_ladder_pair_refuses_two_methods_scored_on_different_test_images():
    y = np.array([0, 1] * 30)
    a = [_fold(y, y)] * 5
    b = [_fold(y, 1 - y)] * 5
    assert record._pair("a", "b", {"a": a, "b": b}, "clean", 2, "a")["accuracy"]["diff"] == pytest.approx(1.0)
    moved = [*b[:4], _fold(y, 1 - y, np.arange(len(y))[::-1].copy())]          # fold 4 of b is another order of images
    with pytest.raises(ValueError, match="different images in fold 4"):
        record._pair("a", "b", {"a": a, "b": moved}, "clean", 2, "a")
    other = [*b[:2], _fold(y[:20], (1 - y)[:20], np.arange(20)), *b[3:]]
    with pytest.raises(ValueError, match="fold 2"):
        record._pair("a", "b", {"a": a, "b": other}, "light", 2, "a")


def test_the_defect_set_must_have_a_score_for_every_defect_image(tmp_path):
    z = dict(test_idx=np.arange(4), test_logits=np.eye(2)[[0, 1, 0, 1]], light_logits=np.eye(2)[[0, 1, 0, 1]],
             defect_logits=np.eye(2)[[0, 1, 1]])
    for f in range(5):
        np.savez(tmp_path / f"m__V__block-{f}__s0.npz", **z)
    labels = {"V": {"label": np.array([0, 1, 0, 1]), "defect_y": np.array([0, 1, 0, 1])}}
    with pytest.raises(ValueError, match="defect scores"):
        record._predictions("m", "V", "defect", tmp_path, labels)
    parts = record._predictions("m", "V", "clean", tmp_path, labels)
    assert len(parts) == 5 and parts[0][2].tolist() == [0, 1, 2, 3]


def test_the_shared_defect_set_counts_each_image_once_in_both_statistics():
    # five folds that score the same 120 images with the same mixed outcome: the interval is the one of 120 images
    rng = np.random.default_rng(4)
    y = rng.integers(0, 3, 120)
    a = np.where(rng.random(120) < 0.7, y, (y + 1) % 3)
    b = np.where(rng.random(120) < 0.5, y, (y + 2) % 3)
    one = record._pair("a", "b", {"a": [_fold(y, a)], "b": [_fold(y, b)]}, "defect", 3, "a")
    five = record._pair("a", "b", {"a": [_fold(y, a)] * 5, "b": [_fold(y, b)] * 5}, "defect", 3, "a")
    for stat in ("accuracy", "macro_f1"):
        assert five[stat] == one[stat], stat
        assert one[stat]["hi"] - one[stat]["lo"] > 0.05                      # a real width, not a collapsed interval
    # the clean side pools the folds, each fold a different set of images: five copies is five times the images
    pooled = record._pair("a", "b", {"a": [_fold(y, a)] * 5, "b": [_fold(y, b)] * 5}, "clean", 3, "a")
    assert (pooled["accuracy"]["hi"] - pooled["accuracy"]["lo"]) < 0.7 * (one["accuracy"]["hi"] - one["accuracy"]["lo"])


def test_the_shared_f1_bootstrap_uses_every_fold_and_resamples_the_images_once():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 3, 90)
    folds = []
    for f in range(5):                                   # same images, a different prediction pair per fold
        folds.append((y, np.where(rng.random(90) < 0.4 + 0.1 * f, y, (y + 1) % 3),
                      np.where(rng.random(90) < 0.7 - 0.1 * f, y, (y + 2) % 3)))

    def f1(t, p):
        return M.macro_f1(M.confusion(t, p, 3))
    want = np.mean([f1(t, a) - f1(t, b) for t, a, b in folds])
    r = M.paired_f1_bootstrap(folds, 3, shared=True, n=300)
    assert r["diff"] == pytest.approx(want, abs=1e-6)                        # the mean over all five folds, not fold 0's
    single = M.paired_f1_bootstrap(folds[:1], 3, shared=True, n=300)
    assert r["diff"] != pytest.approx(single["diff"], abs=1e-3)


# -------------------------------------------------------------------------------------------------------------- H2, lane

def _h2_rows(dist, err, f1=None, n=60):
    """Per-sequence rows of the four methods with their own contact distance, contact error and interval F1 means, and
    a shared jitter, so every contrast is paired."""
    jit = np.random.default_rng(0).normal(0, 0.1, n)
    f1 = f1 or {}
    row = lambda m, j: {"contact_distance": dist[m] + j, "contact_error": err[m] + j, "false_contacts_per_100": 0.0,  # noqa: E731
                        "interval_f1": f1.get(m, 0.8), "accuracy": 0.9}
    return {m: [row(m, j) for j in jit] for m in ("argmax", "majority", "hmm", "bs2")}


def test_h2_is_decided_by_the_two_sided_distance_and_not_by_the_one_sided_error():
    # BS-2 places its contacts better by the distance but worse by the one-sided error (it adds no spurious contacts)
    good = {"bs2": 1.0, "hmm": 3.0, "majority": 3.5, "argmax": 9.0}
    err_worse = {"bs2": 5.0, "hmm": 2.0, "majority": 2.5, "argmax": 0.0}
    assert bs2.h2_test(_h2_rows(good, err_worse))["verdict"] == "supported"
    # and the reverse: the error favours BS-2, the distance does not
    assert bs2.h2_test(_h2_rows(err_worse, good))["verdict"] == "refuted"
    assert bs2.CRITERION == "contact_distance"


def test_h2_needs_both_baselines_to_lose():
    f1 = {"bs2": 0.8, "hmm": 0.7, "majority": 0.7}
    beats_hmm_loses_to_majority = {"bs2": 2.0, "hmm": 4.0, "majority": 1.0, "argmax": 9.0}
    beats_majority_loses_to_hmm = {"bs2": 2.0, "hmm": 1.0, "majority": 4.0, "argmax": 9.0}
    beats_both = {"bs2": 2.0, "hmm": 4.0, "majority": 4.0, "argmax": 9.0}
    same = dict(beats_both)
    assert bs2.h2_test(_h2_rows(beats_hmm_loses_to_majority, same, f1))["verdict"] == "refuted"
    assert bs2.h2_test(_h2_rows(beats_majority_loses_to_hmm, same, f1))["verdict"] == "refuted"
    assert bs2.h2_test(_h2_rows(beats_both, same, f1))["verdict"] == "supported"


def test_h2_interval_f1_must_not_fall_below_either_baseline():
    d = {"bs2": 1.0, "hmm": 3.0, "majority": 3.0, "argmax": 9.0}
    assert bs2.h2_test(_h2_rows(d, d, {"bs2": 0.4, "hmm": 0.8, "majority": 0.3}))["verdict"] == "refuted"
    assert bs2.h2_test(_h2_rows(d, d, {"bs2": 0.4, "hmm": 0.3, "majority": 0.8}))["verdict"] == "refuted"


def test_the_lane_chooses_the_window_and_stickiness_that_minimise_the_validation_distance(monkeypatch):
    from pipeline.ladder import sequences as Q

    from .test_planted import _fake_folds, _fake_infer, _fake_train
    monkeypatch.setattr(bs2, "train_model", _fake_train)
    monkeypatch.setattr(bs2, "infer", _fake_infer)
    out = bs2.lane(_fake_folds(2), ablations=())
    for (fold, n_c, feats, soft, prior, seqs, _), f in zip(_fake_folds(2), out["folds"]):
        val = seqs["val"]

        def dist(paths):
            return float(np.mean([Q.score(q, p)["contact_distance"] for q, p in zip(val, paths)]))
        widths = {w: dist([Q.majority(soft(q).argmax(1), w, n_c) for q in val]) for w in bs2.WIDTHS}
        stays = {s: dist([Q.viterbi(soft(q), prior, s) for q in val]) for s in bs2.STAY}
        assert max(widths.values()) > min(widths.values()) and max(stays.values()) > min(stays.values())
        assert f["chosen"]["majority_width"] == min(widths, key=widths.get)
        assert f["chosen"]["hmm_stay"] == min(stays, key=stays.get)
        assert f["chosen"]["majority_width"] != 1               # the unsmoothed path flickers: the distance sees it
        assert {str(k): round(v, 4) for k, v in widths.items()} == f["curves"]["majority_width"]


def _fake_lane(folds, ablations=()):
    return {"folds": [], "_rows": _h2_rows({"bs2": 1.0, "hmm": 3.0, "majority": 3.5, "argmax": 9.0},
                                           {"bs2": 1.0, "hmm": 3.0, "majority": 3.5, "argmax": 9.0}),
            "h2": {"verdict": "x"}}


@pytest.fixture()
def run_world(tmp_path, monkeypatch):
    monkeypatch.setattr(bs2, "OUT", tmp_path / "sequence.json")
    monkeypatch.setattr(T, "roots", lambda: (tmp_path, tmp_path, tmp_path))
    monkeypatch.setattr(bs2, "lane", _fake_lane)
    return tmp_path / "sequence.json"


def test_the_pooled_h2_is_written_only_from_one_run_over_all_three_lanes(run_world):
    assert "h2" not in bs2.run("resnet50", ("R-SEQ",), ())
    assert "h2" not in bs2.run("resnet50", ("S-SEQ",), ())
    assert "h2" not in json.loads(run_world.read_text(encoding="utf-8"))
    full = bs2.run("resnet50", ("R-SEQ", "S-SEQ"), ())
    assert full["h2"]["n_sequences"] == 3 * 60 and full["h2"]["lanes"] == [*T.VARIANTS, "S-SEQ"]
    assert full["h2"]["verdict"] == "supported"
    assert "_rows" not in json.dumps(full) and "h2" in json.loads(run_world.read_text(encoding="utf-8"))
    # a later run of one lane leaves the others' rows out of reach: the pooled verdict goes
    assert "h2" not in bs2.run("resnet50", ("S-SEQ",), ())
    assert "h2" not in json.loads(run_world.read_text(encoding="utf-8"))


def test_a_record_of_another_family_or_version_is_not_mixed_in(run_world):
    bs2.run("resnet50", ("R-SEQ",), ())
    other = bs2.run("convnext_tiny", ("S-SEQ",), ())
    assert set(other["variants"]) == {"S-SEQ"} and other["family"] == "convnext_tiny"
    assert other["record_version"] == bs2.RECORD_VERSION == "1.2.0"


def test_the_pooled_h2_states_that_the_two_dcid_lanes_share_photographs(run_world):
    scope = bs2.run("resnet50", ("R-SEQ", "S-SEQ"), ())["h2"]["scope"]
    assert "DCID-512-7 and DCID-512-35 share" in scope and "not over independent sequences" in scope
    assert "per-lane verdicts are the primary" in scope


# ------------------------------------------------------------------------- selection and re-runs (train, classical)

@pytest.fixture()
def tr_world(tmp_path, monkeypatch):
    man_d, sel_d, out_d, w_d = (tmp_path / d for d in ("runs", "selection", "out", "w"))
    for d in (man_d, sel_d, out_d, w_d):
        d.mkdir()
    monkeypatch.setattr(T, "MANIFESTS", man_d)
    monkeypatch.setattr(T, "SELECTION", sel_d)
    monkeypatch.setattr(T, "LR_GRID", {"default": (1e-4, 3e-4, 1e-3), "lora": (1e-3,)})
    from pipeline.ladder import models
    monkeypatch.setattr(models, "FAMILIES", {"fam": types.SimpleNamespace(lora=False)})
    monkeypatch.setattr(T, "roots", lambda: (tmp_path / "train", out_d, w_d))
    monkeypatch.setattr(T, "Data", lambda training, variant: None)
    trained = []

    def fake_run(family, data, split, seed, lr, null, epochs, batch, outputs, weights, name, extra=None):
        trained.append(name)
        put(name, lr=lr, **(extra or {}))
    monkeypatch.setattr(T, "run", fake_run)

    def put(name, lr, **fields):
        (man_d / f"{name}.json").write_text(json.dumps({"run": name, "hyperparameters": {"lr": lr, "epochs": 5},
                                                        **fields}))
        np.savez(out_d / f"{name}.npz", val_idx=np.arange(4))
    return types.SimpleNamespace(man=man_d, out=out_d, w=w_d, trained=trained, put=put)


def _manifest(w, name):
    return json.loads((w.man / f"{name}.json").read_text(encoding="utf-8"))


def test_a_cell_that_is_itself_a_copy_is_not_adopted_as_a_selection_run(tr_world, monkeypatch):
    cell = T.run_name("fam", "V", "block-0", 0)
    tr_world.put(cell, lr=3e-4, reused_from="fam__V__block-0__s0__lr0.0003")     # the cell is a copy of a grid run
    monkeypatch.setattr(T, "val_macro_f1", lambda o, name, data: 0.5)
    T.select_cell("fam", None, "V", "block-0", 5, 8, tr_world.out, tr_world.w)
    assert sorted(tr_world.trained) == sorted(T.run_name("fam", "V", "block-0", 0, lr=lr) for lr in (1e-4, 3e-4, 1e-3))
    assert "adopted_from" not in _manifest(tr_world, T.run_name("fam", "V", "block-0", 0, lr=3e-4))


def test_a_cell_trained_for_another_number_of_epochs_is_not_adopted(tr_world, monkeypatch):
    cell = T.run_name("fam", "V", "block-0", 0)
    tr_world.put(cell, lr=3e-4)
    m = _manifest(tr_world, cell)
    m["hyperparameters"]["epochs"] = 9
    (tr_world.man / f"{cell}.json").write_text(json.dumps(m))
    monkeypatch.setattr(T, "val_macro_f1", lambda o, name, data: 0.5)
    T.select_cell("fam", None, "V", "block-0", 5, 8, tr_world.out, tr_world.w)
    assert len(tr_world.trained) == 3


def test_runs_retrain_what_was_trained_at_another_rate_and_keep_what_matches(tr_world, monkeypatch):
    name = lambda seed, null=False, lr=None: T.run_name("fam", "V", "block-0", seed, null, lr=lr)   # noqa: E731
    chosen = 3e-4
    monkeypatch.setattr(T, "select_cell", lambda *a, **k: chosen)
    tr_world.put(name(0, lr=chosen), lr=chosen, selection_run=True)          # the chosen rate's selection run
    tr_world.put(name(0), lr=1e-3)                                           # the cell, from an earlier choice
    tr_world.put(name(1), lr=1e-3)                                           # a seed at the old rate: stale
    tr_world.put(name(2), lr=chosen)                                         # a seed at the chosen rate: kept
    tr_world.put(name(0, True), lr=1e-3)                                     # the null at the old rate: stale
    T.runs("fam", ["V"], ["block-0"], [0, 1, 2], nulls=True)
    assert sorted(tr_world.trained) == sorted([name(1), name(0, True)])      # seed 2 was not trained again
    assert _manifest(tr_world, name(1))["hyperparameters"]["lr"] == chosen
    assert _manifest(tr_world, name(0, True))["hyperparameters"]["lr"] == chosen
    cell = _manifest(tr_world, name(0))
    assert cell["hyperparameters"]["lr"] == pytest.approx(chosen) and cell["reused_from"] == name(0, lr=chosen)
    assert cell["selection_run"] is False


@pytest.fixture()
def cl_world(tmp_path, monkeypatch):
    from pipeline.ladder import classical
    man_d, out_d = tmp_path / "runs", tmp_path / "out"
    man_d.mkdir()
    out_d.mkdir()
    monkeypatch.setattr(T, "MANIFESTS", man_d)
    monkeypatch.setattr(T, "SPLITS", ("block-0",))
    monkeypatch.setattr(classical, "dirs", lambda: (tmp_path, out_d, tmp_path / "f"))
    monkeypatch.setattr(classical, "Variant", lambda *a: types.SimpleNamespace(
        lay=types.SimpleNamespace(label=np.arange(4) % 2, classes=["a", "b"]), feats={}, noise_n=0, noise_excluded=0))
    monkeypatch.setattr(classical, "GRID", {**classical.GRID, "random_forest": [{"n": 1}, {"n": 2}]})
    trained = []

    def put(name, params, **fields):
        (man_d / f"{name}.json").write_text(json.dumps({"run": name, "hyperparameters": params, **fields}))
        np.savez(out_d / f"{name}.npz", val_idx=np.arange(4), val_logits=np.eye(2)[[0, 1, 0, 1]])

    def fake_one_run(method, variant, split, seed, params, null, lay, feats, noise_n, noise_excluded, outputs, name,
                     extra=None):
        trained.append(name)
        put(name, params, **(extra or {}))
    monkeypatch.setattr(classical, "one_run", fake_one_run)
    return types.SimpleNamespace(classical=classical, man=man_d, out=out_d, trained=trained, put=put)


def test_a_classical_cell_that_is_itself_a_copy_is_not_adopted_as_a_selection_run(cl_world):
    cell = T.run_name("random_forest", "V", "block-0", 0)
    cl_world.put(cell, {"n": 1}, reused_from=f"{cell}__grid0")
    entry = cl_world.classical.select_cell("random_forest", cl_world.classical.Variant(), "V", "block-0", cl_world.out)
    assert sorted(cl_world.trained) == [f"{cell}__grid0", f"{cell}__grid1"] and entry["grid_run"] in (0, 1)


def test_classical_runs_refit_what_was_fitted_with_other_parameters_and_keep_what_matches(cl_world, monkeypatch):
    c = cl_world.classical
    name = lambda seed, null=False: T.run_name("random_forest", "V", "block-0", seed, null)   # noqa: E731
    chosen = {"n": 2}
    monkeypatch.setattr(c, "select_cell", lambda *a, **k: {"params": chosen, "grid_run": 1})
    cl_world.put(f"{name(0)}__grid1", chosen, selection_run=True)
    cl_world.put(name(0), {"n": 1})                                          # the cell from an earlier choice: stale
    cl_world.put(name(1), {"n": 1})                                          # a seed with the old parameters: stale
    cl_world.put(name(2), chosen)                                            # a seed with the chosen ones: kept
    cl_world.put(name(0, True), {"n": 1})                                    # the null: stale
    c.runs("random_forest", ["V"])
    assert sorted(cl_world.trained) == sorted([name(1), name(0, True)])
    assert json.loads((cl_world.man / f"{name(1)}.json").read_text())["hyperparameters"] == chosen
    cell = json.loads((cl_world.man / f"{name(0)}.json").read_text())
    assert cell["hyperparameters"] == chosen and cell["reused_from"] == f"{name(0)}__grid1"
