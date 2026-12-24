"""BS-1 feature gap (`bs1 gap`, contract key `feature_gap` of corelog.bs1/v1): the statistics against closed forms, the
gap file's reuse and staleness on fakes (no GPU), and `analyse` with and without gap files."""
import json
import types

import numpy as np
import pytest

from pipeline.ladder import bs1, bs1_gap
from pipeline.ladder import split as S

from ._records import schema

CLASSES = ["a", "b", "c"]


# ------------------------------------------------------------------------------------------------ statistics

def test_diagonal_gaussians_match_the_closed_forms():
    rng = np.random.default_rng(0)
    d, n = 4, 60000
    ma, mb = np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.5, 1.0, 1.0, 3.5])
    va, vb = np.array([1.0, 2.0, 0.5, 4.0]), np.array([1.5, 1.0, 0.5, 2.0])
    g = ma + rng.standard_normal((n, d)) * np.sqrt(va)
    r = mb + rng.standard_normal((n, d)) * np.sqrt(vb)
    s = bs1_gap.gaussian_stats(g, r)
    assert s["bures"] == pytest.approx(((np.sqrt(va) - np.sqrt(vb)) ** 2).sum(), rel=0.02)
    assert s["mean_gap"] == pytest.approx(((ma - mb) ** 2).sum(), rel=0.02)
    assert s["w2"] == pytest.approx(s["mean_gap"] + s["bures"])
    assert s["coral"] == pytest.approx(((np.cov(g, rowvar=False) - np.cov(r, rowvar=False)) ** 2).sum() / (4 * d * d))


def test_bures_is_zero_for_identical_sets_and_symmetric():
    rng = np.random.default_rng(1)
    g, r = rng.standard_normal((500, 5)), rng.standard_normal((400, 5)) * 1.7
    assert bs1_gap.gaussian_stats(g, g)["bures"] < 1e-9
    assert bs1_gap.gaussian_stats(g, g)["mean_gap"] == 0.0
    ab, ba = bs1_gap.gaussian_stats(g, r)["bures"], bs1_gap.gaussian_stats(r, g)["bures"]
    assert ab == pytest.approx(ba, rel=1e-9) and ab > 0


def test_bures_is_non_negative_and_positive_for_different_covariances():
    rng = np.random.default_rng(2)
    for _ in range(20):
        g, r = rng.standard_normal((50, 6)), rng.standard_normal((50, 6)) * rng.uniform(0.5, 2)
        assert bs1_gap.gaussian_stats(g, r)["bures"] >= 0.0
    a, b = np.diag([1.0, 2.0]), np.diag([1.0, 3.0])
    assert bs1_gap.bures_squared(a, b) == pytest.approx((np.sqrt(2) - np.sqrt(3)) ** 2)
    assert bs1_gap.bures_squared(a, a) < 1e-12


def test_the_bound_holds_on_random_spd_pairs():
    rng = np.random.default_rng(3)
    for _ in range(50):
        d = int(rng.integers(2, 8))
        a, b = rng.standard_normal((d, d + 3)), rng.standard_normal((d, d + 3))
        sa, sb = a @ a.T / (d + 3) + 0.1 * np.eye(d), b @ b.T / (d + 3) + 0.1 * np.eye(d)
        lam = min(np.linalg.eigvalsh(sa)[0], np.linalg.eigvalsh(sb)[0])
        assert lam > 0
        assert bs1_gap.bures_squared(sa, sb) <= ((sa - sb) ** 2).sum() / (4 * lam) + 1e-12
    s = bs1_gap.gaussian_stats(rng.standard_normal((300, 4)), rng.standard_normal((300, 4)) * 1.5)
    assert s["bound"] is not None and s["bound_holds"] is True


def test_a_singular_covariance_gives_no_bound_and_a_finite_bures():
    rng = np.random.default_rng(4)
    s = bs1_gap.gaussian_stats(rng.standard_normal((5, 20)), rng.standard_normal((6, 20)))    # d > n
    assert s["bound"] is None and s["bound_holds"] is None
    assert np.isfinite(s["bures"]) and s["bures"] >= 0
    assert s["effective_rank_gen"] <= 4 + 1e-9 and s["effective_rank_real"] <= 5 + 1e-9


def test_a_class_with_one_sample_has_null_statistics():
    rng = np.random.default_rng(5)
    fg, fr = rng.standard_normal((9, 3)), rng.standard_normal((9, 3))
    yg, yr = np.repeat([0, 1, 2], 3), np.array([0, 0, 0, 1, 1, 1, 2, 1, 1])
    st = bs1_gap.set_stats(fg, yg, fr, yr, CLASSES)
    assert st["per_class"]["c"] is None and st["per_class"]["a"] is not None
    assert st["pooled"] is not None
    assert bs1_gap.gaussian_stats(fg[:1], fr) is None


# ------------------------------------------------------------------------------------------------ the gap file

D = 6


@pytest.fixture()
def world(tmp_path, monkeypatch):
    data_d, weights_d, train_d = (tmp_path / n for n in ("data", "weights", "train"))
    for d in (data_d, weights_d, train_d):
        d.mkdir()
    rng = np.random.default_rng(0)
    n = 90
    label = np.repeat(np.arange(3), n // 3)
    role = np.tile(np.r_[np.full(20, S.TRAIN), np.full(10, S.TEST)], 3)
    x_real = rng.integers(0, 256, (n, 4, 4, 3), dtype=np.uint8)
    calls = []

    def render(kind, fold, classes, procs):
        r = np.random.default_rng(7 if kind == "cal" else 8)
        y = np.repeat(np.arange(3), 40)
        return r.integers(0, 256, (len(y), 4, 4, 3), dtype=np.uint8), y

    def build_net(weights, n_classes):
        calls.append(None if weights is None else weights.name)
        return None if weights is None else weights.name

    def features(net, x, batch=128):
        k = 1.0 + (0 if net is None else 0.1 * len(net))
        return x.reshape(len(x), -1)[:, :D].astype(np.float64) * k

    monkeypatch.setattr(bs1, "dirs", lambda: (train_d, data_d, weights_d))
    monkeypatch.setattr(bs1, "render", render)
    monkeypatch.setattr(bs1_gap, "real_source", lambda fold: (x_real, role, label, list(CLASSES)))
    monkeypatch.setattr(bs1_gap, "build_net", build_net)
    monkeypatch.setattr(bs1_gap, "features", features)
    return types.SimpleNamespace(data=data_d, weights=weights_d, calls=calls)


def _weights(w, arm, fold, seed, payload=b"w"):
    (w.weights / f"pretrain-{arm}-{fold}-s{seed}.pt").write_bytes(payload)


def test_measure_writes_a_file_and_marks_a_missing_arm_absent(world):
    _weights(world, "cal", 0, 0)
    _weights(world, "uncal", 0, 0)
    rec = bs1_gap.measure(0, 0, procs=1)
    assert (world.data / "gap-0-s0.json").exists()
    assert not list(world.data.glob("*.tmp"))
    assert rec["arms"]["cal_coral"] == {"absent": True} and rec["arms"]["uncal_coral"] == {"absent": True}
    assert rec["arms"]["imagenet"]["weights_sha256"] is None
    assert rec["arms"]["cal"]["weights"] == "pretrain-cal-0-s0.pt" and len(rec["arms"]["cal"]["weights_sha256"]) == 64
    assert set(rec["arms"]["cal"]["sets"]) == {"cal", "uncal"}
    assert rec["arms"]["cal"]["feature_dim"] == D
    assert set(rec["arms"]["cal"]["sets"]["cal"]["per_class"]) == set(CLASSES)
    # the real sample is one for every arm
    shas = {a["real_sample_sha256"] for a in rec["arms"].values() if not a.get("absent")}
    assert len(shas) == 1
    assert rec["n_real"] == {c: 20 for c in CLASSES} and rec["n_gen"]["cal"] == {c: 40 for c in CLASSES}


def test_the_sample_is_capped_per_class(world, monkeypatch):
    monkeypatch.setattr(bs1_gap, "SAMPLE_PER_CLASS", 15)
    rec = bs1_gap.measure(0, 0, procs=1)
    assert rec["n_real"] == {c: 15 for c in CLASSES} and rec["n_gen"]["uncal"] == {c: 15 for c in CLASSES}


def test_the_file_is_reused_while_the_weights_are_unchanged_and_redone_when_one_changes(world):
    for arm in ("cal", "uncal"):
        _weights(world, arm, 0, 0)
    first = bs1_gap.measure(0, 0, procs=1)
    n = len(world.calls)
    again = bs1_gap.measure(0, 0, procs=1)
    assert len(world.calls) == n and again == first
    _weights(world, "cal", 0, 0, payload=b"redone")
    third = bs1_gap.measure(0, 0, procs=1)
    assert len(world.calls) > n
    assert third["arms"]["cal"]["weights_sha256"] != first["arms"]["cal"]["weights_sha256"]
    # an arm that appears later makes the file stale too
    n = len(world.calls)
    _weights(world, "cal_coral", 0, 0)
    fourth = bs1_gap.measure(0, 0, procs=1)
    assert len(world.calls) > n and not fourth["arms"]["cal_coral"].get("absent")


def test_the_result_is_deterministic(world):
    _weights(world, "cal", 0, 0)
    a = bs1_gap.measure(0, 0, procs=1)
    (world.data / "gap-0-s0.json").unlink()
    assert bs1_gap.measure(0, 0, procs=1) == a


def test_the_sample_differs_between_seeds_but_not_between_arms(world, monkeypatch):
    monkeypatch.setattr(bs1_gap, "SAMPLE_PER_CLASS", 8)
    _weights(world, "cal", 0, 0)
    _weights(world, "cal", 0, 1)
    a, b = bs1_gap.measure(0, 0, procs=1), bs1_gap.measure(0, 1, procs=1)
    assert a["arms"]["imagenet"]["real_sample_sha256"] != b["arms"]["imagenet"]["real_sample_sha256"]
    assert a["arms"]["cal"]["real_sample_sha256"] == a["arms"]["imagenet"]["real_sample_sha256"]


# ------------------------------------------------------------------------------------------------ analyse

@pytest.fixture()
def analysing(world, tmp_path, monkeypatch):
    lay = types.SimpleNamespace(classes=CLASSES, label=np.repeat(np.arange(3), 30))
    monkeypatch.setattr(bs1.T, "roots", lambda: (tmp_path, tmp_path / "o" / "o" / "o", tmp_path / "m" / "m"))
    monkeypatch.setattr(bs1, "load_cache", lambda training, variant: (None, []))
    monkeypatch.setattr(bs1.S, "layout", lambda members, variant: lay)
    monkeypatch.setattr(bs1, "RECORD", tmp_path / "bs1.json")
    monkeypatch.setattr(bs1, "LADDER_RESULTS", tmp_path / "none.json")
    return world


def test_analyse_without_gap_files_writes_no_feature_gap(analysing):
    jsonschema = pytest.importorskip("jsonschema")
    rec = bs1.analyse([0], [0], None)
    assert "feature_gap" not in rec
    jsonschema.validate(rec, schema("bs1.schema.json"))


def test_analyse_with_gap_files_writes_a_valid_feature_gap(analysing):
    jsonschema = pytest.importorskip("jsonschema")
    for fold in (0, 1):
        for seed in (0, 1):
            for arm in ("cal", "uncal", "cal_coral"):
                _weights(analysing, arm, fold, seed)
            bs1_gap.measure(fold, seed, procs=1)
    rec = bs1.analyse([0, 1, 2], [0, 1], None)           # fold 2 has no file: left out and not claimed
    fg = rec["feature_gap"]
    jsonschema.validate(rec, schema("bs1.schema.json"))
    assert fg["folds"] == [0, 1] and fg["seeds"] == [0, 1] and fg["feature_dim"] == D
    assert set(fg["per_arm"]) == {"imagenet", "cal", "uncal", "cal_coral"}       # uncal_coral is absent everywhere
    cal_on_cal = fg["per_arm"]["cal"]["cal"]["pooled"]
    assert set(cal_on_cal) == {"w2", "mean_gap", "bures", "coral"} and cal_on_cal["w2"]["n"] == 4
    assert set(fg["per_arm"]["cal"]["cal"]["per_class"]) == set(CLASSES)
    c = fg["cal_closer_than_uncal"]["imagenet"]
    assert c["n"] == 12 and 0.0 <= c["share"] <= 1.0 and c["w2_diff"]["n"] == 12
    assert fg["bound_holds_share"] is None or 0.0 <= fg["bound_holds_share"] <= 1.0
    assert json.loads(bs1.RECORD.read_text(encoding="utf-8"))["feature_gap"]["folds"] == [0, 1]


def test_the_schema_refuses_a_malformed_feature_gap(analysing):
    jsonschema = pytest.importorskip("jsonschema")
    rec = bs1.analyse([0], [0], None)
    rec["feature_gap"] = {"per_arm": {}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(rec, schema("bs1.schema.json"))


def test_the_uncalibrated_ranges_are_numbers():
    """The record states the uncalibrated ranges as numbers: the Python text of the constant (`np.float64(...)`) is no contract."""
    jsonschema = pytest.importorskip("jsonschema")
    rule = schema("bs1.schema.json")["properties"]["uncal"]
    rec = json.loads(json.dumps(bs1.uncal_record()))
    jsonschema.validate(rec, rule)
    assert set(rec["ranges"]) == set(bs1.UNCAL_RANGES)
    assert rec["ranges"]["sharpness_log"] == pytest.approx([np.log(0.2), np.log(6.0)])
    assert rec["ranges"]["colour"] == 40 and rec["ranges"]["marks_p"] == 0.3
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**rec, "ranges": str(bs1.UNCAL_RANGES)}, rule)
