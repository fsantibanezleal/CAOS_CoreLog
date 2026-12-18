"""Every BS-1 run has a manifest (contract corelog.bs1-run/v1): `run_fold` writes it right after the run's .npz, and
`bs1 manifests` completes the runs that have an .npz and no manifest (the runs made before the manifest existed)."""
import hashlib
import json

import numpy as np
import pytest

from pipeline.ladder import bs1
from pipeline.ladder import split as S

from ._records import schema

SOFTWARE = {"python": "3.12.0", "torch": "2.6.0", "torchvision": "0.21.0", "timm": "1.0.0", "numpy": "2.0.0",
            "cuda": "12.4", "gpu": "planted"}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """Two folds' worth of planted BS-1 outputs under tmp_path, the data and manifest folders redirected to it."""
    train_d, data_d, weights_d, man_d = (tmp_path / d for d in ("train", "data", "weights", "man"))
    for d in (data_d, weights_d):
        d.mkdir()
    label = np.repeat(np.arange(3), 60)
    role = np.tile(np.r_[np.full(40, S.TRAIN), np.full(20, S.TEST)], 3)
    monkeypatch.setattr(bs1, "dirs", lambda: (train_d, data_d, weights_d))
    monkeypatch.setattr(bs1, "MANIFESTS", man_d)
    monkeypatch.setattr(bs1, "fold_labels", lambda fold: (role, label))
    monkeypatch.setattr(bs1, "chosen_lr", lambda fold: 1e-3)
    monkeypatch.setattr(bs1.T, "software", lambda: dict(SOFTWARE))
    return types_ns(data=data_d, weights=weights_d, man=man_d, role=role, label=label)


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def _npz(w, name, steps=300, pretrain=""):
    np.savez(w.data / f"{name}.npz", test_idx=np.flatnonzero(w.role == S.TEST), steps=steps, seconds=12.5,
             pretrain=pretrain)
    return w.data / f"{name}.npz"


def _planted(**over):
    m = {"schema": "corelog.bs1-run/v1", "run": "cal_coral__k10__block-0__s1", "arm": "cal_coral", "k": 10, "fold": 0,
         "seed": 1, "family": "mobilenetv3_large", "variant": "DCID-512-7", "lr": 0.001,
         "pretrain": {"weights": "pretrain-cal_coral-0-s1.pt", "weights_sha256": "a" * 64, "pretrain_seed": 1},
         "labelled_sha256": "b" * 64, "steps": 300, "wall_seconds": 12.5, "peak_gpu_mb": 2048.5,
         "software": dict(SOFTWARE), "outputs": "<data root>/corelog/bs1/cal_coral__k10__block-0__s1.npz",
         "outputs_sha256": "c" * 64, "written_at_run_time": True}
    return {**m, **over}


def test_a_planted_manifest_validates():
    jsonschema = pytest.importorskip("jsonschema")
    sch = schema("bs1-run.schema.json")
    jsonschema.validate(_planted(), sch)
    jsonschema.validate(_planted(arm="imagenet", k="all", pretrain=None, run="imagenet__kall__block-4__s2", fold=4,
                                 seed=2, peak_gpu_mb=None, written_at_run_time=False), sch)
    jsonschema.validate(_planted(arm="cal", k=0, labelled_sha256=None, run="cal__k0__block-0__s1", steps=0), sch)


@pytest.mark.parametrize("field", ["run", "arm", "k", "fold", "seed", "lr", "pretrain", "labelled_sha256", "steps",
                                   "wall_seconds", "peak_gpu_mb", "software", "outputs", "outputs_sha256",
                                   "written_at_run_time"])
def test_a_manifest_without_a_field_is_refused(field):
    jsonschema = pytest.importorskip("jsonschema")
    m = _planted()
    del m[field]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(m, schema("bs1-run.schema.json"))


@pytest.mark.parametrize("over", [{"run": "cal_coral__k10__block-9__s1"}, {"arm": "mystery"}, {"k": 7}, {"k": "most"},
                                  {"outputs_sha256": "short"}, {"written_at_run_time": "yes"},
                                  {"pretrain": {"weights": "w.pt"}}])
def test_a_malformed_manifest_is_refused(over):
    jsonschema = pytest.importorskip("jsonschema")
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(_planted(**over), schema("bs1-run.schema.json"))


def test_a_run_time_manifest_needs_its_npz_first_and_hashes_it(world):
    jsonschema = pytest.importorskip("jsonschema")
    name = "imagenet__k10__block-0__s0"
    idx = bs1.labelled(world.role, world.label, 10, 0)
    with pytest.raises(FileNotFoundError):                     # the manifest is written after the .npz, never before
        bs1.run_manifest(name, "imagenet", 10, 0, 0, 1e-3, 300, 9.0, 1500.0, idx, None)
    p = _npz(world, name)
    man = bs1.run_manifest(name, "imagenet", 10, 0, 0, 1e-3, 300, 9.0, 1500.0, idx, None)
    jsonschema.validate(man, schema("bs1-run.schema.json"))
    assert man["written_at_run_time"] is True and man["peak_gpu_mb"] == 1500.0 and man["pretrain"] is None
    assert man["outputs_sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert man["labelled_sha256"] == hashlib.sha256(np.sort(idx).astype(np.int64).tobytes()).hexdigest()
    assert man["outputs"] == f"<data root>/corelog/bs1/{name}.npz"
    bs1.write_manifest(man)
    assert json.loads((world.man / f"{name}.json").read_text(encoding="utf-8")) == man


def test_the_backfill_writes_a_valid_manifest_for_an_npz_without_one_and_a_second_call_writes_none(world):
    jsonschema = pytest.importorskip("jsonschema")
    sch = schema("bs1-run.schema.json")
    (world.weights / "pretrain-cal_coral-1-s2.pt").write_bytes(b"weights")
    _npz(world, "imagenet__k10__block-0__s1")
    _npz(world, "cal_coral__kall__block-1__s2", steps=800, pretrain="pretrain-cal_coral-1-s2.pt")
    _npz(world, "cal_coral__k0__block-1__s2", steps=0, pretrain="pretrain-cal_coral-1-s2.pt")
    assert bs1.backfill() == 3
    files = sorted(world.man.glob("*.json"))
    assert len(files) == 3
    by = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in files}
    for m in by.values():
        jsonschema.validate(m, sch)
        assert m["written_at_run_time"] is False and m["peak_gpu_mb"] is None and m["lr"] == 1e-3
        assert m["outputs_sha256"] == hashlib.sha256((world.data / f"{m['run']}.npz").read_bytes()).hexdigest()
    a = by["imagenet__k10__block-0__s1"]
    assert (a["arm"], a["k"], a["fold"], a["seed"], a["pretrain"], a["steps"]) == ("imagenet", 10, 0, 1, None, 300)
    assert a["labelled_sha256"] == hashlib.sha256(
        np.sort(bs1.labelled(world.role, world.label, 10, 1)).astype(np.int64).tobytes()).hexdigest()
    b = by["cal_coral__kall__block-1__s2"]
    assert b["k"] == "all" and b["pretrain"] == {"weights": "pretrain-cal_coral-1-s2.pt", "pretrain_seed": 102,
                                                 "weights_sha256": hashlib.sha256(b"weights").hexdigest()}
    assert by["cal_coral__k0__block-1__s2"]["labelled_sha256"] is None
    assert bs1.backfill() == 0                                  # a run that has a manifest is skipped
    assert sorted(world.man.glob("*.json")) == files


def test_the_backfill_leaves_a_manifest_that_already_exists_untouched(world):
    _npz(world, "imagenet__k10__block-0__s0")
    world.man.mkdir()
    (world.man / "imagenet__k10__block-0__s0.json").write_text('{"kept": true}', encoding="utf-8")
    assert bs1.backfill() == 0
    assert json.loads((world.man / "imagenet__k10__block-0__s0.json").read_text(encoding="utf-8")) == {"kept": True}


def test_the_backfill_names_a_pretraining_it_cannot_find(world):
    _npz(world, "cal__k10__block-0__s0", pretrain="pretrain-cal-0-s0.pt")
    with pytest.raises(SystemExit, match="pretrain-cal-0-s0.pt"):
        bs1.backfill()
    assert not list(world.man.glob("*.json")) if world.man.exists() else True
