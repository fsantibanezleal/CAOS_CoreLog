"""DL-004: every run used every training image of its split, and its manifest says so, per class."""
import numpy as np
import pytest

from pipeline.ladder import split as S

from ._records import manifests, record, schema

jsonschema = pytest.importorskip("jsonschema")
MANS = manifests(include_selection=True, include_ood=True)
pytestmark = pytest.mark.skipif(not MANS, reason="no run manifest committed yet (BL-006 runs on the workstation GPU)")
_LAY = {}


def _layout(variant):
    if variant not in _LAY:
        _LAY[variant] = S.layout(S.members_from_splits(variant), variant)
    return _LAY[variant]


def test_manifest_matches_the_split_and_the_record():
    sch = schema("train-manifest.schema.json")
    sha = S.splits_sha256()
    rec = record()
    recorded = set()
    if rec:
        for m in rec["methods"]:
            for r in m["runs"]:
                recorded.add(r["run"])
                recorded.add(r.get("null_run"))
    for man in MANS:
        jsonschema.validate(man, sch)
        assert man["splits_sha256"] == sha, f"{man['run']} was trained on another split file"
        lay = _layout(man["variant"])
        assert man["classes"] == lay.classes
        role = S.roles(lay, man["split"])
        held = man.get("held_out_classes", [])
        for side, code in (("train", S.TRAIN), ("validation", S.VAL), ("test", S.TEST)):
            used = role == code
            if side == "train" and held:
                used &= ~np.isin(lay.label, held)
            want = np.bincount(lay.label[used], minlength=len(lay.classes)).tolist()
            assert man["counts_per_class"][side] == want, f"{man['run']}: {side} counts differ from the split"
        assert man["excluded"] == {"guard": int((role == S.GUARD).sum()),
                                   "validation_guard": int((role == S.VAL_GUARD).sum())}
        if rec and not man.get("selection_run") and not held:
            assert man["run"] in recorded, f"{man['run']} has a manifest but is not in the record"
