"""L-9 and DL-010: the sequence record compares BS-2 with the smoothing and hidden Markov baselines on R-SEQ and S-SEQ by
contact error, contact distance, false contacts and interval F1, and its H2 verdicts (per lane and pooled) follow the
rule recorded in the SDD."""
import json
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parents[2] / "data" / "derived" / "ladder" / "sequence.json"
REC = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else None
METRICS = {"contact_error", "contact_distance", "false_contacts_per_100", "interval_f1"}


def _verdict(h2):
    ok = all(h2[f"{b}_minus_bs2_contact_distance"]["lo"] > 0 and h2[f"bs2_minus_{b}_interval_f1"]["hi"] >= 0
             for b in ("hmm", "majority"))
    return "supported" if ok else "refuted"


@pytest.mark.skipif(REC is None, reason="data/derived/ladder/sequence.json is written when BL-007's BS-2 runs end")
def test_bs2_against_the_baselines():
    assert REC["schema"] == "corelog.sequence/v1"
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import interval_ok, schema
    jsonschema.validate(REC, schema("sequence.schema.json"))
    assert {"DCID-512-7", "DCID-512-35", "S-SEQ"} <= set(REC["variants"])
    for name, lane in REC["variants"].items():
        assert len(lane["folds"]) == 5, name
        for method in ("argmax", "majority", "hmm", "bs2"):
            assert METRICS <= set(lane["mean"][method]), (name, method)
            for f in lane["folds"]:
                assert METRICS <= set(f[method]), (name, method, f["fold"])
        for key, t in lane["h2"].items():
            if isinstance(t, dict):
                # not containment of the point estimate: a percentile interval of a skewed statistic need not hold it
                assert interval_ok(t), (name, key)
        assert lane["h2"]["verdict"] == _verdict(lane["h2"]), name
    pooled = REC["h2"]
    assert pooled["n_sequences"] == sum(f["n_test_sequences"] for lane in REC["variants"].values()
                                        for f in lane["folds"])
    assert pooled["verdict"] == _verdict(pooled)


@pytest.mark.skipif(REC is None, reason="data/derived/ladder/sequence.json is written when BL-007's BS-2 runs end")
def test_baselines_recorded():
    """L-9: the crop classifier with majority smoothing and with the hidden Markov model, on every sequence set and
    fold, with the window and stickiness each fold chose on its validation sequences."""
    for name, lane in REC["variants"].items():
        for f in lane["folds"]:
            assert {"majority_width", "hmm_stay"} <= set(f["chosen"]), (name, f["fold"])
            for method in ("argmax", "majority", "hmm"):
                assert {"contact_distance", "interval_f1"} <= set(f[method]), (name, method)


# ---------------------------------------------------------------------------------- the 1.1.0 fields (2026-12-18)

def _planted_record(monkeypatch):
    from pipeline.ladder import bs2

    from .test_planted import _fake_folds, _fake_infer, _fake_train
    monkeypatch.setattr(bs2, "train_model", _fake_train)
    monkeypatch.setattr(bs2, "infer", _fake_infer)
    lane = bs2.lane(_fake_folds())
    lane.pop("_rows")
    return {"schema": "corelog.sequence/v1", "record_version": "1.2.0", "family": "resnet50", "arch": bs2.ARCH,
            "n_sequences_requested": bs2.N_SEQ, "selection_criterion": "contact_distance",
            "metrics": {k: "" for k in ("contact_error", "false_contacts_per_100", "contact_distance", "interval_f1")},
            "variants": {"DCID-512-7": lane}}


def test_a_planted_record_with_the_new_fields_validates_and_survives_json(monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import schema
    rec = _planted_record(monkeypatch)
    jsonschema.validate(json.loads(json.dumps(rec, allow_nan=False)), schema("sequence.schema.json"))


@pytest.mark.parametrize("missing", ["per_sequence", "examples"])
def test_a_lane_without_the_figure_fields_fails(monkeypatch, missing):
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import schema
    rec = _planted_record(monkeypatch)
    del rec["variants"]["DCID-512-7"][missing]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(rec, schema("sequence.schema.json"))


@pytest.mark.parametrize("missing", ["curves", "bs2_loss_curve"])
def test_a_fold_without_its_curves_fails(monkeypatch, missing):
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import schema
    rec = _planted_record(monkeypatch)
    del rec["variants"]["DCID-512-7"]["folds"][0][missing]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(rec, schema("sequence.schema.json"))


def test_the_ablation_key_is_optional_and_a_record_of_1_0_0_still_validates(monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import schema
    rec = _planted_record(monkeypatch)
    lane = rec["variants"]["DCID-512-7"]
    del lane["ablation"]
    jsonschema.validate(rec, schema("sequence.schema.json"))
    # a record written before 1.1.0 carries no record_version and none of the new fields
    old = json.loads(json.dumps(rec))
    for k in ("record_version",):
        del old[k]
    for k in ("per_sequence", "examples"):
        del old["variants"]["DCID-512-7"][k]
    for f in old["variants"]["DCID-512-7"]["folds"]:
        del f["curves"], f["bs2_loss_curve"]
    jsonschema.validate(old, schema("sequence.schema.json"))


def test_a_malformed_ablation_fails(monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    from ._records import schema
    rec = _planted_record(monkeypatch)
    del rec["variants"]["DCID-512-7"]["ablation"]["shallow"]["ablation_minus_full_contact_distance"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(rec, schema("sequence.schema.json"))
