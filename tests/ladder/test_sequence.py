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
    from ._records import schema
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
                assert t["lo"] <= t["diff"] <= t["hi"], (name, key)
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
