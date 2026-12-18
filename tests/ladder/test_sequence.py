"""L-9 and DL-010: the sequence record compares BS-2 with the smoothing and hidden Markov baselines on R-SEQ and S-SEQ by
contact error, false contacts and interval F1, and its H2 verdict follows the SDD's rule."""
import json
from pathlib import Path

import pytest

OUT = Path(__file__).resolve().parents[2] / "data" / "derived" / "ladder" / "sequence.json"
REC = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else None
METRICS = {"contact_error", "false_contacts_per_100", "interval_f1"}


@pytest.mark.skipif(REC is None, reason="data/derived/ladder/sequence.json is written when BL-007's BS-2 runs end")
def test_bs2_against_the_baselines():
    assert REC["schema"] == "corelog.sequence/v1"
    assert {"DCID-512-7", "DCID-512-35", "S-SEQ"} <= set(REC["variants"])
    for name, lane in REC["variants"].items():
        assert len(lane["folds"]) == 5, name
        for method in ("argmax", "majority", "hmm", "bs2"):
            assert METRICS <= set(lane["mean"][method]), (name, method)
            for f in lane["folds"]:
                assert METRICS <= set(f[method]), (name, method, f["fold"])
        h2 = lane["h2"]
        ce, f1 = h2["hmm_minus_bs2_contact_error"], h2["bs2_minus_hmm_interval_f1"]
        assert ce["lo"] <= ce["hi"] and f1["lo"] <= f1["hi"]
        assert h2["verdict"] == ("supported" if ce["lo"] > 0 and f1["hi"] >= 0 else "refuted"), name


@pytest.mark.skipif(REC is None, reason="data/derived/ladder/sequence.json is written when BL-007's BS-2 runs end")
def test_baselines_recorded():
    """L-9: the crop classifier with majority smoothing and with the hidden Markov model, on every sequence set and
    fold, with the window and stickiness each fold chose on its validation sequences."""
    for name, lane in REC["variants"].items():
        for f in lane["folds"]:
            assert {"majority_width", "hmm_stay"} <= set(f["chosen"]), (name, f["fold"])
            for method in ("argmax", "majority", "hmm"):
                assert {"contact_error", "interval_f1"} <= set(f[method]), (name, method)
