"""DL-005 to DL-009 and DL-012: the ladder record holds every method of the SDD on every fold, seed, variant and
condition, with every metric; the published results are labelled and outside the statistics; the out-of-distribution
families are measured; BS-1's hypotheses carry their test; the synthetic sequence lane has the real lane's shape."""
import json
from pathlib import Path

import pytest

from ._records import EXPECTED, SCHEMAS, SPLITS, VARIANTS, record, schema

REC = record()
needs_results = pytest.mark.skipif(REC is None,
                                   reason="data/derived/ladder/results.json is written when BL-006's runs end")
LADDER = Path(__file__).resolve().parents[2] / "data" / "derived" / "ladder"


def _load(name):
    p = LADDER / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _by_method():
    return {m["method"]: m for m in REC["methods"]}


@needs_results
def test_every_method_has_every_fold():
    have = _by_method()
    missing = []
    for method, (lid, seeds) in EXPECTED.items():
        m = have.get(method)
        if m is None:
            missing.append(f"{method}: no runs")
            continue
        assert m["ladder_id"] == lid
        cells = {(r["variant"], r["split"], r["seed"]) for r in m["runs"]}
        for v in VARIANTS:
            for s in SPLITS:
                for seed in seeds:
                    if (v, s, seed) not in cells:
                        missing.append(f"{method} {v} {s} seed {seed}")
    assert not missing, "missing runs: " + "; ".join(missing[:20])


@needs_results
def test_every_run_has_every_metric():
    jsonschema = pytest.importorskip("jsonschema")
    from referencing import Registry, Resource
    reg = Registry().with_resources([(n.name, Resource.from_contents(schema(n.name))) for n in SCHEMAS.glob("*.json")])
    jsonschema.Draft202012Validator(schema("ladder.schema.json"), registry=reg).validate(REC)
    for m in REC["methods"]:
        for r in m["runs"]:
            for c in ("clean", "light", "defect"):
                k = len(r[c]["per_class_recall"])
                assert len(r[c]["confusion"]) == k and sum(map(sum, r[c]["confusion"])) == r[c]["n"]
            assert "null_accuracy" in r, f"{r['run']} has no label-permutation null"


@needs_results
def test_published_reference_is_labelled():
    pub = REC["published_reference"]
    assert pub["in_statistics"] is False
    assert "8:2" in pub["split"] and "32" in pub["resolution"]
    names = {m["method_name"] for m in REC["methods"]}
    assert not names & {row["model"] for row in pub["rows"]}, "a published row was mixed into the ladder's methods"


@needs_results
def test_ood_families_are_all_measured():
    ood = REC.get("ood")
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(ood, schema("ood.schema.json"))
    assert ood, "L-8 (the out-of-distribution scores) is not in the record yet"
    for family in ("held_out_lithologies", "defect_sets", "non_core"):
        assert family in ood["families"], f"the {family} family is not measured"
        for score in ("mahalanobis", "energy", "knn"):
            row = ood["families"][family][score]
            for k in ("auroc", "aupr", "fpr_at_95_tpr"):
                assert 0.0 <= row[k] <= 1.0


BS1 = _load("bs1.json")


@pytest.mark.skipif(BS1 is None, reason="data/derived/ladder/bs1.json is written when BL-007's BS-1 runs end")
def test_bs1_hypotheses_have_their_test():
    """DL-009: H1a per label count by paired bootstrap against the ImageNet baseline, every ablation with the same
    test, H1b against the best ladder method; a verdict that follows its own rule."""
    from pipeline.ladder import bs1
    assert BS1["schema"] == "corelog.bs1/v1"
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(BS1, schema("bs1.schema.json"))
    for arm in bs1.ARMS:
        assert set(BS1["curve"][arm]) == {str(k) for k in bs1.LABELS}, arm
    for arm in bs1.ARMS[1:]:
        for k in bs1.LABELS:
            if k == 0:
                continue
            t = BS1["macro_f1_gain_over_imagenet"][arm][str(k)]
            assert t["lo"] <= t["diff"] <= t["hi"] and t["resamples"] >= 1000, (arm, k)
    gains = [k for k in (10, 100) if BS1["macro_f1_gain_over_imagenet"]["cal_coral"][str(k)]["lo"] > 0]
    assert BS1["h1a"]["verdict"] == ("supported" if gains else "refuted")
    assert BS1["h1a"]["label_counts_with_a_gain"] == gains
    # the ablation: each part of BS-1 credited by its own contrast, at every label count
    assert set(BS1["ablation"]) == {f"{a}_minus_{b}" for a, b in bs1.ABLATION}
    for name, rows in BS1["ablation"].items():
        assert set(rows) == {str(k) for k in bs1.LABELS if k != 0}, name
    # H1b: against the ladder record's best method, both conditions, an overall verdict that needs both
    best = REC["comparisons"]["DCID-512-7"]["clean"]["best"] if REC else None
    h1b = BS1["h1b"]
    if best:
        assert h1b["ladder_method"] == best
    for cond in ("light", "defect"):
        h = h1b[cond]
        assert h["lo"] <= h["ladder_drop_minus_bs1_drop"] <= h["hi"]
        assert h["verdict"] == ("supported" if h["lo"] > 0 else "refuted")
    both = all(h1b[c]["verdict"] == "supported" for c in ("light", "defect"))
    assert h1b["verdict"] == ("supported" if both else "refuted")


SEQ = _load("sequence.json")


@pytest.mark.skipif(SEQ is None or "S-SEQ" not in SEQ.get("variants", {}),
                    reason="data/derived/ladder/sequence.json is written when BL-007's BS-2 runs end")
def test_synthetic_lane_has_the_same_shape():
    """DL-012: S-SEQ carries the keys of every real lane, and its test holes one by one, each hole tested once."""
    from pipeline.ladder import sseq
    syn = SEQ["variants"]["S-SEQ"]
    for variant in ("DCID-512-7", "DCID-512-35"):
        real = SEQ["variants"][variant]
        assert set(real) == set(syn)
        assert set(real["h2"]) == set(syn["h2"])
        assert set(real["mean"]) == set(syn["mean"])
        for fr, fs in zip(real["folds"], syn["folds"]):
            assert set(fr) <= set(fs)
    holes = [h["hole"] for f in syn["folds"] for h in f["holes"]]
    assert len(holes) == len(set(holes)) == len(sseq.SUITES) * sseq.HOLES_PER_SUITE
    for f in syn["folds"]:
        assert len(f["holes"]) == f["n_test_sequences"]
        for h in f["holes"]:
            assert {"majority", "hmm", "bs2"} <= set(h)
