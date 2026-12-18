"""DL-005 to DL-008: the ladder record holds every method of the SDD on every fold, seed, variant and condition, with
every metric; the published results are labelled and outside the statistics; the out-of-distribution families are
measured."""
import pytest

from ._records import EXPECTED, SPLITS, VARIANTS, record, schema

REC = record()
pytestmark = pytest.mark.skipif(REC is None, reason="data/derived/ladder/results.json is written when BL-006's runs end")


def _by_method():
    return {m["method"]: m for m in REC["methods"]}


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


def test_every_run_has_every_metric():
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(REC, schema("ladder.schema.json"))
    for m in REC["methods"]:
        for r in m["runs"]:
            for c in ("clean", "light", "defect"):
                k = len(r[c]["per_class_recall"])
                assert len(r[c]["confusion"]) == k and sum(map(sum, r[c]["confusion"])) == r[c]["n"]
            assert "null_accuracy" in r, f"{r['run']} has no label-permutation null"


def test_published_reference_is_labelled():
    pub = REC["published_reference"]
    assert pub["in_statistics"] is False
    assert "8:2" in pub["split"] and "32" in pub["resolution"]
    names = {m["method_name"] for m in REC["methods"]}
    assert not names & {row["model"] for row in pub["rows"]}, "a published row was mixed into the ladder's methods"


def test_ood_families_are_all_measured():
    ood = REC.get("ood")
    assert ood, "L-8 (the out-of-distribution scores) is not in the record yet"
    for family in ("held_out_lithologies", "defect_sets", "non_core"):
        assert family in ood["families"], f"the {family} family is not measured"
        for score in ("mahalanobis", "energy", "knn"):
            row = ood["families"][family][score]
            for k in ("auroc", "aupr", "fpr_at_95_tpr"):
                assert 0.0 <= row[k] <= 1.0
