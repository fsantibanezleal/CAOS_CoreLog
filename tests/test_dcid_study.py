"""The DCID study's pure parts (BL-004, issue #70): archive names, the perceptual hash, Hamming distances, grouping
and the grouped split. The feature pass itself needs the archive and torch; it is exercised by the study run."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data-pipeline"))
from pipeline.science import dcid_study as ds  # noqa: E402


def test_parse_member_reads_variant_split_class_and_index():
    i = ds.parse_member("DCID/DCID-512-7/test/1.Red sandstone/1.Red sandstone_101.jpg")
    assert i == ds.ImageId("DCID-512-7", "test", "1.Red sandstone", 101)
    assert i.member == "DCID/DCID-512-7/test/1.Red sandstone/1.Red sandstone_101.jpg"
    assert ds.parse_member("DCID/build_dcid_dataset.py") is None
    assert ds.parse_member("DCID/DCID-512-7/test/1.Red sandstone/") is None
    assert ds.parse_member("DCID/DCID-512-7/test/1.Red sandstone/2.Light sandstone_3.jpg") is None  # class mismatch


def test_phash_is_stable_under_a_brightness_shift_and_separates_different_images():
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 255, (32, 32))
    b = rng.uniform(0, 255, (32, 32))
    ha, hb = ds.phash(a), ds.phash(b)
    assert ds.phash(a + 20.0) == ha
    d = ds.hamming_matrix(np.array([ha], dtype=np.uint64), np.array([hb], dtype=np.uint64))[0, 0]
    assert d > 16
    with pytest.raises(ValueError):
        ds.phash(np.zeros((16, 16)))


def test_hamming_matrix_equals_the_bit_count_of_the_xor():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2**63, 7, dtype=np.uint64)
    b = rng.integers(0, 2**63, 5, dtype=np.uint64)
    m = ds.hamming_matrix(a, b)
    assert m.shape == (7, 5)
    for i in range(7):
        for j in range(5):
            assert m[i, j] == bin(int(a[i]) ^ int(b[j])).count("1")


def test_connected_components_labels_each_component_by_its_smallest_member():
    lab = ds.connected_components(7, [(5, 1), (1, 3), (4, 6)])
    assert lab.tolist() == [0, 1, 2, 1, 4, 1, 4]


def test_adversarial_the_grouped_split_never_lets_a_group_cross_and_keeps_each_class_share():
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(3), 400)
    groups = np.concatenate([c * 1000 + rng.integers(0, 60, 400) for c in range(3)])  # 60 groups per class
    test = ds.grouped_split(labels, groups, 0.2, seed=7)
    assert ds.crossing_groups(groups, test) == []
    for c in range(3):
        share = test[labels == c].mean()
        assert 0.18 <= share <= 0.30
    assert np.array_equal(test, ds.grouped_split(labels, groups, 0.2, seed=7))  # deterministic


def test_adversarial_a_random_split_of_grouped_items_crosses_groups():
    """The check itself must see a leak: a split by item, ignoring groups, puts groups on both sides."""
    groups = np.repeat(np.arange(50), 10)
    test = np.random.default_rng(3).random(len(groups)) < 0.2
    assert len(ds.crossing_groups(groups, test)) > 10


def test_adversarial_a_damaged_image_is_left_out_and_named(tmp_path):
    names = [f"DCID/DCID-512-7/train/5.Granite/5.Granite_{k}.jpg" for k in (1, 2)]
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(names[0], b"first image bytes")
        z.writestr(names[1], b"second image bytes")
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"second image bytes", b"sEcond image bytes", 1))
    with zipfile.ZipFile(path) as z:
        good, damaged = ds.readable(z, ds.list_images(z, "DCID-512-7"))
    assert [i.member for i in good] == names[:1]
    assert [i.member for i in damaged] == names[1:]


def test_parse_member_reads_the_defect_sets_names_both_ways():
    for name in ("DCID/noise-512-7/train/7.Marble/7.Marble_noise_997.jpg",
                 "DCID/noise-512-35/test/19.Dolomite/19.Dolomite_3.jpg"):
        assert ds.parse_member(name).member == name


def test_merged_rank_interleaves_the_two_published_sides():
    idx = np.array([1, 2, 3, 4, 5, 6, 7, 8, 1, 2])
    is_test = np.array([False] * 8 + [True] * 2)
    rank = ds.merged_rank(idx, is_test)
    assert sorted(rank.tolist()) == list(range(10))
    assert (np.diff(rank[:8]) > 0).all() and rank[8] < rank[9]
    assert rank[8] in (2, 3) and rank[9] in (6, 7, 8)   # test 1 of 2 near training 2 to 3 of 8, test 2 near 6 to 7


def test_adversarial_no_training_image_is_within_the_guard_of_a_test_image():
    rank = np.random.default_rng(4).permutation(5000)
    role = ds.block_folds(rank, folds=5, blocks_per_fold=2, guard=200)
    assert ((role == 1).sum(axis=0) == 1).all()          # every image is tested exactly once
    for f in range(5):
        tr, te = np.sort(rank[role[f] == 0]), np.sort(rank[role[f] == 1])
        pos = np.searchsorted(te, tr)
        gap = np.minimum(np.abs(tr - te[np.clip(pos, 0, len(te) - 1)]), np.abs(tr - te[np.clip(pos - 1, 0, None)]))
        assert gap.min() > 200 - 1 and len(te) == 1000 and len(tr) >= 3200
    unguarded = ds.block_folds(rank, folds=5, blocks_per_fold=2, guard=0)
    assert (unguarded == 2).sum() == 0                     # without the guard the sides touch: the check above can fail


def test_adversarial_the_committed_split_tests_every_image_once_and_keeps_the_guard():
    root = Path(__file__).resolve().parents[1] / "data" / "derived" / "dcid" / "splits.json"
    doc = json.loads(root.read_text(encoding="utf-8"))
    assert doc["schema"] == "corelog.dcid-splits/v2" and set(doc["variants"]) == {"DCID-512-7", "DCID-512-35"}
    for name, classes, n_train, n_test in (("DCID-512-7", 7, 4000, 1000), ("DCID-512-35", 35, 800, 200)):
        v = doc["variants"][name]
        assert len(v["classes"]) == classes
        for sides in v["classes"].values():
            assert [len(x) for x in sides["train"]] == [n_train] * 5 and [len(x) for x in sides["test"]] == [n_test] * 5
            codes = np.array([list(a + b) for a, b in zip(sides["train"], sides["test"])])
            held = codes[0] != "-"
            idx = np.concatenate([np.arange(1, n_train + 1), np.arange(1, n_test + 1)])[held]
            rank = ds.merged_rank(idx, (np.arange(n_train + n_test) >= n_train)[held])
            codes = codes[:, held]
            assert ((codes == "E").sum(axis=0) == 1).all()
            for f in range(5):
                te = np.sort(rank[codes[f] == "E"])
                tr = rank[codes[f] == "T"]
                assert min(int(np.abs(te - r).min()) for r in tr) >= v["guard"]
