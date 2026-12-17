"""The DCID study's pure parts (BL-004, issue #70): archive names, the perceptual hash, Hamming distances, grouping
and the grouped split. The feature pass itself needs the archive and torch; it is exercised by the study run."""
from __future__ import annotations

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
