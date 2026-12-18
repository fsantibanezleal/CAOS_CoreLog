"""The split reader (pipeline/ladder/split.py) against the committed split: every image tested once, and no training
image within the guard of a test or a validation image, in every fold of both variants and in the published split."""
import numpy as np
import pytest

from pipeline.ladder import split as S

VARIANTS = ("DCID-512-7", "DCID-512-35")


@pytest.fixture(scope="module", params=VARIANTS)
def lay(request):
    return S.layout(S.members_from_splits(request.param), request.param)


def test_every_readable_image_is_tested_once_over_the_block_folds(lay):
    assert ((lay.block == S.TEST).sum(axis=0) == 1).all()


@pytest.mark.parametrize("split", [f"block-{f}" for f in range(5)] + ["published"])
def test_adversarial_no_training_image_is_within_the_guard_of_a_validation_or_test_image(lay, split):
    role = S.roles(lay, split)
    for c in range(len(lay.classes)):
        m = lay.label == c
        r, rank = role[m], lay.rank[m]
        assert (r == S.VAL).sum() > 0 and (r == S.TRAIN).sum() > 0
        assert S.min_rank_distance(rank, r == S.TRAIN, r == S.VAL) > lay.guard
        if split != "published":   # DCID's own sides interleave by construction: the reason for the block folds
            assert S.min_rank_distance(rank, r == S.TRAIN, r == S.TEST) > lay.guard


def test_the_published_split_tests_exactly_the_published_test_side(lay):
    role = S.roles(lay, "published")
    assert ((role == S.TEST) == (lay.side == 1)).all()


def test_a_planted_sequence_gets_a_guarded_validation_block():
    # 100 images: test block 40..59, the block split's guard 35..39 and 60..64, a near-duplicate guard at 80
    role = np.full(100, S.TRAIN, dtype=np.int8)
    role[40:60] = S.TEST
    role[35:40] = S.GUARD
    role[60:65] = S.GUARD
    role[80] = S.GUARD
    rank = np.random.default_rng(0).permutation(100)
    out = S.validation_block(role[rank], rank, 5, 0.1)   # image i has rank rank[i] and the planted role at it
    seq = out[np.argsort(rank)]
    val = np.flatnonzero(seq == S.VAL)
    train = np.flatnonzero(seq == S.TRAIN)
    assert len(val) == round(0.1 * 69)                    # 100 - 20 test - 11 guard = 69 training images
    assert np.abs(train[:, None] - val[None, :]).min() > 5
    assert (np.flatnonzero(seq == S.TEST) == np.arange(40, 60)).all()
