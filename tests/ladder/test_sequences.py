"""The sequence lane (pipeline/ladder/sequences.py): R-SEQ is built as the SDD states, and the baselines and contact
metrics give known answers on planted sequences."""
import numpy as np
import pytest

from pipeline.ladder import sequences as Q
from pipeline.ladder import split as S


def test_contact_metrics_on_a_planted_sequence():
    truth = np.array([0] * 10 + [1] * 10 + [2] * 10)          # contacts at 10 and 20
    seq = Q.Sequence(np.arange(30), truth, np.array([10, 20]))
    exact = Q.score(seq, truth)
    assert exact == {"contact_error": 0.0, "contact_distance": 0.0, "false_contacts_per_100": 0.0, "interval_f1": 1.0,
                     "accuracy": 1.0}
    shifted = np.array([0] * 12 + [1] * 10 + [2] * 8)          # both contacts 2 late
    s = Q.score(seq, shifted)
    assert s["contact_error"] == 2.0 and s["false_contacts_per_100"] == 0.0 and s["interval_f1"] == 1.0
    assert s["contact_distance"] == 4.0                        # (2 + 2 + 2 + 2) / 2 true contacts
    noisy = truth.copy()
    noisy[5] = 2                                               # one stray crop: two false contacts, one extra interval
    s = Q.score(seq, noisy)
    assert s["false_contacts_per_100"] == pytest.approx(100 * 2 / 30, abs=1e-4)
    # the one-sided error does not see the stray contacts; the two-sided distance does: (0 + 0 + 5 + 4 + 0 + 0) / 2
    assert s["contact_error"] == 0.0 and s["contact_distance"] == pytest.approx(4.5)
    assert s["interval_f1"] == pytest.approx(2 * (3 / 5) * 1.0 / (3 / 5 + 1.0), abs=1e-4)


def test_contact_distance_edges():
    assert Q.contact_distance(np.array([], dtype=int), np.array([], dtype=int), 60) == 0.0
    assert Q.contact_distance(np.array([30]), np.array([], dtype=int), 60) == 60
    assert Q.contact_distance(np.array([], dtype=int), np.array([30]), 60) == 60
    # a path that flickers at every window has a small one-sided error and a large two-sided distance
    flicker = np.arange(1, 60)
    assert Q.contact_error(np.array([30]), flicker, 60) == 0.0
    assert Q.contact_distance(np.array([30]), flicker, 60) > 10


def test_majority_and_viterbi_remove_a_stray_crop_and_keep_the_contact():
    truth = np.array([0] * 15 + [1] * 15)
    pred = truth.copy()
    pred[[4, 22]] = [1, 0]
    assert (Q.majority(pred, 5, 2) == truth).all()
    prob = np.full((30, 2), 0.1)
    prob[np.arange(30), pred] = 0.9
    assert (Q.viterbi(prob, np.array([0.5, 0.5]), 0.95) == truth).all()


def test_rseq_uses_one_side_only_has_exact_contacts_and_never_reuses_a_crop():
    variant = "DCID-512-35"
    lay = S.layout(S.members_from_splits(variant), variant)
    role = S.roles(lay, "block-1")
    seqs = Q.build(lay.label, lay.rank, role, S.TEST, n_seq=40, seed=0)
    assert len(seqs) == 40
    used = np.concatenate([s.idx for s in seqs])
    assert len(used) == len(set(used.tolist()))
    for s in seqs:
        assert (role[s.idx] == S.TEST).all()
        assert (lay.label[s.idx] == s.label).all()
        assert (s.contacts == np.flatnonzero(np.diff(s.label) != 0) + 1).all()
        for a, b, c in Q.intervals_of(s.label):           # each interval is consecutive in its class's source order
            r = np.sort(lay.rank[s.idx[a:b]])
            assert (np.diff(r) == 1).all()


def test_a_stutter_never_scores_below_the_clean_path_one_window_late():
    """Review 2026-12-18, N2: dividing by every contact let a path that flickers across the boundary beat a clean path one
    window late (0.5 against 1.0). Divided by the true contacts, every added predicted contact adds its distance."""
    truth = np.array([0] * 20 + [1] * 40)                                     # one contact, at 20
    seq = Q.Sequence(np.arange(60), truth, np.array([20]))
    exact = Q.score(seq, truth)["contact_distance"]
    late = Q.score(seq, np.array([0] * 21 + [1] * 39))["contact_distance"]
    stutter = Q.score(seq, np.array([0] * 19 + [1, 0] + [1] * 39))["contact_distance"]   # contacts at 19, 20, 21
    assert (exact, late, stutter) == (0.0, 2.0, 2.0)
    assert stutter >= late


def test_an_extra_contact_never_lowers_the_distance_unless_it_moves_closer_to_a_true_contact():
    """The search the re-review asks for: over random truths and predictions, adding one predicted contact lowers the
    distance only when it shortens some true contact's nearest-predicted distance (it then moves toward the truth);
    otherwise the distance does not fall. The previous formula fails this on the stutter of the test above."""
    rng = np.random.default_rng(0)
    n_lower = 0
    for _ in range(3000):
        length = 80
        true_c = np.sort(rng.choice(np.arange(1, length), rng.integers(1, 5), replace=False))
        pred_c = np.sort(rng.choice(np.arange(1, length), rng.integers(1, 6), replace=False))
        extra = int(rng.integers(1, length))
        if extra in pred_c:
            continue
        more = np.sort(np.append(pred_c, extra))
        nearest = lambda p: np.abs(true_c[:, None] - p[None, :]).min(axis=1)    # noqa: E731
        before, after = Q.contact_distance(true_c, pred_c, length), Q.contact_distance(true_c, more, length)
        if (nearest(more) < nearest(pred_c)).any():
            n_lower += after < before
        else:
            assert after >= before, (true_c, pred_c, extra)
    assert n_lower > 0                                   # the other branch is exercised too: moving closer does help


def test_contact_distance_keeps_its_edges():
    e = np.array([], dtype=int)
    assert Q.contact_distance(e, e, 40) == 0.0
    assert Q.contact_distance(np.array([5]), e, 40) == 40.0 and Q.contact_distance(e, np.array([5]), 40) == 40.0
