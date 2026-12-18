"""Planted checks of the ladder's metrics (pipeline/ladder/metrics.py): each has a known answer."""
import numpy as np
import pytest

from pipeline.ladder import metrics as M


def test_confusion_recall_and_macro_f1_on_a_known_case():
    y = np.array([0, 0, 0, 1, 1, 2])
    p = np.array([0, 0, 1, 1, 1, 0])
    cm = M.confusion(y, p, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]
    assert M.per_class_recall(cm).tolist() == pytest.approx([2 / 3, 1.0, 0.0])
    # F1: class 0 2*(2/3*2/3)/(4/3)=2/3, class 1 2*(2/3*1)/(5/3)=0.8, class 2 0
    assert M.macro_f1(cm) == pytest.approx((2 / 3 + 0.8 + 0) / 3)


def test_ece_is_zero_when_confidence_equals_accuracy_and_large_when_overconfident():
    y = np.zeros(1000, dtype=int)
    p = np.tile([0.7, 0.3], (1000, 1))
    y[700:] = 1                                       # 70 percent right at confidence 0.7
    assert M.ece(p, y) == pytest.approx(0.0, abs=1e-12)
    q = np.tile([0.99, 0.01], (1000, 1))
    assert M.ece(q, y) == pytest.approx(0.29, abs=1e-9)


def test_temperature_recovers_the_temperature_the_logits_were_sharpened_by():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(size=(20000, 5)) * 2
    y = np.array([rng.choice(5, p=r) for r in M.softmax(true_logits)])
    t = M.fit_temperature(true_logits * 3.0, y)       # logits three times too sharp
    assert t == pytest.approx(3.0, rel=0.05)


def test_mean_ci_matches_a_hand_computed_student_interval():
    ci = M.mean_ci([1.0, 2.0, 3.0])
    half = 4.303 * 1.0 / np.sqrt(3)
    assert ci["mean"] == pytest.approx(2.0)
    assert ci["lo"] == pytest.approx(2.0 - half, abs=1e-6) and ci["hi"] == pytest.approx(2.0 + half, abs=1e-6)


def test_paired_bootstrap_sees_a_real_difference_and_not_an_absent_one():
    rng = np.random.default_rng(1)
    a = rng.random(5000) < 0.95
    b = rng.random(5000) < 0.90
    d = M.paired_bootstrap(a, b, n=500)
    assert d["lo"] > 0
    same = M.paired_bootstrap(a, a, n=200)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0


def test_ood_scores_on_separated_and_identical_distributions():
    rng = np.random.default_rng(2)
    known, novel = rng.normal(0, 1, 4000), rng.normal(10, 1, 4000)
    assert M.auroc(known, novel) == pytest.approx(1.0)
    assert M.aupr(known, novel) == pytest.approx(1.0)
    assert M.fpr_at_tpr(known, novel) == pytest.approx(0.0)
    same = rng.normal(0, 1, 4000)
    assert M.auroc(known, same) == pytest.approx(0.5, abs=0.03)
    assert M.fpr_at_tpr(known, same) == pytest.approx(0.95, abs=0.03)
