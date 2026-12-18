"""S-SEQ (pipeline/ladder/sseq.py): holes are grouped into folds with no hole in two roles, their seeds are not the
App's or the old training set's, and window labels and contacts follow the generator's truth exactly."""
import numpy as np

from pipeline.ladder import sseq

APP_SEEDS = {11, 12, 13, 21, 31, 33}                       # frontend/src/cv/cases.ts
GEN_TRAIN_SEEDS = {201, 211, 223, 233, 241, 251}           # data-pipeline/pipeline/science/gen_train.mjs


def test_plan_folds_and_seeds():
    p = sseq.plan()
    holes = p["holes"]
    assert len(holes) == len(sseq.SUITES) * sseq.HOLES_PER_SUITE
    assert len({h["id"] for h in holes}) == len(holes)
    seeds = {h["seed"] for h in holes}
    tray_seeds = {s * 100 + t for s in seeds for t in range(sseq.TRAYS)}
    assert len(seeds) == len(holes) and not (tray_seeds & (APP_SEEDS | GEN_TRAIN_SEEDS))
    for fold in range(sseq.FOLDS):
        test = {h["id"] for h in holes if h["fold"] == fold}
        val = {h["id"] for h in holes if h["fold"] == (fold + 1) % sseq.FOLDS}
        train = {h["id"] for h in holes} - test - val
        assert test and val and train and not (test & val)
        for suite in sseq.SUITES:                          # every suite in every role
            assert any(h["suite"] == suite and h["id"] in test for h in holes)
            assert any(h["suite"] == suite and h["id"] in train for h in holes)


def test_window_labels_follow_the_truth():
    p = {"holes": [{"id": "h", "trays": 1, "channels": 2}]}
    cut = 500
    truth = {"h": [[{"x0": 0, "x1": cut, "litho": "granite"}, {"x0": cut, "x1": sseq.WIDTH, "litho": "ore"}],
                   [{"x0": 0, "x1": sseq.WIDTH, "litho": "ore"}]]}
    strip_of, x0_of, label, holes = sseq.windows(truth, p)
    c = sseq.centres()
    assert len(label) == 2 * len(c) and list(holes[0]) == list(range(len(label)))
    assert list(strip_of) == [0] * len(c) + [1] * len(c)
    assert np.all(x0_of + sseq.HEIGHT // 2 == np.tile(c, 2))
    assert np.all(x0_of >= 0) and np.all(x0_of + sseq.HEIGHT <= sseq.WIDTH)
    granite, ore = sseq.LITHOLOGIES.index("granite"), sseq.LITHOLOGIES.index("ore")
    assert np.all(label[: len(c)] == np.where(c < cut, granite, ore))
    assert np.all(label[len(c):] == ore)
    seq = sseq.sequences_of(holes, label, [0])[0]
    assert list(seq.contacts) == [int(np.argmax(c >= cut))]   # one contact, where the centre crosses the cut


def test_training_spans_stay_inside_training_holes():
    holes = [np.arange(k * 348, (k + 1) * 348) for k in range(4)]
    label = np.repeat(np.arange(4 * 348) // 29 % 6, 1)
    spans = sseq.spans(holes, label, [1, 3], seed=0)
    allowed = set(holes[1]) | set(holes[3])
    lo, hi = sseq.TRAIN_SPANS["length"]
    assert len(spans) == sseq.TRAIN_SPANS["n"]
    for s in spans:
        assert set(s.idx) <= allowed and lo <= len(s.idx) <= hi
        assert np.all(np.diff(s.idx) == 1)
