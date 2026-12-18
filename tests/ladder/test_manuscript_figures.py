"""The figures of the report and the two method manuscripts that read data, not results (scripts/manuscript_figures.py):
each subcommand writes a non-empty PDF from the committed records, the closed forms drawn agree with the manuscript's
equations, the schedules are the training loop's, and a missing input stops the figure with a message naming the file."""
import importlib.util
import math
import os
from pathlib import Path

import pytest

from ._records import ROOT

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location("manuscript_figures", ROOT / "scripts" / "manuscript_figures.py")
MF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MF)

TRAINING = Path(os.environ.get("CORELOG_TRAINING", "")) if os.environ.get("CORELOG_TRAINING") else None
HAS_CACHES = bool(TRAINING and (TRAINING / "bs1" / "analogues-cal-0.u8").exists()
                  and (TRAINING / "crops224-DCID-512-7.u8").exists() and os.environ.get("CORELOG_DATA"))


def _pdf(path: Path) -> None:
    assert path.exists() and path.stat().st_size > 2000
    assert path.read_bytes()[:4] == b"%PDF"


@pytest.mark.parametrize("name", ["lag", "reader", "majority", "rseq"])
def test_record_figures_write_a_pdf(name, tmp_path):
    """These four read only committed files (measure.json, splits.json) and the manuscript's equations."""
    MF.main([name, "--out", str(tmp_path)])
    pdfs = list(tmp_path.glob("*.pdf"))
    assert pdfs
    for p in pdfs:
        _pdf(p)


def test_majority_curves_agree_with_the_equations():
    """Proposition (majority-noise) and Eq. (displacement) of the contacts manuscript, evaluated by hand at two points."""
    bound, shift = MF.majority_curves(q=0.8, w=9)
    assert bound == pytest.approx(2 * math.exp(-2 * 9 * 0.3 ** 2))          # 0.39580...
    assert shift == pytest.approx(math.sqrt(0.8 * 0.2 * 9) / 0.6)           # 2.0
    assert shift == pytest.approx(2.0)
    bound, shift = MF.majority_curves(q=0.9, w=25)
    assert bound == pytest.approx(2 * math.exp(-8.0))                       # 6.7e-4
    assert shift == pytest.approx(1.875)
    assert MF.min_interval(13) == 7                                         # Proposition (majority-exact): h + 1


def test_schedule_is_the_training_loops():
    """Linear warm-up over 5 percent of the steps, then cosine to zero (bs1.schedule, train.RECIPE)."""
    f = MF.lr_factors(872)                                                  # pretraining: 4 epochs of 218 batches
    assert len(f) == 872
    assert f[0] == pytest.approx(1 / 43) and f[42] == pytest.approx(1.0) and f[43] == pytest.approx(1.0)
    assert f[-1] < 1e-3 and all(a >= b for a, b in zip(f[43:], f[44:]))
    assert MF.finetune_steps(70) == 300 and MF.finetune_steps(7000) == 8 * (7000 // 64)


def test_missing_input_stops_with_the_file_named(tmp_path):
    with pytest.raises(SystemExit) as e:
        MF.main(["analogues", "--out", str(tmp_path), "--training", str(tmp_path / "none"), "--data", str(tmp_path)])
    assert "analogues-cal-0" in str(e.value) or "crops224" in str(e.value)


def test_all_lists_what_it_skipped(tmp_path, capsys):
    MF.main(["all", "--out", str(tmp_path), "--training", str(tmp_path / "none"), "--data", str(tmp_path / "none")])
    out = capsys.readouterr().out
    assert "skipped" in out and "analogues" in out and "appearance" in out
    assert (tmp_path / "fig-majority-tradeoff.pdf").exists()


@pytest.mark.skipif(not HAS_CACHES, reason="needs the crop caches and the generated sets of the training root")
@pytest.mark.parametrize("name", ["analogues", "appearance", "schedule"])
def test_cache_figures_write_a_pdf(name, tmp_path):
    MF.main([name, "--out", str(tmp_path)])
    for p in tmp_path.glob("*.pdf"):
        _pdf(p)
    assert list(tmp_path.glob("*.pdf"))
