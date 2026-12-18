"""DL-014: every DCID-derived file in the repository (samples, records and models) is listed in LICENSES.md with the
dataset's licence, and the dataset is attributed; every model file is named there, so none ships unlisted."""
import fnmatch
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOI = "10.1016/j.petsci.2025.04.013"
LICENCE = "CC BY-NC 4.0"


def _files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        return [f for f in out.splitlines() if (ROOT / f).exists()]
    except (OSError, subprocess.CalledProcessError):
        return [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()
                and not any(part in {".git", "node_modules"} or part.startswith(".venv") for part in p.parts)]


def _dcid_derived(files: list[str]) -> list[str]:
    """By rule, not by list: anything named after DCID, and every record of the data study and the ladder."""
    return [f for f in files if f.startswith("data/") and (
        "dcid" in f.lower() or f.startswith("data/derived/dcid/") or f.startswith("data/derived/ladder/")
        or f.startswith("data/derived/real/"))]


def _third_party_section() -> str:
    text = (ROOT / "LICENSES.md").read_text(encoding="utf-8")
    return text[text.index("## Third-party data"):]


def test_every_dcid_file_is_listed():
    section = _third_party_section()
    rows = [line for line in section.splitlines() if line.startswith("| `")]
    globs = [(g, row) for row in rows for g in re.findall(r"`([^`]+)`", row.split("|")[1])]
    missing, wrong = [], []
    for f in _dcid_derived(_files()):
        hits = [row for g, row in globs if fnmatch.fnmatchcase(f, g)]
        if not hits:
            missing.append(f)
        elif not any(LICENCE in row or "as above" in row or "as `" in row for row in hits):
            wrong.append(f)
    assert not missing, f"DCID-derived files not listed in LICENSES.md: {missing[:10]}"
    assert not wrong, f"listed without the dataset's licence: {wrong[:10]}"
    assert DOI in section and DOI in (ROOT / "ATTRIBUTION.md").read_text(encoding="utf-8")


def test_every_model_file_is_named():
    text = (ROOT / "LICENSES.md").read_text(encoding="utf-8")
    section = _third_party_section()
    globs = re.findall(r"`([^`]+\.onnx)`", text)
    unnamed = [f for f in _files() if f.endswith(".onnx")
               and not any(fnmatch.fnmatchcase(f, g) or g == f for g in globs)]
    assert not unnamed, f"model files not named in LICENSES.md: {unnamed}"
    assert "data/derived/real-litho-cnn.onnx" in section
