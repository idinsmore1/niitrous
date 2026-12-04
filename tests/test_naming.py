from __future__ import annotations

import ast
import re
import traceback
import unicodedata

import pytest

import niitrous as nit
from conftest import LEGACY

SAMPLES = [
    "Body Ax 1.0",
    "T1 MPRAGE",
    "Séquence Été",
    "  padded  ",
    "\tAX T2\n",
    "ep2d--diff - b1000",
    "a\tb\n\nc",
    "t2*/FLAIR (3mm)",
    "a-!-b",
    "UPPER_lower-123",
    "ﬁeld №5 ½",
    "日本語",
    "",
    "CT 2.5mm B30f",
    "v1.2.3",
    "x\x1cy\x0bz",
    "a . b",
    "résumé—draft (v2.1) [final]",
]


def test_keeps_periods():
    assert nit.normalize_name("Body Ax 1.0") == "body_ax_1.0"
    assert nit.normalize_name("Body Ax 1.0", legacy=True) == "body_ax_10"


def test_never_a_hidden_file_or_path_component():
    assert nit.normalize_name(".hidden") == "hidden"
    assert nit.normalize_name("..") == ""
    assert nit.normalize_name("../../etc/passwd") == "etcpasswd"
    for sample in SAMPLES:
        name = nit.normalize_name(sample)
        assert re.fullmatch(r"[a-z0-9_.-]*", name), name
        assert not name.startswith(".") and not name.endswith(".")


@pytest.fixture(scope="module")
def remove_accents():
    """dicom2nifti's own `_remove_accents`, lifted out of its source so the test does
    not need pydicom installed."""
    source_file = LEGACY / "dicom2nifti" / "convert_dir.py"
    if not source_file.is_file():
        pytest.skip("legacy/dicom2nifti checkout not present")
    source = source_file.read_text()
    function = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "_remove_accents"
    )
    namespace = {"re": re, "unicodedata": unicodedata, "traceback": traceback}
    exec(ast.get_source_segment(source, function), namespace)
    return namespace["_remove_accents"]


@pytest.mark.parametrize("sample", SAMPLES)
def test_legacy_mode_matches_dicom2nifti(remove_accents, sample):
    assert nit.normalize_name(sample, legacy=True) == remove_accents(sample)


@pytest.mark.parametrize("sample", SAMPLES)
def test_differs_from_dicom2nifti_only_by_periods(remove_accents, sample):
    assert nit.normalize_name(sample).replace(".", "") == remove_accents(sample)
