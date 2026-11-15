"""The frozen split files must match data/split_manifest.json. Skipped when the data isn't checked out.
Only the test file's hash is computed - its contents are never loaded here."""
import json

import pandas as pd
import pytest

import split_data
from conftest import ROOT

MANIFEST = ROOT / "data" / "split_manifest.json"
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="split manifest not present")


@pytest.fixture(scope="module")
def man():
    return json.loads(MANIFEST.read_text())


def test_file_hashes_match_manifest(man):
    for name, f in man["files"].items():
        assert split_data.sha256(ROOT / f["path"]) == f["sha256"], f"{name} changed since the split was frozen"


@pytest.mark.skipif(not split_data.RAW.exists(), reason="raw ratings not present")
def test_source_hash_matches_manifest(man):
    assert split_data.sha256(split_data.RAW) == man["source_sha256"]


def test_fractions_and_rows(man):
    assert sum(man["fractions"].values()) == pytest.approx(1.0)
    tr, va, te = (man["files"][k]["rows"] for k in ("train", "val", "test"))
    assert tr / (tr + va + te) == pytest.approx(0.8, abs=0.01)


def test_train_val_files_have_expected_schema_and_no_leakage(man):
    tr = pd.read_csv(ROOT / man["files"]["train"]["path"])
    va = pd.read_csv(ROOT / man["files"]["val"]["path"])
    assert list(tr.columns) == split_data.COLUMNS and len(tr) == man["files"]["train"]["rows"]
    last = tr.groupby("user_id").timestamp.max()
    first = va.groupby("user_id").timestamp.min()
    assert (last.reindex(first.index) <= first).all()
