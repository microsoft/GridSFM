"""Loader warnings for inputs that load fine but are out of distribution."""
import json
import math
import warnings
from pathlib import Path

import pytest

from gridsfm import GridSFMInputWarning, load_pyg_json

SAMPLE = Path(__file__).parent.parent / "samples" / "case500_goc.pyg.json"


def _write(tmp_path, obj, name="case.pyg.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return p


def _sample():
    return json.loads(SAMPLE.read_text())


def test_shipped_sample_loads_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", GridSFMInputWarning)
        load_pyg_json(SAMPLE)


def test_non_finite_generator_value_warns(tmp_path):
    obj = _sample()
    obj["grid"]["nodes"]["generator"][3][0] = math.nan  # mbase
    with pytest.warns(GridSFMInputWarning, match=r"nodes\.generator .*column\(s\) \[0\]"):
        load_pyg_json(_write(tmp_path, obj))


def test_zero_rate_a_warns(tmp_path):
    obj = _sample()
    for row in obj["grid"]["edges"]["ac_line"]["features"][:5]:
        row[6] = 0.0
    with pytest.warns(GridSFMInputWarning, match=r"5 of \d+ ac_line branch\(es\) have rate_a <= 0"):
        load_pyg_json(_write(tmp_path, obj))
