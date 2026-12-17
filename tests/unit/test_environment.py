import tomllib
from importlib import import_module, metadata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import freshmind


def test_package_import():
    assert freshmind.__name__ == "freshmind"
    assert freshmind.__path__


def test_distribution_metadata():
    project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with project_file.open("rb") as stream:
        project = tomllib.load(stream)["project"]
    distribution = metadata.distribution("freshmind-ai")
    assert distribution.metadata["Name"] == project["name"]
    assert distribution.version == project["version"]
    assert "dev" in distribution.metadata.get_all("Provides-Extra", [])


@pytest.mark.parametrize(
    "module", ["numpy", "pandas", "matplotlib", "seaborn", "sklearn"]
)
def test_runtime_import(module):
    assert import_module(module).__name__ == module


def test_numpy_unit_totals():
    units = np.array([[2, 3], [4, 1]])
    np.testing.assert_array_equal(units.sum(axis=0), [6, 4])


def test_pandas_grouped_units():
    sales = pd.DataFrame({"item": ["pear", "plum", "pear"], "units": [3, 2, 4]})
    assert sales.groupby("item")["units"].sum().to_dict() == {"pear": 7, "plum": 2}
