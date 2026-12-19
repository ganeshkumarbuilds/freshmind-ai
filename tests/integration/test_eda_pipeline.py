import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.real_data


def test_training_only_figures_and_determinism(tmp_path, monkeypatch):
    from freshmind.eda.pipeline import analyze, fingerprint
    from freshmind.eda.visualization import render

    opened = []
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path.suffix == ".parquet":
            assert path.name != "eval.parquet"
            opened.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    root = Path(__file__).resolve().parents[2]
    result = analyze(root, scope="sample", cutoff="2024-04-10", batch_size=3000)
    again = analyze(root, scope="sample", cutoff="2024-04-10", batch_size=3000)
    assert fingerprint(result) == fingerprint(again)
    assert result["meta"]["n"] == 1400
    assert len(set(opened)) == 2
    paths = render(result, tmp_path)
    assert len(paths) >= 15 and all(p.stat().st_size > 1000 for p in paths)
    assert "matplotlib.pyplot" in sys.modules
    import matplotlib.pyplot as plt

    assert not plt.get_fignums()
