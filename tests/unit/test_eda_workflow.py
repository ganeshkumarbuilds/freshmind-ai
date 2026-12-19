"""Exercise the analytical path on a small, complete local Parquet panel."""

import json
import runpy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from matplotlib.figure import Figure
from PIL import Image

from freshmind.data.schema import IDS, SCHEMA, WEATHER
from freshmind.eda import loading, pipeline
from freshmind.eda.reporting import insights, write_reports
from freshmind.eda.statistics import correlations, intermittency
from freshmind.eda.visualization import render


@pytest.fixture
def panel(tmp_path, monkeypatch):
    paths = (tmp_path / "train.parquet", tmp_path / "sample.parquet")

    def write(later):
        rows = []
        for product in range(1, 102):
            for i, day in enumerate(("2024-03-28", "2024-03-29", "2024-05-09")):
                sales = [0.0] * 24
                sales[6] = float(product if i == 0 else 0 if i == 1 else later)
                flags = [0] * 24
                flags[6:8] = [1, 1] if i == 0 else [0, 0]
                rows.append(
                    dict(
                        dict.fromkeys(IDS, 1),
                        product_id=product,
                        dt=day,
                        sale_amount=sum(sales),
                        hours_sale=sales,
                        hours_stock_status=flags,
                        stock_hour6_22_cnt=sum(flags),
                        holiday_flag=0,
                        activity_flag=i % 2,
                        discount=(0.75, 0.8, 1.0, 1.1)[product % 4],
                        **dict.fromkeys(WEATHER, 2.0),
                    )
                )
        table = pa.Table.from_pylist(rows, schema=SCHEMA)
        pq.write_table(table, paths[0])
        pq.write_table(table.slice(0, 300), paths[1])

    write(10)
    # Only the immutable production identity is substituted. Real file IO,
    # cutoff filtering, hourly aggregation, statistics and reporting run below.
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda root, seed: dict(
            paths=paths,
            revision="fixture",
            train_checksum="fixture",
            sample_checksum="fixture",
            references={},
        ),
    )
    return tmp_path, write


def test_cutoff_invariance_and_exposure(panel):
    root, write = panel

    def scan(size, scope="development"):
        return pipeline.analyze(root, scope, "2024-03-29", size)

    a = scan(47)
    write(99999)
    b = scan(47)
    assert pipeline.fingerprint(a) == pipeline.fingerprint(b)
    c = scan(80)
    for key in ("hour", "state", "segments", "statistics"):
        pd.testing.assert_frame_equal(a[key], c[key])
    assert a["meta"]["n"] == 202 and scan(47, "sample")["meta"]["n"] == 200
    h = a["hour"].sum()
    assert h["count"] == 3232 and h.flag == 202 and h.positive_flagged == 101
    assert (
        h.zero_unflagged == 3030 and a["runs"].set_index("hours").at[2, "runs"] == 101
    )
    assert a["statistics"].loc["sales", "mean"] == 25.5
    assert a["statistics"].loc["sales", "zero_pct"] == 50
    assert set(a["discount"].band) == {
        "below 0.8",
        "0.8 to <1",
        "1 (reference)",
        "above 1",
    }
    assert f"{100 * 965 / 5151:.2f}%" in insights(a)[6][1]


def test_figures_and_report(panel, monkeypatch):
    root, _ = panel
    result = pipeline.analyze(root, "sample", "2024-03-29")
    titles = []
    original = Figure.savefig

    def inspect(fig, *args, **kwargs):
        titles.append(fig._suptitle.get_text())
        if len(titles) == 2:
            ax = fig.axes[0]
            assert ax.get_xlabel() and ax.get_ylabel()
            np.testing.assert_allclose(ax.lines[0].get_ydata(), [25.25] + [0] * 15)
        return original(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", inspect)
    paths = render(result, root / "figures" / "eda")
    assert len(set(titles)) == len(paths) == 19 and all(titles)
    for path in paths:
        with Image.open(path) as im:
            assert im.format == "PNG" and min(im.size) > 100
            im.verify()
    assert not plt.get_fignums()
    write_reports(result, root, True)
    assert "25.250" in (root / "business-insights.md").read_text(encoding="utf8")
    groups = pd.read_csv(root / "eda-segments.csv").query("level=='product_id'")
    assert groups.sales.sum() == 5050 and groups.n.sum() == 200
    assert groups.scope.unique().tolist() == ["sample"]
    caller_figure = plt.figure()
    try:
        broken = dict(result)
        broken["distribution"] = result["distribution"].drop(columns="count")
        with pytest.raises(KeyError, match="count"):
            render(broken, root / "incomplete")
        assert plt.get_fignums() == [caller_figure.number]
    finally:
        plt.close(caller_figure)


def test_cli_publication_and_failed_render_cleanup(panel, monkeypatch):
    root, _ = panel
    entry = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/run_eda.py")
    )["main"]
    out = root / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_eda", "--cutoff", "2024-03-29", "--output-dir", str(out), "--no-figures"],
    )
    hooks = []
    monkeypatch.setattr(sys, "addaudithook", hooks.append)
    entry()
    manifest = out / ".eda" / "analysis-manifest.json"
    previous = manifest.read_bytes()
    assert json.loads(previous)["n"] == 202
    with pytest.raises(PermissionError):
        hooks[0]("open", ("EVAL.PARQUET",))

    def fail(result, directory):
        raise OSError("render failed")

    monkeypatch.setitem(entry.__globals__, "render", fail)
    sys.argv[-1] = "--figures"
    with pytest.raises(OSError, match="render failed"):
        entry()
    assert manifest.read_bytes() == previous and not list(out.glob(".eda-stage-*"))


def test_equal_pair_weights():
    rows = []
    for item, weekday, state, sales in [
        (1, 0, "partial", 2),
        (1, 0, "unflagged", 1),
        (1, 1, "partial", 4),
        (1, 1, "unflagged", 1),
        (2, 0, "partial", 10),
        (2, 0, "unflagged", 2),
    ]:
        rows.append(
            dict(
                store_id=1,
                product_id=item,
                weekday=weekday,
                state=state,
                activity_flag=0,
                sales=sales,
                dt="2024-03-28",
                flags=int(state == "partial"),
            )
        )
    _, _, matched = pipeline.sample_detail(pd.DataFrame(rows))
    assert matched.iloc[0].difference == 5  # pair means 2 and 8


def test_numeric_edge_cases():
    frame = pd.DataFrame({"x": [1, 2, 3], "y": [1, 4, 9], "fixed": [0, 0, 0]})
    assert correlations(frame, "pearson").at["x", "y"] == pytest.approx(
        8 / np.sqrt(196 / 3)
    )
    assert correlations(frame, "spearman").at["x", "y"] == 1
    s = intermittency([1, 3] + [0] * 12, pd.date_range("2024-04-01", periods=14))
    assert s["profile"] == "lumpy"
    assert s["adi"] == 7 and s["cv2"] == pytest.approx(0.5)


def test_release_errors(tmp_path):
    folder = tmp_path / "configs"
    folder.mkdir()
    with pytest.raises(FileNotFoundError):
        loading.verify(tmp_path, 42)
    cfg = folder / "dataset.toml"
    cfg.write_text('revision="stale"')
    with pytest.raises(ValueError, match="pinned"):
        loading.verify(tmp_path, 42)
    cfg.write_text(
        f'revision="{loading.REVISION}"\ninterim_root="interim"\n'
        '[files.train]\nsha256="fixture"'
    )
    base = tmp_path / "interim" / loading.REVISION
    base.mkdir(parents=True)
    (base / "membership.json").write_text("{}")
    (base / "dataset-manifest.json").write_text(
        json.dumps({"revision": "outdated", "train": {}, "files": {"train": {}}})
    )
    with pytest.raises(ValueError, match="training contract"):
        loading.verify(tmp_path, 42)
    with pytest.raises(ValueError):
        list(loading.batches(tmp_path / "train.parquet", (), "2024-W14-1", 10))
    with pytest.raises(ValueError):
        loading.approved(tmp_path / "EVAL.PARQUET", (tmp_path / "EVAL.PARQUET",))
