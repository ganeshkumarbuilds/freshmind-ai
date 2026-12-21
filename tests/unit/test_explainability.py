import numpy as np
import pytest

from freshmind.explainability.inventory import breakdown
from freshmind.explainability.linear import contributions
from freshmind.optimization.inventory import Scenario, optimize


def test_linear_reconciliation_missing_and_clipping():
    import pandas as pd

    from freshmind.forecasting.memory_efficient_preprocessing import (
        make_bounded_linear_model,
    )

    names = ("sales_lag_1", "sales_lag_7")
    x = pd.DataFrame(
        [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]],
        columns=names,
        dtype=np.float32,
    )
    model = make_bounded_linear_model("ridge", {"alpha": 0.1}, feature_names=names).fit(
        x, np.array([0.0, 1.0, 2.0, 3.0])
    )
    query = pd.DataFrame(
        [[-10.0, -10.0], [np.nan, 2.0]], columns=names, dtype=np.float32
    )
    r = contributions(model, query, names)
    np.testing.assert_allclose(
        r["prediction"], np.maximum(model.predict(query), 0), atol=1e-10
    )
    np.testing.assert_allclose(
        r["reference"] + r["contributions"].sum(1) + r["clipping"],
        r["prediction"],
        atol=1e-10,
    )
    assert r["missing"][1, 0] and r["clipping"][0] > 0
    with pytest.raises(ValueError):
        contributions(model, query.iloc[:, ::-1], names)


def test_inventory_breakdown_constraint():
    scenario = Scenario(stock=0.25, incoming=0.25, capacity=1.5, increment=0.5)
    result = optimize(np.array([1.0, 2.0, 3.0, 4.0]), scenario)
    b = breakdown(scenario, result)
    assert abs(b["reconciliation_error"]) < 1e-12 and b["final_order"] == 1.0
    assert "capacity" in b["binding_constraints"]


def test_integrated_gradients_and_references():
    torch = pytest.importorskip("torch")
    from freshmind.explainability.neural import (
        ablate,
        adaptive,
        integrated_gradients,
        reference,
    )

    class Linear(torch.nn.Module):
        def forward(self, x, calendar):
            return 0.1 * x[:, :, 0].sum(1) + 0.02 * calendar.sum(1)

    x = torch.zeros(2, 28, 2)
    x[:, 20:, 0] = 0.5
    x[:, 20:, 1] = 1
    cal = torch.ones(2, 4)
    coarse = integrated_gradients(Linear(), x, cal, 1.0, 4)
    fine = integrated_gradients(Linear(), x, cal, 1.0, 128)
    assert np.abs(fine["residual"]).max() < np.abs(coarse["residual"]).max()
    assert np.abs(fine["residual"]).max() < 1e-5
    assert np.all(fine["contributions"][:, :20] == 0) and np.all(
        fine["contributions"][:, :, 1] == 0
    )
    assert torch.equal(reference(x, "historical_mean")[:, :, 1], x[:, :, 1])
    assert torch.equal(reference(x, "zero")[:, :, 1], x[:, :, 1])
    with pytest.raises(ValueError):
        reference(x, "unknown")
    with pytest.raises(ValueError):
        integrated_gradients(Linear(), x, cal, 1.0, 0)
    cfg = dict(ig_steps=2, ig_max_steps=128, ig_atol=1e-5, ig_rtol=1e-5)
    result = adaptive(Linear(), x, cal, 1.0, cfg)
    assert result["passed"].all() and result["steps"] > 2
    windows = ablate(Linear(), x, cal, 1.0)
    np.testing.assert_allclose(windows[28], fine["prediction"] - fine["reference"])
    from freshmind.deep_learning.models import DemandLSTM

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = DemandLSTM(4)
    # Ensure the nonlinear network has a positive, differentiable output for the test.
    with torch.no_grad():
        model.head[-1].bias.fill_(1.0)
    r = adaptive(
        model,
        x,
        cal,
        1.0,
        dict(ig_steps=32, ig_max_steps=128, ig_atol=0.002, ig_rtol=0.005),
    )
    assert r["passed"].all()
    repeat = adaptive(
        model,
        x,
        cal,
        1.0,
        dict(ig_steps=32, ig_max_steps=128, ig_atol=0.002, ig_rtol=0.005),
    )
    np.testing.assert_array_equal(r["contributions"], repeat["contributions"])


def test_counterfactual_and_narrative():
    from dataclasses import replace

    from freshmind.explainability.inventory import counterfactual, narrative

    demand = np.array([0.0, 1.0, 2.0, 3.0])
    scenario = Scenario(stock=0.5)
    changes = [
        {"incoming": 0.5},
        {"stock": 4.0},
        {"capacity": 0.2},
        {"increment": 0.7},
        {"shortage_cost": 5.0},
    ]
    rows = counterfactual(demand, 1.0, scenario, changes)
    for change, row in zip(changes, rows, strict=True):
        direct = optimize(demand, replace(scenario, **change), central=1.0)
        assert row["updated_order"] == direct.order
        if direct.order is not None:
            assert abs(row["breakdown"]["reconciliation_error"]) < 1e-12
    assert (
        rows[0]["order_change"] <= 0
        and rows[1]["updated_order"] == 0
        and rows[2]["status"] == "infeasible_capacity"
    )
    assert "decreased" in narrative(
        "A", 1.0, dict(label="History", contribution=-0.2), rows[0]["breakdown"]
    )
    assert "infeasible" in narrative("A", 1.0, None, rows[2]["breakdown"])


def test_reconstruction_and_uncertainty_evidence():
    import pandas as pd

    from freshmind.explainability.reconstruction import (
        historical_evidence,
        hour_evidence,
        reconcile_hours,
    )
    from freshmind.explainability.uncertainty import explain_uncertainty
    from freshmind.features.history import SALE, STOCK
    from freshmind.reconstruction.pipeline import DEMAND

    hours = pd.DataFrame(
        dict(
            store_id=[1] * 16,
            product_id=[2] * 16,
            hour=np.arange(6, 22),
            observed_sales=np.ones(16),
            estimated_demand=np.r_[2.0, np.ones(15)],
            estimated_lost_demand=np.r_[1.0, np.zeros(15)],
            stockout=np.r_[True, np.zeros(15, bool)],
            lower=np.ones(16),
            upper=np.r_[3.0, np.ones(15)],
            support=np.ones(16, dtype=int) * 3,
            fallback=np.zeros(16, dtype=int),
            history_cutoff=pd.Timestamp("2024-05-28"),
            method="median",
        )
    )
    daily = pd.DataFrame(
        dict(
            store_id=[1],
            product_id=[2],
            **{SALE: 16.0, DEMAND: 17.0, STOCK: 1},
            estimated_lost_demand=1.0,
            lower_demand=16.0,
            upper_demand=18.0,
        )
    )
    assert (
        len(reconcile_hours(hours, daily)) == 1
        and historical_evidence(daily.iloc[0])["support"] is None
    )
    assert hour_evidence(hours.iloc[0])["estimated_lost"] == 1
    assert "preserved" in hour_evidence(hours.iloc[1])["explanation"]
    with pytest.raises(ValueError):
        reconcile_hours(hours.iloc[:-1], daily)
    bad = hours.copy()
    bad.loc[2, "estimated_demand"] = 2
    with pytest.raises(ValueError):
        reconcile_hours(bad, daily)
    row = pd.Series(
        dict(
            prediction=1.0,
            lower_90=0.5,
            upper_90=1.5,
            support=100,
            fallback="cohort",
            cohort=0,
            model="A",
            model_version="m",
            calibration_version="c",
        )
    )
    rec = dict(radii={"0.9": 0.5}, support=100, fallback="cohort")
    assert explain_uncertainty(row, rec, 0.9)["interval_width"] == 1
    with pytest.raises(ValueError):
        explain_uncertainty(row, {**rec, "support": 101}, 0.9)
