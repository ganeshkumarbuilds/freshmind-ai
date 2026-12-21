import numpy as np
import pytest

from freshmind.optimization.inventory import Scenario, optimize, performance
from freshmind.optimization.uncertainty import conformal_radius, empirical_quantile


def test_known_newsvendor_and_conservation():
    demand = np.array([0.0, 1.0, 2.0, 3.0])
    result = optimize(demand, Scenario(shortage_cost=3, surplus_cost=1))
    assert result.order == 2
    p = performance(2, demand, 3, 1)
    np.testing.assert_allclose(p["fulfilled"] + p["unmet"], demand)
    np.testing.assert_allclose(p["fulfilled"] + p["surplus"], 2)


def test_lot_constraints_brute_force():
    demand = np.array([0.0, 1.2, 2.7, 4.0])
    scenario = Scenario(
        stock=0.3,
        incoming=0.2,
        shortage_cost=3,
        surplus_cost=1,
        minimum_order=0.8,
        maximum_order=3,
        capacity=3.4,
        increment=0.5,
    )
    result = optimize(demand, scenario)
    candidates = [0, 1, 1.5, 2, 2.5]
    costs = [performance(0.5 + q, demand, 3, 1)["cost"].mean() for q in candidates]
    assert result.order == candidates[np.argmin(costs)]


def test_residual_quantiles():
    x = np.arange(1.0, 11.0)
    assert empirical_quantile(x, 0.75) == 8
    assert conformal_radius(x, 0.8) == 9
    with pytest.raises(ValueError):
        conformal_radius([], 0.9)


def test_edge_cases_and_lot_grid():
    demand = np.array([0.0, 0.3, 1.7, 3.2])
    assert optimize(demand, Scenario(shortage_cost=0)).order == 0
    assert optimize(demand, Scenario(surplus_cost=0)).order == 3.2
    assert optimize(demand, Scenario(shortage_cost=0, surplus_cost=0)).order == 0
    assert optimize(np.zeros(4), Scenario()).order == 0
    assert (
        optimize(demand, Scenario(stock=3, capacity=2)).status == "infeasible_capacity"
    )
    assert optimize([], Scenario()).status == "insufficient_uncertainty"
    assert (
        optimize(demand, Scenario(stock=0, incoming=2, incoming_eligible=False)).order
        == 1.7
    )
    assert (
        optimize(demand, Scenario(stock=0, incoming=2, incoming_eligible=True)).order
        == 0
    )
    assert optimize(demand, Scenario(minimum_order=3, maximum_order=1)).order == 0
    assert optimize(demand, Scenario(), central=1.0, point_policy=True).order == 1.0
    with pytest.raises(ValueError):
        Scenario(increment=0)
    with pytest.raises(ValueError):
        optimize(demand, Scenario(), central=-1)
    with pytest.raises(ValueError):
        performance(-1, demand, 3, 1)
    assert np.isnan(performance(0, np.array([0.0]), 3, 1)["fill_rate"][0])
    rng = np.random.default_rng(42)
    for _ in range(30):
        demand = rng.uniform(0, 7, 25)
        stock = float(rng.uniform(0, 2))
        s = Scenario(
            stock=stock,
            increment=0.5,
            minimum_order=1.0,
            maximum_order=4.0,
            capacity=stock + 3.7,
            shortage_cost=2,
            surplus_cost=1,
        )
        q = optimize(demand, s).order
        grid = np.r_[0, np.arange(1.0, 3.51, 0.5)]
        costs = [performance(stock + r, demand, 2, 1)["cost"].mean() for r in grid]
        assert q == grid[np.argmin(costs)]


def test_support_fallback_and_intervals():
    from freshmind.optimization.uncertainty import calibrate, cohort_codes, intervals

    residuals = np.linspace(-2, 3, 300)
    cohorts = np.repeat([0, 1, 3], 100)
    tables = calibrate(residuals, cohorts, 100)
    assert (
        tables["0"]["fallback"] == "cohort"
        and tables["2"]["fallback"] == "volume"
        and tables["8"]["fallback"] == "population"
    )
    assert tables["0"]["support"] == 100 and tables["8"]["support"] == 300
    lo, hi = intervals(np.array([0.0, 1.0]), tables["0"], 0.9)
    assert (lo >= 0).all() and (lo <= hi).all()
    np.testing.assert_array_equal(
        cohort_codes([0.1, 1.0, 3.0], [0, 0.2, 0.7]), [0, 4, 8]
    )
    with pytest.raises(ValueError):
        calibrate([1.0], [0], 100)
    with pytest.raises(ValueError):
        conformal_radius([1.0], 0.95)
    with pytest.raises(ValueError):
        empirical_quantile([1.0], 1.1)
    with pytest.raises(ValueError):
        intervals(-1, tables["0"], 0.9)
