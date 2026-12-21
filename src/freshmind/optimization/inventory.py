"""Single-period inventory optimization for empirical demand scenarios."""

import math
from dataclasses import dataclass

import numpy as np

from .uncertainty import empirical_quantile


@dataclass(frozen=True)
class Scenario:
    stock: float = 0.0
    incoming: float = 0.0
    incoming_eligible: bool = True
    shortage_cost: float = 3.0
    surplus_cost: float = 1.0
    minimum_order: float = 0.0
    maximum_order: float | None = None
    capacity: float | None = None
    increment: float | None = None

    def __post_init__(self):
        inputs = (
            self.stock,
            self.incoming,
            self.shortage_cost,
            self.surplus_cost,
            self.minimum_order,
            self.maximum_order,
            self.capacity,
            self.increment,
        )
        if (
            any(v is not None and (not math.isfinite(v) or v < 0) for v in inputs)
            or self.increment == 0
        ):
            raise ValueError("Invalid inventory scenario")
        if not math.isfinite(self.shortage_cost + self.surplus_cost):
            raise ValueError("Cost overflow")

    @property
    def position(self):
        return self.stock + (self.incoming if self.incoming_eligible else 0)


@dataclass(frozen=True)
class Recommendation:
    order: float | None
    available: float
    status: str
    fractile: float | None
    target: float | None
    expected_shortage: float | None
    expected_surplus: float | None
    shortage_probability: float | None
    expected_cost: float | None
    safety_stock: float | None


def performance(available, demand, cu, co):
    available = np.asarray(available, dtype=float)
    demand = np.asarray(demand, dtype=float)
    if (
        not np.isfinite(available).all()
        or not np.isfinite(demand).all()
        or (available < 0).any()
        or (demand < 0).any()
        or not np.isfinite([cu, co]).all()
        or min(cu, co) < 0
    ):
        raise ValueError("Invalid demand or stock")
    fulfilled = np.minimum(available, demand)
    unmet = demand - fulfilled
    surplus = available - fulfilled
    return dict(
        fulfilled=fulfilled,
        unmet=unmet,
        surplus=surplus,
        shortage_cost=cu * unmet,
        surplus_cost=co * surplus,
        cost=cu * unmet + co * surplus,
        fill_rate=np.divide(
            fulfilled, demand, out=np.full_like(demand, np.nan), where=demand > 0
        ),
    )


def optimize(demand, scenario, central=None, point_policy=False):
    demand = np.asarray(demand, dtype=float)
    s = scenario
    position = s.position
    if not math.isfinite(position):
        raise ValueError("Inventory position overflow")
    if (
        demand.ndim != 1
        or not len(demand)
        or not np.isfinite(demand).all()
        or (demand < 0).any()
    ):
        return Recommendation(
            None,
            position,
            "insufficient_uncertainty",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    if central is not None and (not math.isfinite(central) or central < 0):
        raise ValueError("Invalid central forecast")
    cost_sum = s.shortage_cost + s.surplus_cost
    fractile = s.shortage_cost / cost_sum if cost_sum else 0.0
    target = (
        central
        if point_policy and central is not None
        else empirical_quantile(demand, fractile)
        if cost_sum and s.shortage_cost
        else 0.0
    )
    maximum = min(
        s.maximum_order if s.maximum_order is not None else math.inf,
        s.capacity - position if s.capacity is not None else math.inf,
    )
    if maximum < 0:
        return Recommendation(
            None,
            position,
            "infeasible_capacity",
            fractile,
            target,
            None,
            None,
            None,
            None,
            None,
        )
    # Zero order is always feasible when the initial inventory fits.
    ideal = max(0.0, target - position)
    candidates = [0.0]
    minimum = s.minimum_order
    if s.increment:
        step = s.increment
        minimum = math.ceil(minimum / step - 1e-12) * step
        if math.isfinite(maximum):
            maximum = math.floor(maximum / step + 1e-12) * step
        if maximum >= minimum:
            for proposed in (
                math.floor(ideal / step) * step,
                math.ceil(ideal / step) * step,
            ):
                candidates.append(min(max(proposed, minimum), maximum))
    elif maximum >= minimum:
        candidates.append(min(max(ideal, minimum), maximum))
    evaluation = demand if not point_policy else np.array([target])
    order = min(
        candidates,
        key=lambda q: (
            float(
                performance(position + q, evaluation, s.shortage_cost, s.surplus_cost)[
                    "cost"
                ].mean()
            ),
            q,
        ),
    )
    available = position + order
    p = performance(available, demand, s.shortage_cost, s.surplus_cost)
    return Recommendation(
        order,
        available,
        "feasible",
        fractile,
        target,
        float(p["unmet"].mean()),
        float(p["surplus"].mean()),
        float((demand > available).mean()),
        float(p["cost"].mean()),
        available
        - (central if central is not None else empirical_quantile(demand, 0.5)),
    )
