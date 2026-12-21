"""Numerically reconciled inventory and counterfactual explanations."""

import math
from dataclasses import asdict, replace

from freshmind.optimization.inventory import optimize


def breakdown(scenario, result):
    eligible = scenario.incoming if scenario.incoming_eligible else 0.0
    details = dict(
        asdict(scenario),
        eligible_incoming=eligible,
        inventory_position=scenario.position,
        critical_fractile=result.fractile,
        target_inventory=result.target,
        final_order=result.order,
        status=result.status,
        expected_shortage=result.expected_shortage,
        expected_surplus=result.expected_surplus,
        shortage_probability=result.shortage_probability,
        expected_cost=result.expected_cost,
        available_inventory=result.available,
    )
    if result.order is None:
        return dict(
            details,
            unconstrained_order=None,
            nonnegative_adjustment=None,
            constraint_adjustment=None,
            reconciliation_error=None,
            binding_constraints=[result.status],
        )
    raw = result.target - scenario.position
    nonnegative = max(0.0, -raw)
    adjustment = result.order - max(raw, 0.0)
    reasons = []
    if raw <= 0:
        reasons.append("existing_inventory")
    if not math.isclose(adjustment, 0, abs_tol=1e-10):
        if (
            scenario.capacity is not None
            and result.available >= scenario.capacity - 1e-10
            or scenario.capacity is not None
            and raw > scenario.capacity - scenario.position
        ):
            reasons.append("capacity")
        if scenario.maximum_order is not None and raw > scenario.maximum_order:
            reasons.append("maximum_order")
        if scenario.minimum_order and max(raw, 0) < scenario.minimum_order:
            reasons.append("minimum_order")
        if scenario.increment is not None:
            reasons.append("order_increment")
        if result.order == 0:
            reasons.append("zero_order_preferred")
    return dict(
        details,
        unconstrained_order=raw,
        nonnegative_adjustment=nonnegative,
        constraint_adjustment=adjustment,
        reconciliation_error=raw + nonnegative + adjustment - result.order,
        binding_constraints=reasons,
    )


def counterfactual(demand, point, scenario, changes):
    initial = optimize(demand, scenario, central=point)
    output = []
    for change in changes:
        modified = replace(scenario, **change)
        updated = optimize(demand, modified, central=point)

        def difference(name, updated=updated):
            a = getattr(initial, name)
            b = getattr(updated, name)
            return None if a is None or b is None else b - a

        output.append(
            dict(
                original_input=asdict(scenario),
                modified_input=asdict(modified),
                original_order=initial.order,
                updated_order=updated.order,
                order_change=difference("order"),
                cost_change=difference("expected_cost"),
                risk_change=difference("shortage_probability"),
                surplus_change=difference("expected_surplus"),
                status=updated.status,
                breakdown=breakdown(modified, updated),
            )
        )
    return output


def narrative(model, point, detail, inventory):
    text = [f"{model} predicts {point:.3f} normalized units."]
    if detail is not None:
        effect = detail["contribution"]
        label = detail["label"]
        if effect != 0:
            text.append(
                f"{label} {'increased' if effect > 0 else 'decreased'} the prediction by {abs(effect):.3f} relative to the explanation reference."
            )
    if inventory["final_order"] is None:
        text.append(f"The inventory scenario is {inventory['status']}.")
    else:
        text.append(
            f"The cost-optimal target is {inventory['target_inventory']:.3f} units; eligible supply is {inventory['inventory_position']:.3f}, giving an order of {inventory['final_order']:.3f}."
        )
        if inventory["binding_constraints"]:
            text.append(
                "Applicable constraints: "
                + ", ".join(inventory["binding_constraints"])
                + "."
            )
    return " ".join(text)
