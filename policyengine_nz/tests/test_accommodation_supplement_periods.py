"""Accommodation Supplement formulas hold weekly amounts for a day.

A month or year period would read every DAY input at its default and return a
plausible-looking 0, so the formulas raise an error instead.
"""

import numpy as np
import pytest
from policyengine_core.simulations import SimulationBuilder

from policyengine_nz import NewZealandTaxBenefitSystem

DAY = "2026-04-01"
FORMULA_VARIABLES = (
    "accommodation_supplement_weekly_rate_before_abatement",
    "accommodation_supplement_meets_cash_assets_test",
)


def _simulation():
    simulation = SimulationBuilder().build_default_simulation(
        NewZealandTaxBenefitSystem(), count=1
    )
    simulation.set_input("accommodation_supplement_area", DAY, np.array([1]))
    simulation.set_input(
        "accommodation_supplement_weekly_base_rate", DAY, np.array([400.0])
    )
    simulation.set_input(
        "accommodation_supplement_weekly_costs", DAY, np.array([250.0])
    )
    simulation.set_input(
        "accommodation_supplement_cash_assets", DAY, np.array([5000.0])
    )
    return simulation


def test_day_period_computes():
    simulation = _simulation()
    rate = simulation.calculate(
        "accommodation_supplement_weekly_rate_before_abatement", DAY
    )
    assert rate[0] == pytest.approx(105)
    assert simulation.calculate("accommodation_supplement_meets_cash_assets_test", DAY)[
        0
    ]


@pytest.mark.parametrize("variable", FORMULA_VARIABLES)
@pytest.mark.parametrize("period", ["2026", "2026-04"])
def test_month_or_year_period_raises(variable, period):
    with pytest.raises(ValueError, match="evaluate it for a day"):
        _simulation().calculate(variable, period)
