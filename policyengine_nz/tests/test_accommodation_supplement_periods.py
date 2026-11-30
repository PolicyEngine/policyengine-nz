"""Accommodation Supplement amounts and cash assets results by tax year.

Period N is the tax year ending 31 March N.
"""

import numpy as np
import pytest
from policyengine_core.periods import YEAR
from policyengine_core.simulations import SimulationBuilder

from policyengine_nz import NewZealandTaxBenefitSystem

AMOUNT = "accommodation_supplement_before_abatement"
ASSETS_TEST = "accommodation_supplement_meets_cash_assets_test"
INPUTS = {
    "accommodation_supplement_area": 1,
    "accommodation_supplement_is_homeowner": True,
    "accommodation_supplement_weekly_base_rate": 400.0,
    "accommodation_supplement_weekly_costs": 250.0,
    "accommodation_supplement_cash_assets": 8100.0,
}


def _simulation(year):
    simulation = SimulationBuilder().build_default_simulation(
        NewZealandTaxBenefitSystem(), count=1
    )
    for variable, value in INPUTS.items():
        simulation.set_input(variable, year, np.array([value]))
    return simulation


# A homeowner with a $400 base rate and $250 of weekly costs gets
# 0.7 x (250 - 120) = 91 a week at the 30% threshold and
# 0.7 x (250 - 160) = 63 at the 40% threshold.
@pytest.mark.parametrize(
    ("year", "weekly_rate"),
    [
        ("2022", 0),
        ("2023", 0),
        ("2024", 91),
        ("2026", 91),
        ("2027", 91),
        ("2028", 63),
        ("2029", 63),
    ],
)
def test_amount_by_tax_year(year, weekly_rate):
    amount = _simulation(year).calculate(AMOUNT, year)
    assert amount[0] == pytest.approx(52 * weekly_rate)


@pytest.mark.parametrize(
    ("year", "meets_test"),
    [("2022", False), ("2023", True), ("2024", True), ("2028", True)],
)
def test_cash_assets_result_by_tax_year(year, meets_test):
    assert _simulation(year).calculate(ASSETS_TEST, year)[0] == meets_test


def test_month_gives_a_twelfth_of_the_amount_and_the_years_stocks():
    simulation = _simulation("2026")
    assert simulation.calculate(AMOUNT, "2026-04")[0] == pytest.approx(52 * 91 / 12)
    assert simulation.calculate(ASSETS_TEST, "2026-04")[0]
    for variable, value in INPUTS.items():
        assert simulation.calculate(variable, "2026-04")[0] == value


def test_year_is_unchanged_after_month_and_aggregated_requests():
    simulation = _simulation("2026")
    simulation.calculate(AMOUNT, "2026-04")
    assert simulation.calculate_divide(AMOUNT, "2026-04")[0] == pytest.approx(
        52 * 91 / 12
    )
    assert simulation.calculate_add(AMOUNT, "2026")[0] == pytest.approx(52 * 91)
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * 91)


@pytest.mark.parametrize("variable", [AMOUNT, ASSETS_TEST])
def test_day_raises(variable):
    with pytest.raises(ValueError, match="must be computed for a whole year"):
        _simulation("2026").calculate(variable, "2026-04-01")


def test_every_variable_is_defined_by_year():
    variables = {
        name: variable
        for name, variable in NewZealandTaxBenefitSystem().variables.items()
        if name.startswith("accommodation_supplement_")
    }
    assert len(variables) == 12
    assert {variable.definition_period for variable in variables.values()} == {YEAR}
