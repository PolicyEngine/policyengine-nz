"""Accommodation Supplement amounts and cash assets results by tax year.

Period N is the tax year ending 31 March N.
"""

import numpy as np
import pytest
from policyengine_core.periods import YEAR
from policyengine_core.simulations import SimulationBuilder
from policyengine_core.variables import QuantityType

from policyengine_nz import NewZealandTaxBenefitSystem

AMOUNT = "accommodation_supplement_before_abatement"
ASSETS_TEST = "accommodation_supplement_meets_cash_assets_test"
INPUTS = {
    "accommodation_supplement_area": 1,
    "accommodation_supplement_is_partnered": True,
    "accommodation_supplement_is_community_spouse": True,
    "accommodation_supplement_dependent_children": 3,
    "accommodation_supplement_excluded_children": 2,
    "accommodation_supplement_is_homeowner": True,
    "accommodation_supplement_is_specified_person": True,
    "accommodation_supplement_weekly_base_rate": 400.0,
    "accommodation_supplement_weekly_costs": 250.0,
    "accommodation_supplement_cash_assets": 16200.0,
}
# A homeowner with a $400 base rate and $250 of weekly costs gets
# 0.7 x (250 - 120) = 91 a week at the 30% threshold and
# 0.7 x (250 - 160) = 63 at the 40% threshold.
ORDINARY = {**INPUTS, "accommodation_supplement_is_specified_person": False}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulation(system, years, inputs=ORDINARY):
    simulation = SimulationBuilder().build_default_simulation(system, count=1)
    for year, changes in years.items():
        for variable, value in {**inputs, **changes}.items():
            simulation.set_input(variable, year, np.array([value]))
    return simulation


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
def test_amount_by_tax_year(system, year, weekly_rate):
    amount = _simulation(system, {year: {}}).calculate(AMOUNT, year)
    assert amount[0] == pytest.approx(52 * weekly_rate)


@pytest.mark.parametrize(
    ("year", "meets_test"),
    [("2022", False), ("2023", True), ("2024", True), ("2028", True)],
)
def test_cash_assets_result_by_tax_year(system, year, meets_test):
    result = _simulation(system, {year: {}}).calculate(ASSETS_TEST, year)
    assert result[0] == meets_test


# Period 2026 is the tax year to 31 March 2026 and period 2027 the year to
# 31 March 2027. A month reads the period with its calendar year, so March and
# April 2026 both read period 2026, and January 2027 reads period 2027.
@pytest.mark.parametrize(
    ("month", "weekly_rate", "costs", "meets_test"),
    [
        ("2026-03", 91, 250, True),
        ("2026-04", 91, 250, True),
        ("2026-12", 91, 250, True),
        ("2027-01", 105, 270, False),
        ("2027-04", 105, 270, False),
    ],
)
def test_month_reads_the_period_with_its_calendar_year(
    system, month, weekly_rate, costs, meets_test
):
    later = {
        "accommodation_supplement_weekly_costs": 270.0,
        "accommodation_supplement_cash_assets": 16201.0,
    }
    simulation = _simulation(system, {"2026": {}, "2027": later})
    amount = simulation.calculate(AMOUNT, month)
    assert amount[0] == pytest.approx(52 * weekly_rate / 12)
    assert simulation.calculate("accommodation_supplement_weekly_costs", month)[0] == (
        costs
    )
    assert simulation.calculate(ASSETS_TEST, month).tolist() == [meets_test]


@pytest.mark.parametrize(("variable", "value"), INPUTS.items())
def test_month_gives_the_years_value_of_each_input(system, variable, value):
    simulation = _simulation(system, {"2026": {}}, INPUTS)
    month = simulation.calculate(variable, "2026-04")
    assert month.tolist() == [value]
    assert month.dtype == simulation.calculate(variable, "2026").dtype


def test_year_is_unchanged_after_month_and_aggregated_requests(system):
    simulation = _simulation(system, {"2026": {}})
    simulation.calculate(AMOUNT, "2026-04")
    assert simulation.calculate_divide(AMOUNT, "2026-04")[0] == pytest.approx(
        52 * 91 / 12
    )
    assert simulation.calculate_add(AMOUNT, "2026")[0] == pytest.approx(52 * 91)
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * 91)


@pytest.mark.parametrize("variable", [AMOUNT, ASSETS_TEST])
def test_day_raises(system, variable):
    with pytest.raises(ValueError, match="must be computed for a whole year"):
        _simulation(system, {"2026": {}}).calculate(variable, "2026-04-01")


# Area 1, one counted child: the cap is 235 a week.
@pytest.mark.parametrize(
    ("variable", "value", "weekly_rate", "meets_test"),
    [
        ("accommodation_supplement_weekly_costs", np.nan, 0, True),
        ("accommodation_supplement_weekly_costs", np.inf, 235, True),
        ("accommodation_supplement_weekly_costs", -np.inf, 0, True),
        ("accommodation_supplement_weekly_base_rate", np.nan, 0, True),
        ("accommodation_supplement_weekly_base_rate", np.inf, 0, True),
        ("accommodation_supplement_weekly_base_rate", -np.inf, 0, True),
        ("accommodation_supplement_cash_assets", np.nan, 91, False),
        ("accommodation_supplement_cash_assets", np.inf, 91, False),
        ("accommodation_supplement_cash_assets", -np.inf, 91, False),
    ],
)
def test_missing_and_unbounded_inputs_give_finite_results(
    system, variable, value, weekly_rate, meets_test
):
    simulation = _simulation(system, {"2026": {variable: value}})
    assert simulation.calculate(AMOUNT, "2026")[0] == pytest.approx(52 * weekly_rate)
    assert simulation.calculate(ASSETS_TEST, "2026").tolist() == [meets_test]


def test_unbounded_costs_and_base_rate_give_no_supplement(system):
    unbounded = {
        "accommodation_supplement_weekly_costs": np.inf,
        "accommodation_supplement_weekly_base_rate": np.inf,
    }
    simulation = _simulation(system, {"2026": unbounded})
    assert simulation.calculate(AMOUNT, "2026")[0] == 0


def test_every_variable_is_annual_and_only_the_amount_is_a_flow(system):
    variables = {
        name: variable
        for name, variable in system.variables.items()
        if name.startswith("accommodation_supplement_")
    }
    assert set(variables) == {*INPUTS, AMOUNT, ASSETS_TEST}
    for name, variable in variables.items():
        assert variable.definition_period == YEAR, name
        flow = name == AMOUNT
        expected = QuantityType.FLOW if flow else QuantityType.STOCK
        assert variable.quantity_type == expected, name


# The documentation states the rules a caller needs to set the inputs.
@pytest.mark.parametrize(
    ("variable", "phrase"),
    [
        (AMOUNT, "52 times the weekly rate on 1 January of the period"),
        (AMOUNT, "the weeks from 2 to 31 March 2026"),
        ("accommodation_supplement_weekly_costs", "section 68(1)"),
        ("accommodation_supplement_weekly_costs", "the total of both members' costs"),
    ],
)
def test_documentation(system, variable, phrase):
    assert phrase in system.variables[variable].documentation
