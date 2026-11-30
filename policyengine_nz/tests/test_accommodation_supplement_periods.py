"""Accommodation Supplement weekly rates and cash assets tests use one day."""

import numpy as np
import pytest
from policyengine_core.errors import PeriodMismatchError, SituationParsingError
from policyengine_core.periods import period
from policyengine_core.simulations import Simulation, SimulationBuilder

from policyengine_nz import NewZealandTaxBenefitSystem

DAY = "2026-04-01"
ASSETS = "accommodation_supplement_cash_assets"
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
    simulation.set_input(ASSETS, DAY, np.array([5000.0]))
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


@pytest.mark.parametrize("variable", FORMULA_VARIABLES)
def test_refused_add_does_not_allow_monthly_calculation(variable):
    simulation = _simulation()
    with pytest.raises(ValueError, match="Aggregation is undefined"):
        simulation.calculate_add(variable, "2026-04")
    assert not simulation.get_known_periods(variable)
    with pytest.raises(ValueError, match="evaluate it for a day"):
        simulation.calculate(variable, "2026-04")


@pytest.mark.parametrize("variable", FORMULA_VARIABLES)
def test_add_refuses_single_day(variable):
    with pytest.raises(ValueError, match="Aggregation is undefined"):
        _simulation().calculate_add(variable, DAY)


@pytest.mark.parametrize("variable", FORMULA_VARIABLES)
@pytest.mark.parametrize("requested_period", [DAY, "2026-04"])
def test_divide_refuses_day_variables(variable, requested_period):
    with pytest.raises(ValueError, match="only variables defined yearly"):
        _simulation().calculate_divide(variable, requested_period)


@pytest.mark.parametrize("variable", FORMULA_VARIABLES)
@pytest.mark.parametrize("requested_period", ["2026-04", "day:2026-04-01:2"])
def test_invalid_period_raises_even_with_cached_value(variable, requested_period):
    simulation = _simulation()
    requested_period = period(requested_period)
    simulation.get_holder(variable).put_in_cache(np.array([1]), requested_period)
    with pytest.raises(ValueError, match="evaluate it for a day"):
        simulation.calculate(variable, requested_period)


@pytest.mark.parametrize(
    ("variable", "year", "day_before", "default"),
    [
        (FORMULA_VARIABLES[0], "2023", "2023-03-31", 0),
        (FORMULA_VARIABLES[1], "2022", "2022-03-31", False),
    ],
)
def test_first_formula_year_raises_and_prior_day_returns_default(
    variable, year, day_before, default
):
    simulation = _simulation()
    with pytest.raises(ValueError, match="evaluate it for a day"):
        simulation.calculate(variable, year)
    assert simulation.calculate(variable, day_before)[0] == default


@pytest.mark.parametrize("input_period", ["2026-04", "day:2026-04-01:2"])
def test_wrong_period_cash_assets_input_does_not_carry_over(input_period):
    simulation = SimulationBuilder().build_default_simulation(
        NewZealandTaxBenefitSystem()
    )
    with pytest.raises(PeriodMismatchError, match="Set .* for a single day"):
        simulation.set_input(ASSETS, input_period, np.array([1000.0]))
    assert simulation.start_instant is None
    assert not simulation.get_known_periods(ASSETS)
    assert not simulation.calculate(FORMULA_VARIABLES[1], DAY)[0]


def test_monthly_cash_assets_input_in_situation_raises():
    situation = {"people": {"applicant": {ASSETS: {"2026-04": 1000}}}}
    with pytest.raises(SituationParsingError, match="Set .* for a single day"):
        Simulation(situation=situation, tax_benefit_system=NewZealandTaxBenefitSystem())
