"""
Tests for NZ Superannuation over YEAR periods that do not start on 1 January.

The YAML test runner and situation dicts accept only calendar periods, so
these tests build the people from a situation dict and set the inputs for a
period such as 'year:2025-04' directly.

Period N is the tax year ending 31 March N. Each expected value is 52 times
the weekly rate in force on the period's first day, under Schedule 1 Part 1
clause 1(a), (b) and (c) of the New Zealand Superannuation and Retirement
Income Act 2001. Weekly rates in force from 1 April (living alone, not living
alone, partnered), as set by each Social Security (Rates of Benefits and
Allowances) Order:

- 2022: 538.24, 495.10, 408.66 (Order 2022, Schedule 1 Part 3)
- 2023: 578.67, 532.43, 439.79 (Order 2023, Schedule 1 Part 3)
- 2024: 606.67, 558.31, 461.41 (Order 2024, Schedule 1 Part 2)
- 2025: 627.14, 576.80, 476.47 (Order 2025, Schedule 2 Part 2)
- 2026: 647.37, 595.57, 492.14 (Order 2026, Schedule 1 Part 2)
"""

import numpy as np
import pytest
from policyengine_core.errors import ParameterNotFoundError
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

PEOPLE = ["living_alone", "not_living_alone", "partnered"]

CASES = [
    # 52 * 538.24, 52 * 495.10 and 52 * 408.66.
    pytest.param(
        "year:2022-04", [27988.48, 25745.20, 21250.32], id="starts_1_april_2022"
    ),
    # 52 * 578.67, 52 * 532.43 and 52 * 439.79.
    pytest.param(
        "year:2023-04", [30090.84, 27686.36, 22869.08], id="starts_1_april_2023"
    ),
    # 52 * 606.67, 52 * 558.31 and 52 * 461.41.
    pytest.param(
        "year:2024-04", [31546.84, 29032.12, 23993.32], id="starts_1_april_2024"
    ),
    # 52 * 627.14, 52 * 576.80 and 52 * 476.47.
    pytest.param(
        "year:2025-04", [32611.28, 29993.60, 24776.44], id="starts_1_april_2025"
    ),
    # 52 * 647.37, 52 * 595.57 and 52 * 492.14.
    pytest.param(
        "year:2026-04", [33663.24, 30969.64, 25591.28], id="starts_1_april_2026"
    ),
    # 1 January 2023 falls in the year to 31 March 2023.
    pytest.param("2023", [27988.48, 25745.20, 21250.32], id="period_2023"),
    # 1 January 2024 falls in the year to 31 March 2024.
    pytest.param("2024", [30090.84, 27686.36, 22869.08], id="period_2024"),
    # 1 January 2025 falls in the year to 31 March 2025.
    pytest.param("2025", [31546.84, 29032.12, 23993.32], id="period_2025"),
    # 1 January 2026 falls in the year to 31 March 2026.
    pytest.param("2026", [32611.28, 29993.60, 24776.44], id="period_2026"),
    # 1 January 2027 falls in the year to 31 March 2027.
    pytest.param("2027", [33663.24, 30969.64, 25591.28], id="period_2027"),
    # The last day of the 2024 rates.
    pytest.param(
        "year:2025-03-31", [31546.84, 29032.12, 23993.32], id="starts_31_march_2025"
    ),
    # A period that spans 1 April 2025 keeps its first day's rate.
    pytest.param(
        "year:2024-07", [31546.84, 29032.12, 23993.32], id="starts_1_july_2024"
    ),
]

# Weekly rates (living alone, not living alone, partnered) on 1 April and on
# the following 31 March.
RATE_DATES = [
    pytest.param("2022-04-01", [538.24, 495.10, 408.66], id="1_april_2022"),
    pytest.param("2023-03-31", [538.24, 495.10, 408.66], id="31_march_2023"),
    pytest.param("2023-04-01", [578.67, 532.43, 439.79], id="1_april_2023"),
    pytest.param("2024-03-31", [578.67, 532.43, 439.79], id="31_march_2024"),
    pytest.param("2024-04-01", [606.67, 558.31, 461.41], id="1_april_2024"),
    pytest.param("2025-03-31", [606.67, 558.31, 461.41], id="31_march_2025"),
    pytest.param("2025-04-01", [627.14, 576.80, 476.47], id="1_april_2025"),
    pytest.param("2026-03-31", [627.14, 576.80, 476.47], id="31_march_2026"),
    pytest.param("2026-04-01", [647.37, 595.57, 492.14], id="1_april_2026"),
    pytest.param("2027-03-31", [647.37, 595.57, 492.14], id="31_march_2027"),
]


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulation(system, period):
    situation = {
        "people": {person: {} for person in PEOPLE},
        "households": {"household": {"members": PEOPLE}},
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    simulation.set_input("age", period, np.array([65, 65, 65]))
    simulation.set_input("receiving_nz_super", period, np.array([True, True, True]))
    simulation.set_input("living_alone", period, np.array([True, False, False]))
    simulation.set_input("has_partner", period, np.array([False, False, True]))
    return simulation


def _nz_superannuation(system, period):
    return _simulation(system, period).calculate("nz_superannuation", period)


@pytest.mark.parametrize("period, expected", CASES)
def test_nz_superannuation_takes_the_first_days_rate(system, period, expected):
    result = _nz_superannuation(system, period)
    assert result.tolist() == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("instant, expected", RATE_DATES)
def test_rates_change_on_1_april(system, instant, expected):
    rates = system.parameters(instant).gov.msd.superannuation.payment_rates.rates
    result = [rates.single_living_alone, rates.single_sharing, rates.couple_each]
    assert result == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("period", ["2022", "year:2021-04", "year:2022-03-31"])
def test_periods_before_the_first_rate_raise(system, period):
    with pytest.raises(ParameterNotFoundError):
        _nz_superannuation(system, period)


def test_month_gives_a_twelfth_of_the_year(system):
    simulation = _simulation(system, "2026")
    month = simulation.calculate("nz_superannuation", "2026-01")
    expected = [32611.28 / 12, 29993.60 / 12, 24776.44 / 12]
    assert month.tolist() == pytest.approx(expected, abs=0.01)
