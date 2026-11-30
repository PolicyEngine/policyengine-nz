"""
Tests for NZ Superannuation over YEAR periods that do not start on 1 January.

The YAML test runner and situation dicts accept only calendar periods, so
these tests build the people from a situation dict and set the inputs for a
period such as 'year:2025-04' directly.

Each expected value is 52 times the weekly rates in Schedule 1 Part 1 clause
1(a), (b) and (c) of the New Zealand Superannuation and Retirement Income Act
2001, weighted by the calendar days before and after the 1 April adjustment.
Weekly rates in force from 1 April (living alone, not living alone,
partnered), as set by each Social Security (Rates of Benefits and Allowances)
Order:

- 2023: 578.67, 532.43, 439.79 (Order 2023, Schedule 1 Part 3)
- 2024: 606.67, 558.31, 461.41 (Order 2024, Schedule 1 Part 2)
- 2025: 627.14, 576.80, 476.47 (Order 2025, Schedule 2 Part 2)
- 2026: 647.37, 595.57, 492.14 (Order 2026, Schedule 1 Part 2)
"""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

PEOPLE = ["living_alone", "not_living_alone", "partnered"]

CASES = [
    # 1 April 2025 to 31 March 2026, all at the 2025 rates: 52 * 627.14,
    # 52 * 576.80 and 52 * 476.47.
    pytest.param(
        "year:2025-04",
        [32611.28, 29993.60, 24776.44],
        id="starts_1_april_2025",
    ),
    # 1 April 2026 to 31 March 2027, all at the 2026 rates: 52 * 647.37,
    # 52 * 595.57 and 52 * 492.14.
    pytest.param(
        "year:2026-04",
        [33663.24, 30969.64, 25591.28],
        id="starts_1_april_2026",
    ),
    # 1 July 2024 to 30 June 2025 (365 days): 274 days at the 2024 rates and
    # 91 days at the 2025 rates, e.g. 52 * (606.67 * 274 + 627.14 * 91) / 365.
    pytest.param(
        "year:2024-07",
        [31812.22, 29271.83, 24188.56],
        id="starts_1_july_2024",
    ),
    # A period starting 2 April runs to the next 1 April, so its last day
    # takes the following year's rate. 2 April 2025 to 1 April 2026 (365
    # days): 364 days at the 2025 rates and 1 day at the 2026 rates, e.g.
    # 52 * (627.14 * 364 + 647.37) / 365.
    pytest.param(
        "year:2025-04-02",
        [32614.16, 29996.27, 24778.67],
        id="starts_2_april_2025",
    ),
    # A period whose last day is 1 April. 2 April 2023 to 1 April 2024 (366
    # days, including 29 February 2024): 365 days at the 2023 rates and 1 day
    # at the 2024 rates, e.g. 52 * (578.67 * 365 + 606.67) / 366.
    pytest.param(
        "year:2023-04-02",
        [30094.82, 27690.04, 22872.15],
        id="ends_1_april_2024",
    ),
    # A period starting 31 March takes that day at the old rate and switches
    # on 1 April, so a 2025 rate dated a day early would change it.
    # 31 March 2025 to 30 March 2026 (365 days): 1 day at the 2024 rates and
    # 364 days at the 2025 rates, e.g. 52 * (606.67 + 627.14 * 364) / 365.
    pytest.param(
        "year:2025-03-31",
        [32608.36, 29990.97, 24774.29],
        id="starts_31_march_2025",
    ),
]

# Weekly rates (living alone, not living alone, partnered) on the last day
# before each 1 April adjustment and on 1 April itself.
RATE_DATES = [
    pytest.param("2025-03-31", [606.67, 558.31, 461.41], id="31_march_2025"),
    pytest.param("2025-04-01", [627.14, 576.80, 476.47], id="1_april_2025"),
    pytest.param("2026-03-31", [627.14, 576.80, 476.47], id="31_march_2026"),
    pytest.param("2026-04-01", [647.37, 595.57, 492.14], id="1_april_2026"),
]


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _nz_superannuation(system, period):
    situation = {
        "people": {person: {} for person in PEOPLE},
        "households": {"household": {"members": PEOPLE}},
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    simulation.set_input("age", period, np.array([65, 65, 65]))
    simulation.set_input("receiving_nz_super", period, np.array([True, True, True]))
    simulation.set_input("living_alone", period, np.array([True, False, False]))
    simulation.set_input("has_partner", period, np.array([False, False, True]))
    return simulation.calculate("nz_superannuation", period)


@pytest.mark.parametrize("period, expected", CASES)
def test_nz_superannuation_over_non_calendar_year(system, period, expected):
    result = _nz_superannuation(system, period)
    assert result.tolist() == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize("instant, expected", RATE_DATES)
def test_rates_change_on_1_april(system, instant, expected):
    rates = system.parameters(instant).gov.msd.superannuation.payment_rates.rates
    result = [rates.single_living_alone, rates.single_sharing, rates.couple_each]
    assert result == pytest.approx(expected, abs=0.001)
