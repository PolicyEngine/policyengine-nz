"""
Tests for NZ Superannuation periods, rates, eligibility rows and reforms.

The YAML test runner and situation dicts accept only calendar periods, so
these tests build the people from a situation dict and set the inputs for a
period such as 'year:2025-04' directly.

Each expected value is 52 times the weekly rate in force on the period's start
date, under Schedule 1 Part 1 clause 1(a), (b) and (c) of the New Zealand
Superannuation and Retirement Income Act 2001. A bare year N starts on 1
January N and stands for the tax year ending 31 March N. Weekly rates in force from 1 April (living alone, not living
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
from policyengine_core.periods import instant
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
    # A period that spans 1 April 2025 keeps its start date's rate.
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
def test_nz_superannuation_takes_the_start_dates_rate(system, period, expected):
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


@pytest.mark.parametrize(
    "group, name, value",
    [
        pytest.param("rates", "single_living_alone", 538.24, id="living_alone"),
        pytest.param("rates", "single_sharing", 495.10, id="sharing"),
        pytest.param("rates", "couple_each", 408.66, id="couple_each"),
        pytest.param("rates", "couple_combined", 817.32, id="couple_combined"),
        # Sections 7(1), 8(2)(a) and 8(3).
        pytest.param("eligibility", "age_threshold", 65, id="age"),
        pytest.param("eligibility", "residency_years", 10, id="residence"),
        pytest.param("eligibility", "residency_years_after_50", 5, id="after_50"),
    ],
)
def test_each_series_starts_on_1_april_2022(system, group, name, value):
    parameter = getattr(
        system.parameters.gov.msd.superannuation.payment_rates, group
    ).children[name]
    assert parameter("2022-04-01") == value
    assert min(row.instant_str for row in parameter.values_list) == "2022-04-01"
    with pytest.raises(ParameterNotFoundError):
        getattr(
            getattr(
                system.parameters("2022-03-31").gov.msd.superannuation.payment_rates,
                group,
            ),
            name,
        )


@pytest.mark.parametrize("year", [2022, 2023, 2024, 2025, 2026])
def test_eligibility_rows(system, year):
    p = system.parameters(f"{year}-04-01").gov.msd.superannuation.payment_rates
    assert p.eligibility.age_threshold == 65
    assert p.eligibility.residency_years == 10
    assert p.eligibility.residency_years_after_50 == 5


@pytest.mark.parametrize("year", [2022, 2023, 2024, 2025, 2026])
def test_couple_combined_is_twice_couple_each(system, year):
    rates = system.parameters(f"{year}-04-01").gov.msd.superannuation.payment_rates
    assert rates.rates.couple_combined == pytest.approx(2 * rates.rates.couple_each)


# Living alone, sharing and partnered people at each of these ages.
AGES = [64, 65, 66, 67]


def _reformed(group, name, value, start, stop):
    system = NewZealandTaxBenefitSystem()
    rates = getattr(system.parameters.gov.msd.superannuation.payment_rates, group)
    rates.children[name].update(
        start=instant(start), stop=instant(stop) if stop else None, value=value
    )
    system._parameters_at_instant_cache = {}
    return system


@pytest.mark.parametrize("threshold", [64, 65, 66, 67, 70])
@pytest.mark.parametrize("position, rate", [(0, 627.14), (1, 576.80), (2, 476.47)])
def test_amount_follows_a_reformed_age_threshold(position, rate, threshold):
    system = _reformed("eligibility", "age_threshold", threshold, "2025-04-01", None)
    for age in AGES:
        simulation = _simulation(system, "2026")
        simulation.set_input("age", "2026", np.array([age] * 3))
        expected = 52 * rate if age >= threshold else 0
        amount = simulation.calculate("nz_superannuation", "2026")[position]
        assert amount == pytest.approx(expected, abs=0.01), age


# A bare 2026 starts on 1 January 2026 and year:2025-04 on 1 April 2025, so a
# living-alone rate of 700 applies to each label only when it is in force on
# that label's start date.
@pytest.mark.parametrize(
    "start, stop, bare_year, shifted_year",
    [
        pytest.param("2025-04-01", "2026-03-31", 36400, 36400, id="whole_tax_year"),
        pytest.param("2025-04-01", "2025-04-01", 32611.28, 36400, id="1_april_only"),
        pytest.param("2025-07-01", "2026-03-31", 36400, 32611.28, id="from_july"),
        pytest.param("2026-01-01", "2026-01-01", 36400, 32611.28, id="1_january"),
        pytest.param("2026-02-01", "2026-03-31", 32611.28, 32611.28, id="february"),
    ],
)
def test_reform_applies_on_the_start_date_of_each_label(
    start, stop, bare_year, shifted_year
):
    system = _reformed("rates", "single_living_alone", 700, start, stop)
    result = [
        _nz_superannuation(system, period)[0] for period in ("2026", "year:2025-04")
    ]
    assert result == pytest.approx([bare_year, shifted_year], abs=0.01)


def test_documentation_states_the_start_date_rule(system):
    documentation = system.variables["nz_superannuation"].documentation
    assert "in force on the period's start date" in documentation
    assert "A bare year N starts on 1 January N" in documentation


def test_month_gives_a_twelfth_of_the_year(system):
    simulation = _simulation(system, "2026")
    month = simulation.calculate("nz_superannuation", "2026-01")
    expected = [32611.28 / 12, 29993.60 / 12, 24776.44 / 12]
    assert month.tolist() == pytest.approx(expected, abs=0.01)
