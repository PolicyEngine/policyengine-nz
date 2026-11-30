"""Pin the Working for Families parameter dates and the tax-year reading.

The YAML tests check household results. These tests check the dates on which
each parameter changes, so that moving a row fails, and how a period maps to
a tax year.
"""

from functools import reduce

import pytest
from policyengine_core.periods import period as make_period
from policyengine_core.simulations import Simulation
from policyengine_nz.system import NewZealandTaxBenefitSystem

from policyengine_nz.working_for_families import daily_values, tax_year, tax_year_days

WFF = NewZealandTaxBenefitSystem().parameters.gov.ird.working_for_families


def parameter(path):
    return reduce(getattr, path.split("."), WFF)


def first_instant(leaf):
    return min(value.instant_str for value in leaf.values_list)


@pytest.mark.parametrize(
    "path,first",
    [
        ("family_tax_credit_rates.rates.eldest_child", "2021-04-01"),
        ("family_tax_credit_rates.rates.subsequent_child", "2021-04-01"),
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            "2021-04-01",
        ),
        ("family_tax_credit_income_test.thresholds.abatement_rate", "2021-04-01"),
        ("in_work_tax_credit.rates.base_rate", "2021-04-01"),
        ("in_work_tax_credit.rates.additional_child_rate", "2021-04-01"),
        ("best_start.rates.annual_rate", "2021-04-01"),
        ("best_start.eligibility.max_age_months", "2021-04-01"),
        ("best_start.income_test.threshold", "2021-04-01"),
        ("best_start.income_test.abatement_rate", "2021-04-01"),
        ("family_scheme_income.child_passive_income_exemption", "2021-04-01"),
        ("best_start.eligibility.eligible_by_birth_date", "2018-07-01"),
        ("best_start.income_test.first_year_exempt_by_birth_date", "2018-07-01"),
    ],
)
def test_first_value_date(path, first):
    # Values start with the 2021-22 tax year; birth-date rules start with the
    # 1 July 2018 cohort (section MG 1(1)(d)).
    assert first_instant(parameter(path)) == first


@pytest.mark.parametrize(
    "path,before,old,on,new",
    [
        # Section MD 3(4): 2021 Act s 10, then Orders SL 2022/296, 2023/288, 2025/260.
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2022-03-31",
            5878,
            "2022-04-01",
            6642,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2023-03-31",
            6642,
            "2023-04-01",
            7121,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2024-03-31",
            7121,
            "2024-04-01",
            7524,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            "2026-03-31",
            7524,
            "2026-04-01",
            7921,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2022-03-31",
            4745,
            "2022-04-01",
            5412,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2023-03-31",
            5412,
            "2023-04-01",
            5802,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2024-03-31",
            5802,
            "2024-04-01",
            6130,
        ),
        (
            "family_tax_credit_rates.rates.subsequent_child",
            "2026-03-31",
            6130,
            "2026-04-01",
            6454,
        ),
        # Section MD 13(3)(a): 2021 Act s 11 (rate), 2025 Act s 7.
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            "2022-03-31",
            0.25,
            "2022-04-01",
            0.27,
        ),
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            "2026-03-31",
            0.27,
            "2026-04-01",
            0.275,
        ),
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            "2026-03-31",
            42700,
            "2026-04-01",
            44900,
        ),
        # Section MD 10(3)(a): 2024 Act s 27; 2026 Act s 105(1), then s 105(2).
        ("in_work_tax_credit.rates.base_rate", "2024-07-30", 3770, "2024-07-31", 5070),
        ("in_work_tax_credit.rates.base_rate", "2026-03-31", 5070, "2026-04-01", 7670),
        ("in_work_tax_credit.rates.base_rate", "2027-03-31", 7670, "2027-04-01", 5070),
        # Section MG 2: 2021 Act s 14, then Orders SL 2022/296, 2023/288, 2025/260.
        ("best_start.rates.annual_rate", "2022-03-31", 3120, "2022-04-01", 3388),
        ("best_start.rates.annual_rate", "2023-03-31", 3388, "2023-04-01", 3632),
        ("best_start.rates.annual_rate", "2024-03-31", 3632, "2024-04-01", 3838),
        ("best_start.rates.annual_rate", "2026-03-31", 3838, "2026-04-01", 4041),
    ],
)
def test_value_changes_on_date(path, before, old, on, new):
    leaf = parameter(path)
    assert leaf(before) == pytest.approx(old)
    assert leaf(on) == pytest.approx(new)


def test_best_start_birth_date_rules():
    eligible = parameter("best_start.eligibility.eligible_by_birth_date")
    exempt = parameter("best_start.income_test.first_year_exempt_by_birth_date")
    # Section MG 1(1)(d): born on or after 1 July 2018.
    assert eligible("2018-06-30") is None
    assert eligible("2018-07-01")
    # Section MG 3(2)(b)(i), as amended by the 2025 Act s 8.
    assert exempt("2026-03-31")
    assert not exempt("2026-04-01")


def test_a_bare_year_is_the_tax_year_ending_that_march():
    assert [str(day) for day in tax_year(make_period("2025"))] == [
        "2024-04-01",
        "2025-04-01",
    ]


@pytest.mark.parametrize(
    "label", ["year:2024-04", "year:2024-05", "year:2024-07", "day:2025-01-02"]
)
def test_periods_that_do_not_start_on_1_january_raise(label):
    with pytest.raises(ValueError):
        tax_year(make_period(label))


def test_tax_years_before_2021_22_raise():
    days = tax_year_days(make_period("2021"))
    with pytest.raises(ValueError):
        daily_values(parameter("family_tax_credit_rates.rates.eldest_child"), days)


def _two_children(period):
    return {
        "people": {
            "parent": {"age": {period: 35}, "employment_income": {period: 30_000}},
            "child1": {"age": {period: 8}},
            "child2": {"age": {period: 12}},
        },
        "tax_units": {
            "unit": {"primaries": ["parent"], "dependents": ["child1", "child2"]}
        },
        "benefit_units": {
            "bu": {"adults": ["parent"], "children": ["child1", "child2"]}
        },
        "families": {
            "family": {"parents": ["parent"], "children": ["child1", "child2"]}
        },
        "households": {"hh": {"members": ["parent", "child1", "child2"]}},
    }


def test_reform_dated_1_january_changes_the_last_90_days():
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.ird.working_for_families.family_tax_credit_rates.rates
    rates.eldest_child.update(start="2025-01-01", value=8_524)
    simulation = Simulation(tax_benefit_system=system, situation=_two_children("2025"))
    # 1 January to 31 March 2025 are the last 90 days of tax year 2024-25.
    ftc = simulation.calculate("family_tax_credit", "2025")[0]
    assert ftc == pytest.approx(7_524 + 6_130 + 1_000 * 90 / 365, abs=0.001)
