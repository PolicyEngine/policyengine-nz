"""Accommodation Supplement parameters before, at and after their start dates.

Social Security Act 2018, Schedule 4, Part 7, clauses 1 to 7, and Social
Security Regulations 2018, regulation 15(1), each as at 1 April 2022. Social
Security (Jobseeker Support and Accommodation Supplement) Amendment Act 2026,
section 15, for the homeowner shares from 1 April 2027.
"""

import pytest
from policyengine_core.errors import ParameterNotFoundError

from policyengine_nz import NewZealandTaxBenefitSystem

CATEGORIES = ("single", "couple", "family_1_child", "family_2_plus_children")
CAPS = {
    "area_1": (165, 235, 235, 305),
    "area_2": (105, 155, 155, 220),
    "area_3": (80, 105, 105, 160),
    "area_4": (70, 80, 80, 120),
}

# Each threshold's values, with the date each one starts.
THRESHOLDS = {
    "cash_assets_limit_single": [("2022-04-01", 8100)],
    "cash_assets_limit_couple": [("2022-04-01", 16200)],
    "rent_or_board_base_rate_share": [("2023-04-01", 0.25)],
    "homeowner_base_rate_share": [("2023-04-01", 0.30), ("2027-04-01", 0.40)],
    "specified_person_homeowner_base_rate_share": [("2027-04-01", 0.30)],
    "subsidy_rate": [("2023-04-01", 0.70)],
}

# The days before, on and after each 1 April the model covers, and a day in
# the middle of each tax year.
DATES = [
    f"{year}-{day}"
    for year in range(2022, 2031)
    for day in ("03-31", "04-01", "04-02", "10-01")
]


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


@pytest.mark.parametrize("date", [date for date in DATES if date >= "2022-04-01"])
def test_caps(system, date):
    rates = system.parameters(date).gov.msd.accommodation_supplement.payment_rates
    for area, caps in CAPS.items():
        for category, cap in zip(CATEGORIES, caps):
            assert rates.rates[area][category] == cap, (area, category)


@pytest.mark.parametrize("area", CAPS)
@pytest.mark.parametrize("category", CATEGORIES)
def test_caps_start_on_1_april_2022(system, area, category):
    rates = system.parameters.gov.msd.accommodation_supplement.payment_rates.rates
    assert rates.children[area].children[category]("2022-03-31") is None


@pytest.mark.parametrize("name", THRESHOLDS)
def test_thresholds(system, name):
    income_test = system.parameters.gov.msd.accommodation_supplement.income_test
    parameter = income_test.thresholds.children[name]
    for date in DATES:
        expected = None
        for start, value in THRESHOLDS[name]:
            expected = value if date >= start else expected
        assert parameter(date) == expected, date


def test_reading_every_parameter_before_2022_raises(system):
    node = system.parameters("2022-03-31").gov.msd.accommodation_supplement
    with pytest.raises(ParameterNotFoundError):
        node.payment_rates.rates.area_1.single
