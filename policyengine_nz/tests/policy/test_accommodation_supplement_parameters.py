"""Accommodation Supplement parameters in 2022-23, before the weekly-rate formula starts.

Social Security Act 2018, Schedule 4, Part 7, clauses 1 to 7, and Social
Security Regulations 2018, regulation 15(1), each as at 1 April 2022.
"""

import pytest

from policyengine_nz import NewZealandTaxBenefitSystem

CATEGORIES = ("single", "couple", "family_1_child", "family_2_plus_children")
CAPS = {
    "area_1": (165, 235, 235, 305),
    "area_2": (105, 155, 155, 220),
    "area_3": (80, 105, 105, 160),
    "area_4": (70, 80, 80, 120),
}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


@pytest.mark.parametrize("instant", ["2022-04-01", "2022-10-01", "2023-03-31"])
def test_caps_in_2022_23(system, instant):
    rates = system.parameters(instant).gov.msd.accommodation_supplement.payment_rates
    for area, caps in CAPS.items():
        for category, cap in zip(CATEGORIES, caps):
            assert rates.rates[area][category] == cap, (area, category)


@pytest.mark.parametrize("instant", ["2022-04-01", "2022-10-01", "2023-03-31"])
def test_cash_assets_limits_in_2022_23(system, instant):
    thresholds = system.parameters(
        instant
    ).gov.msd.accommodation_supplement.income_test.thresholds
    assert thresholds.cash_assets_limit_single == 8100
    assert thresholds.cash_assets_limit_couple == 16200
