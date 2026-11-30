"""Pin the first date of the KiwiSaver parameters added by the 2025 Budget Act.

The YAML tests check values from each start date onward. These tests check
the start dates themselves, so that moving one earlier fails.
"""

import math

import pytest

from policyengine_nz.system import NewZealandTaxBenefitSystem

RATES = (
    NewZealandTaxBenefitSystem().parameters.gov.ird.kiwisaver.contribution_rates.rates
)


def first_instant(parameter):
    return min(value.instant_str for value in parameter.values_list)


@pytest.mark.parametrize("name", ["employee_rate_reduction", "employer_rate_reduction"])
def test_rate_reduction_starts_1_april_2026(name):
    # Subpart 3B rate reductions apply to pay calculated on or after 1 April 2026.
    parameter = getattr(RATES, name)
    assert first_instant(parameter) == "2026-04-01"
    assert parameter("2026-04-01") == pytest.approx(0.03)


def test_income_threshold_applies_from_1_july_2025():
    threshold = RATES.government_contribution_income_threshold
    # No income test before the tax credit year starting 1 July 2025.
    for instant in ["2022-04-01", "2024-07-01", "2025-06-30"]:
        assert math.isinf(threshold(instant))
    for instant in ["2025-07-01", "2026-06-30", "2026-07-01"]:
        assert threshold(instant) == 180_000
