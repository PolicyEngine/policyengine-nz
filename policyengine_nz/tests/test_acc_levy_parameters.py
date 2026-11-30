import pytest
from policyengine_nz import NewZealandTaxBenefitSystem


# GST-inclusive rate, earnings cap and maximum levy by April start year.
ACC_LEVY_BY_START_YEAR = {
    2021: (0.0139, 130_911, 1_819.66),
    2022: (0.0146, 136_544, 1_993.54),
    2023: (0.0153, 139_384, 2_132.57),
    2024: (0.0160, 142_283, 2_276.52),
    2025: (0.0167, 152_790, 2_551.59),
    2026: (0.0175, 156_641, 2_741.22),
    2027: (0.0183, 160_244, 2_932.47),
}


@pytest.fixture(scope="module")
def acc_parameters():
    return NewZealandTaxBenefitSystem().parameters.gov.ird.acc


@pytest.mark.parametrize("year", ACC_LEVY_BY_START_YEAR)
def test_acc_levy_april_transition(acc_parameters, year):
    # All three parameters begin on 1 April 2021.
    previous = ACC_LEVY_BY_START_YEAR.get(year - 1, (None, None, None))
    current = ACC_LEVY_BY_START_YEAR[year]
    for date, (rate, cap, maximum) in (
        (f"{year}-03-31", previous),
        (f"{year}-04-01", current),
    ):
        assert acc_parameters.earners_levy_rate(date) == rate, date
        assert acc_parameters.earners_levy_cap(date) == cap, date
        assert acc_parameters.earners_levy_maximum(date) == maximum, date
