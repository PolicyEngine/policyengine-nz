import numpy as np
import pytest
from policyengine_core.periods import instant
from policyengine_core.simulations import SimulationBuilder

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.variables.gov.ird.acc.acc_earners_levy import annual_maximum


# By April start year: the GST-inclusive rate, the earnings cap, whether Inland
# Revenue drops the fraction of a cent, and the maximum levy it publishes.
ACC_LEVY_BY_START_YEAR = {
    2021: (0.0139, 130_911, False, 1_819.66),
    2022: (0.0146, 136_544, False, 1_993.54),
    2023: (0.0153, 139_384, True, 2_132.57),
    2024: (0.0160, 142_283, True, 2_276.52),
    2025: (0.0167, 152_790, False, 2_551.59),
    2026: (0.0175, 156_641, False, 2_741.22),
    2027: (0.0183, 160_244, False, 2_932.47),
}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _levy(system, period, earnings, variable="employment_income"):
    simulation = SimulationBuilder().build_default_simulation(
        system, count=len(earnings)
    )
    simulation.set_input(variable, period, np.array(earnings, dtype=float))
    return simulation.calculate("acc_earners_levy", period)


@pytest.mark.parametrize("year", ACC_LEVY_BY_START_YEAR)
def test_acc_levy_april_transition(system, year):
    # All three parameters begin on 1 April 2021.
    acc = system.parameters.gov.ird.acc
    previous = ACC_LEVY_BY_START_YEAR.get(year - 1, (None, None, None, None))
    current = ACC_LEVY_BY_START_YEAR[year]
    for date, (rate, cap, truncated, _) in (
        (f"{year}-03-31", previous),
        (f"{year}-04-01", current),
    ):
        assert acc.earners_levy_rate(date) == rate, date
        assert acc.earners_levy_cap(date) == cap, date
        assert acc.earners_levy_maximum_truncated(date) is truncated, date


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize("year", ACC_LEVY_BY_START_YEAR)
def test_acc_levy_reaches_the_published_maximum_and_never_falls(system, year, variable):
    rate, cap, _, maximum = ACC_LEVY_BY_START_YEAR[year]
    below = cap - np.array([10, 1, 0.5, 0.25, 0.125, 0.03125])
    above = cap + np.array([0, 0.03125, 0.5, 1, cap])
    earnings = np.concatenate([below, above])
    levy = _levy(system, str(year + 1), earnings, variable)
    expected = np.where(earnings < cap, np.minimum(earnings * rate, maximum), maximum)
    assert levy.tolist() == pytest.approx(expected.tolist(), abs=0.001)
    assert (np.diff(levy) >= 0).all()


# Period 2026 at $0, $30,000, $100,000 and $200,000 of earnings. The 2025/26
# rate is 1.67% and the cap $152,790.
REFORMS = [
    pytest.param({"earners_levy_rate": 0}, [0, 0, 0, 0], id="zero_rate"),
    pytest.param({"earners_levy_cap": 0}, [0, 0, 0, 0], id="zero_cap"),
    # 2% of 30,000, 100,000 and 152,790.
    pytest.param({"earners_levy_rate": 0.02}, [0, 600, 2000, 3055.80], id="rate"),
    # 1.67% of 30,000, 100,000 and 100,000.
    pytest.param({"earners_levy_cap": 100_000}, [0, 501, 1670, 1670], id="cap"),
    # 1.67% of 30,000, 100,000 and 200,000.
    pytest.param({"earners_levy_cap": float("inf")}, [0, 501, 1670, 3340], id="no_cap"),
    pytest.param(
        {"earners_levy_rate": 0, "earners_levy_cap": float("inf")},
        [0, 0, 0, 0],
        id="zero_rate_and_no_cap",
    ),
    # 2.01% of 152,790 is 3,071.079, which rounds to 3,071.08.
    pytest.param(
        {"earners_levy_rate": 0.0201}, [0, 603, 2010, 3071.08], id="rounds_up"
    ),
    # The same product without its fraction of a cent.
    pytest.param(
        {"earners_levy_rate": 0.0201, "earners_levy_maximum_truncated": True},
        [0, 603, 2010, 3071.07],
        id="truncates",
    ),
    # 1.74% of 100,000 is 1,740 exactly, and slightly less in floating point.
    pytest.param(
        {
            "earners_levy_rate": 0.0174,
            "earners_levy_cap": 100_000,
            "earners_levy_maximum_truncated": True,
        },
        [0, 522, 1740, 1740],
        id="truncates_nothing_from_whole_cents",
    ),
]


def _reformed(changes):
    system = NewZealandTaxBenefitSystem()
    for name, value in changes.items():
        parameter = getattr(system.parameters.gov.ird.acc, name)
        parameter.update(
            start=instant("2025-04-01"), stop=instant("2026-03-31"), value=value
        )
    return system


@pytest.mark.parametrize("changes, expected", REFORMS)
def test_acc_levy_follows_a_reform(changes, expected):
    levy = _levy(_reformed(changes), "2026", [0, 30_000, 100_000, 200_000])
    assert levy.tolist() == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize(
    "rate, cap, truncated, expected",
    [
        # Exactly half a cent: 2,550.925.
        (0.0167, 152_750, False, 2_550.93),
        (0.0167, 152_750, True, 2_550.92),
        # Just below half a cent: 2,000.0049999998, 2,000.00499997 and 1,670.164996.
        (0.02, 100_000.24999999, False, 2_000.00),
        (0.02, 100_000.2499985, False, 2_000.00),
        (0.0167, 100_009.88, False, 1_670.16),
        # Just below a whole cent: 2,000.0099999998.
        (0.02, 100_000.49999999, True, 2_000.00),
        (0.02, 100_000.49999999, False, 2_000.01),
        # Whole cents and half cents that a floating-point product misses.
        (0.0174, 100_000, True, 1_740.00),
        (0.0169, 4_000_003_550, False, 67_600_060.00),
        (0.0192, 5_000_000_625, True, 96_000_012.00),
        (1e40, 1e-8, False, 1e32),
        (0, 152_790, False, 0),
        (0.0167, 0, False, 0),
        (0, float("inf"), False, 0),
        (float("inf"), 0, False, 0),
        (0.0167, float("inf"), False, float("inf")),
        (1e300, 1e300, False, float("inf")),
    ],
)
def test_annual_maximum(rate, cap, truncated, expected):
    assert annual_maximum(rate, cap, truncated) == expected


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize(
    "changes",
    [{}, {"earners_levy_rate": 0, "earners_levy_cap": float("inf")}],
    ids=["baseline", "zero_rate_and_no_cap"],
)
def test_missing_earnings_give_a_missing_levy(changes, variable):
    levy = _levy(_reformed(changes), "2026", [np.nan, 0], variable)
    assert np.isnan(levy[0])
    assert levy[1] == 0


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize(
    "changes, earnings, expected",
    [
        # Unbounded earnings: the maximum at the cap, and none at a zero rate.
        ({}, [np.inf, -np.inf], [2_551.59, 0]),
        (
            {"earners_levy_rate": 0, "earners_levy_cap": float("inf")},
            [np.inf, 200_000],
            [0, 0],
        ),
        # An unbounded rate: no levy on no earnings.
        ({"earners_levy_rate": float("inf")}, [0, 1], [0, np.inf]),
        # 1e40 times 1e-10 and 1e-8 fits in 32 bits, and 1e40 does not.
        (
            {"earners_levy_rate": 1e40, "earners_levy_cap": 1e-8},
            [0, 1e-10, 1e-8, 1],
            [0, 1e30, 1e32, 1e32],
        ),
        # Caps that 32-bit earnings can't hold, stored as 100,000.296875 and
        # 100,000.3515625. The maxima round up from 1,670.00501 and 1,670.005845.
        (
            {"earners_levy_cap": 100_000.3},
            [100_000, 100_000.3, 100_001],
            [1_670, 1_670.01, 1_670.01],
        ),
        (
            {"earners_levy_cap": 100_000.35},
            [100_000, 100_000.35, 100_001],
            [1_670, 1_670.01, 1_670.01],
        ),
    ],
)
def test_unbounded_extreme_and_fractional_values(changes, earnings, expected, variable):
    levy = _levy(_reformed(changes), "2026", earnings, variable)
    assert levy.tolist() == pytest.approx(expected, rel=1e-6)
