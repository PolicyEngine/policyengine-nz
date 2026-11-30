import numpy as np
import pytest
from policyengine_core.periods import instant
from policyengine_core.simulations import SimulationBuilder

from policyengine_nz import NewZealandTaxBenefitSystem


# By April start year: the GST-inclusive rate, the earnings cap and the maximum
# levy that Inland Revenue publishes in whole cents.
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
    # Both parameters begin on 1 April 2021.
    acc = system.parameters.gov.ird.acc
    previous = ACC_LEVY_BY_START_YEAR.get(year - 1, (None, None, None))
    current = ACC_LEVY_BY_START_YEAR[year]
    for date, (rate, cap, _) in (
        (f"{year}-03-31", previous),
        (f"{year}-04-01", current),
    ):
        assert acc.earners_levy_rate(date) == rate, date
        assert acc.earners_levy_cap(date) == cap, date


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize("year", ACC_LEVY_BY_START_YEAR)
def test_acc_levy_stays_within_a_cent_of_the_maximum_and_never_falls(
    system, year, variable
):
    rate, cap, maximum = ACC_LEVY_BY_START_YEAR[year]
    below = cap - np.array([10, 1, 0.5, 0.25, 0.125, 0.03125])
    above = cap + np.array([0, 0.03125, 0.5, 1, cap])
    earnings = np.concatenate([below, above])
    levy = _levy(system, str(year + 1), earnings, variable)
    expected = rate * np.minimum(earnings, cap)
    assert levy.tolist() == pytest.approx(expected.tolist(), abs=0.001)
    assert (np.diff(levy) >= 0).all()
    assert levy[len(below) :].tolist() == pytest.approx(
        [maximum] * len(above), abs=0.009
    )


# Small and fractional earnings, on both paths. Earnings and levy are stored at
# float32 precision, and the levy is the product without rounding, so it is
# within one float32 step of it.
@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize("year", ACC_LEVY_BY_START_YEAR)
def test_small_and_fractional_earnings_are_not_rounded(system, year, variable):
    rate, _, _ = ACC_LEVY_BY_START_YEAR[year]
    earnings = [0.001, 0.005, 0.0099, 0.5, 0.99, 1.005, 10.125, 60, 99.99, 100.125]
    earnings += [999.375, 1_234.565, 47_999.63, 100_000.05]
    stored = np.array(earnings, dtype=np.float32)
    simulation = SimulationBuilder().build_default_simulation(
        system, count=len(earnings)
    )
    simulation.set_input(variable, str(year + 1), np.array(earnings))
    liable = simulation.calculate("acc_liable_income", str(year + 1))
    assert liable.tolist() == stored.tolist()
    levy = simulation.calculate("acc_earners_levy", str(year + 1))
    expected = (stored.astype(float) * rate).astype(np.float32)
    assert (np.abs(levy - expected) <= np.spacing(expected)).all()


# Schedule 4 clause 16 charges the prescribed rate, $1.52 per $100 in 2026/27
# before 15% GST. The model uses the 1.75% that Inland Revenue publishes.
@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
def test_the_levy_uses_inland_revenues_rate(system, variable):
    levy = _levy(system, "2027", [100_000], variable)
    assert levy.tolist() == pytest.approx([1_750], abs=0.001)
    assert 100_000 / 100 * 1.52 * 1.15 == pytest.approx(1_748)


@pytest.mark.parametrize(
    "phrase",
    [
        "Annual estimate",
        "rate Inland Revenue publishes for the tax year",
        "without rounding",
        "Schedule 4 clause 16 charges the prescribed rate",
        "this estimate is $1,750 and the prescribed rate plus GST gives $1,748",
        "Under clause 19, a qualifying individual's levy equals the PAYE deductions",
        "which this variable does not compute",
    ],
)
def test_documentation_states_what_the_estimate_is(system, phrase):
    assert phrase in system.variables["acc_earners_levy"].documentation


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
    # 2.01% of 30,000, 100,000 and 100,025.
    pytest.param(
        {"earners_levy_rate": 0.0201, "earners_levy_cap": 100_025},
        [0, 603, 2010, 2010.5025],
        id="rate_and_cap",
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


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
@pytest.mark.parametrize("changes, expected", REFORMS)
def test_acc_levy_follows_a_reform(changes, expected, variable):
    earnings = [0, 30_000, 100_000, 200_000]
    levy = _levy(_reformed(changes), "2026", earnings, variable)
    assert levy.tolist() == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("variable", ["employment_income", "acc_liable_income"])
def test_negative_missing_and_unbounded_earnings(system, variable):
    earnings = [-np.inf, -500, -0.01, np.nan, np.inf]
    levy = _levy(system, "2026", earnings, variable)
    # 1.67% of the 152,790 cap.
    expected = [0, 0, 0, np.nan, 2_551.593]
    assert levy.tolist() == pytest.approx(expected, abs=0.001, nan_ok=True)
