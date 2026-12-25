"""Tests for Paid Parental Leave (Parental Leave and Employment Protection Act 1987 Part 7A).

The expected figures are worked by hand from the Act and from the weekly rates
and examples that Inland Revenue publishes. 2027 is the tax year from 1 April
2026 to 31 March 2027.
"""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem

SYSTEM = NewZealandTaxBenefitSystem()
AMOUNT = "paid_parental_leave"
RATE = "paid_parental_leave_weekly_rate"
SHORT_NAMES = {
    "eligible": "paid_parental_leave_eligible",
    "ordinary": "paid_parental_leave_ordinary_weekly_pay",
    "average": "paid_parental_leave_average_weekly_earnings",
    "net": "paid_parental_leave_self_employed_average_weekly_income",
    "weeks": "paid_parental_leave_weeks_taken",
    "before_july": "paid_parental_leave_weeks_before_july",
    "rate": RATE,
    "wages": "employment_income",
}


def person(period=2027, **inputs):
    """An eligible person with 26 weeks of leave, unless the inputs differ."""
    inputs = {"eligible": True, "weeks": 26, **inputs}
    return {
        SHORT_NAMES[name]: {str(period): value}
        for name, value in inputs.items()
        if value is not None
    }


def simulate(*people, couple=False):
    situation = {"people": {f"p{i}": inputs for i, inputs in enumerate(people)}}
    if couple:
        situation["benefit_units"] = {"unit": {"adults": list(situation["people"])}}
    return Simulation(tax_benefit_system=SYSTEM, situation=situation)


def paid(*people, period=2027, variable=AMOUNT, couple=False):
    return simulate(*people, couple=couple).calculate(variable, period).tolist()


def cents(expected):
    return pytest.approx(expected, abs=0.005)


# Inputs, weekly rate from 1 July 2026 and amount in 2026-27.
CLAIMS = {
    # Inland Revenue's three examples.
    "Hannah": (dict(ordinary=1_100, average=1_037.69), 811.05, 21_087.30),
    "Huia": (dict(net=43_600 / 52), 811.05, 21_087.30),
    "Olivia": (dict(net=0), 239.50, 6_227.00),
    # An employee has the greater of the two figures.
    "ordinary pay is more": (dict(ordinary=700, average=500), 700, 18_200.00),
    "average is more": (dict(ordinary=500, average=700), 700, 18_200.00),
    "average only": (dict(average=600), 600, 15_600.00),
    "no pay in the job": (dict(ordinary=0), 0, 0),
    # 28,600 / 52 = $550 a week is not the pay before the leave.
    "wages of the year": (dict(ordinary=1_100, wages=28_600), 811.05, 21_087.30),
    # A self-employed person has at least the minimum.
    "self-employed, $100": (dict(net=100), 239.50, 6_227.00),
    "self-employed, $500": (dict(net=500), 500, 13_000.00),
    # Both kinds of work: the minimum, then the sum, then the maximum once.
    "both, over the maximum": (dict(ordinary=500, net=500), 811.05, 21_087.30),
    "both, with a loss": (dict(ordinary=300, net=0), 539.50, 14_027.00),
    # Weeks.
    "12 weeks": (dict(ordinary=1_000, weeks=12), 811.05, 9_732.60),
    "half a week": (dict(ordinary=700, weeks=0.5), 700, 350.00),
    "40 weeks count as 26": (dict(ordinary=1_000, weeks=40), 811.05, 21_087.30),
    "0 weeks": (dict(ordinary=1_000, weeks=0), 811.05, 0),
    # Leave from 1 April to 29 September 2026: 13 weeks at the rates of 1 July
    # 2025 ($788.66 and $235.00), and 13 at those of 1 July 2026.
    "over 1 July, $1,000": (dict(ordinary=1_000, before_july=13), 811.05, 20_796.23),
    "over 1 July, $800": (dict(ordinary=800, before_july=13), 800, 20_652.58),
    "over 1 July, minimum": (dict(net=100, before_july=13), 239.50, 6_168.50),
    # The cut to 26 weeks comes off the weeks from 1 July.
    "over 1 July, 40 weeks": (
        dict(ordinary=1_000, before_july=13, weeks=40),
        811.05,
        20_796.23,
    ),
    # Nothing is checked or paid for a person who is not eligible.
    "not eligible": (dict(eligible=False, ordinary=1_000), 0, 0),
    "not eligible, by default": (dict(eligible=None, ordinary=1_000), 0, 0),
    "not eligible, bad inputs": (
        dict(eligible=False, ordinary=-10, average=np.inf, weeks=-2, before_july=99),
        0,
        0,
    ),
    "not eligible, no inputs": (dict(eligible=False, weeks=None), 0, 0),
}


@pytest.mark.parametrize("case", CLAIMS)
def test_claim(case):
    inputs, rate, amount = CLAIMS[case]
    sim = simulate(person(**inputs))
    assert sim.calculate(AMOUNT, 2027)[0] == cents(amount)
    assert sim.calculate(RATE, 2027)[0] == cents(rate)


def test_people_do_not_affect_each_other():
    people = [person(**inputs) for inputs, _, _ in CLAIMS.values()]
    amounts = [amount for _, _, amount in CLAIMS.values()]
    assert paid(*people) == cents(amounts)
    assert paid(*people[::-1]) == cents(amounts[::-1])


# 26 weeks at the maximum and at the self-employed minimum. No rates are held
# for before July 2022, and the rates of 1 July 2026 go on after June 2027.
@pytest.mark.parametrize(
    "period, maximum, minimum",
    [
        (2023, 0, 0),
        (2024, 18_516.42, 5_902.00),
        (2025, 19_626.62, 6_019.00),
        (2026, 20_505.16, 6_110.00),
        (2027, 21_087.30, 6_227.00),
        (2028, 21_087.30, 6_227.00),
    ],
)
def test_rates_of_each_year(period, maximum, minimum):
    people = person(period, ordinary=1_000), person(period, net=0)
    assert paid(*people, period=period) == cents([maximum, minimum])


def test_first_year_over_1_july():
    # 13 x 661.12 + 13 x 712.17 and 13 x 212 + 13 x 227.
    people = (
        person(2024, ordinary=1_000, before_july=13),
        person(2024, net=0, before_july=13),
    )
    assert paid(*people, period=2024) == cents([17_852.77, 5_707.00])


def test_claim_over_31_march():
    # Leave from 31 December 2025 to 30 June 2026: 13 weeks in each tax year,
    # all at $788.66. Nothing carries over to 2028.
    first = person(2026, ordinary=1_000, weeks=13)
    second = person(2027, ordinary=1_000, weeks=13, before_july=13)
    sim = simulate({name: {**first.get(name, {}), **second[name]} for name in second})
    amounts = [sim.calculate(AMOUNT, period)[0] for period in (2026, 2027, 2028)]
    assert amounts == cents([10_252.58, 10_252.58, 0])


@pytest.mark.parametrize(
    "first, partner, couple, amounts",
    [
        (16, dict(ordinary=600, weeks=10), True, [12_976.80, 6_000.00]),
        # Four weeks are lost, as in Inland Revenue's Annabelle and Jake.
        (12, dict(ordinary=600, weeks=10), True, [9_732.60, 6_000.00]),
        (16, dict(net=100, weeks=10), True, [12_976.80, 2_395.00]),
        # Weeks of a partner who is not eligible do not count.
        (26, dict(eligible=False, ordinary=600, weeks=10), True, [21_087.30, 0]),
        # Without a given unit the model does not know who the partner is.
        (26, dict(ordinary=600, weeks=10), False, [21_087.30, 6_000.00]),
    ],
)
def test_two_parents(first, partner, couple, amounts):
    people = person(ordinary=1_000, weeks=first), person(**partner)
    assert paid(*people, couple=couple) == cents(amounts)
    assert paid(*people[::-1], couple=couple) == cents(amounts[::-1])


def test_two_parents_have_26_weeks_together():
    people = person(ordinary=1_000, weeks=26), person(ordinary=600, weeks=10)
    with pytest.raises(ValueError, match="come off the first parent's weeks"):
        paid(*people, couple=True)


def test_parts_of_weeks_can_add_up_to_26():
    # 149 and 33 days are 26 weeks, but a little more in 32 bits.
    people = (
        person(ordinary=700, weeks=149 / 7),
        person(ordinary=700, weeks=33 / 7),
    )
    assert paid(*people, couple=True) == cents([14_900.00, 3_300.00])


@pytest.mark.parametrize(
    "inputs, message",
    [
        # Wages of the tax year do not stand in for the pay before the leave.
        (dict(wages=80_000), "at least one of paid_parental_leave_ordinary"),
        (dict(ordinary=1_000, weeks=None), "needs paid_parental_leave_weeks_taken"),
        (dict(ordinary=-10), "ordinary_weekly_pay must be a finite"),
        # Core itself refuses an input that is not a number, and names it.
        (dict(ordinary=np.nan), "ordinary_weekly_pay"),
        (dict(average=np.inf), "average_weekly_earnings must be a finite"),
        (dict(net=-500), "average_weekly_income must .* Enter 0 for a loss"),
        (dict(ordinary=1_000, weeks=-2), "weeks_taken must be a finite"),
        (dict(ordinary=1_000, before_july=-1), "weeks_before_july must be a finite"),
        (dict(ordinary=1_000, before_july=14), "weeks_before_july cannot be more"),
        (
            dict(ordinary=1_000, before_july=5, weeks=4),
            "weeks_before_july cannot be more",
        ),
        (dict(rate=-700), "weekly_rate must be a finite"),
    ],
)
def test_input_errors(inputs, message):
    with pytest.raises(ValueError, match=message):
        paid(person(**inputs))


@pytest.mark.parametrize("variable", [AMOUNT, RATE])
@pytest.mark.parametrize("period", ["year:2026-07", "year:2026-04"])
@pytest.mark.parametrize("eligible", [True, False])
def test_other_years_are_errors(variable, period, eligible):
    people = person(period, eligible=eligible, ordinary=1_000)
    with pytest.raises(ValueError, match="2027 is 1 April 2026 to 31 March 2027"):
        paid(people, period=period, variable=variable)


def test_entered_weekly_rate():
    # The entered rate is for the weeks from 1 July: 26 x 700, and then
    # 13 x 500 + 13 x 700.
    assert paid(person(ordinary=500, rate=700)) == cents([18_200.00])
    assert paid(person(ordinary=500, rate=700, before_july=13)) == cents([15_600.00])


def test_income_tax_leaves_the_payment_out():
    # A limit of the model, not the law. The law taxes the $21,087.30 with the
    # wages: $7,603.28 of tax, and not 1,638 + 17.5% x 13,000 = $3,913.00.
    with_leave = person(ordinary=1_100, wages=28_600)
    without_leave = person(eligible=False, weeks=None, wages=28_600)
    assert paid(with_leave, without_leave, variable="income_tax") == cents(
        [3_913.00, 3_913.00]
    )


def test_a_lower_limit_leaves_the_weeks_before_july():
    # A reform to 10 weeks: all 10 come before July, at $788.66.
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.ird.paid_parental_leave.rates
    rates.entitlement_weeks.update(start="2026-07-01", value=10)
    simulation = Simulation(
        tax_benefit_system=system,
        situation={"people": {"p0": person(ordinary=1_000, before_july=13)}},
    )
    assert simulation.calculate(AMOUNT, 2027)[0] == cents(7_886.60)


def test_an_entered_rate_needs_no_pay_for_the_weeks_from_1_july():
    # The first person has no weeks before July, so needs no pay figure, also
    # when somebody else has such weeks: 26 x 700, and 13 x 500 + 13 x 700.
    people = person(rate=700), person(ordinary=500, rate=700, before_july=13)
    assert paid(*people) == cents([18_200.00, 15_600.00])
