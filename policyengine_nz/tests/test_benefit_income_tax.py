"""Benefit income tax rules that YAML cases cannot state.

Section 350(3) of the Social Security Act 2018 grosses Jobseeker Support up so
that what remains after tax equals the payment. These tests check that inverse
against the income tax schedule itself, at every bracket boundary of each tax
year from 2021-22 to 2027-28, and check simulations from 2022-23, when the
benefit rates start, to 2027-28. They also check what taxable income does
with the receipt flags and benefit amounts for a period that starts before
1 April 2022.
"""

import math
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from policyengine_core import periods
from policyengine_core.experimental import MemoryConfig
from policyengine_core.parameters import ParameterScale
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.warnings import MemoryConfigWarning

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)

SCHEDULE_PERIODS = range(2022, 2029)
PERIODS = range(2023, 2029)
BENEFITS = ["nz_superannuation", "jobseeker_support"]
FLAGS = ["receiving_nz_super", "receiving_jobseeker_support"]
# A simulation stores 32-bit floats, a step of up to 1/64 of a dollar at these
# amounts, so its results match to within 3 cents.
STORED = 0.03


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _people(system, people, period):
    situation = {
        "people": {
            name: {key: {str(period): value} for key, value in person.items()}
            for name, person in people.items()
        }
    }
    return Simulation(tax_benefit_system=system, situation=situation)


def _reformed(modify):
    """The tax-benefit system with a reform that applies modify to its parameters."""

    class _Reform(Reform):
        def apply(self):
            self.modify_parameters(modify)

    return _Reform(NewZealandTaxBenefitSystem())


def _net_amounts(schedule):
    """Amounts after tax at each threshold, a cent either side, and between."""
    thresholds = np.asarray(schedule.thresholds, dtype=float)
    tax = np.array([schedule.calc(np.array([t]))[0] for t in thresholds])
    edges = thresholds - tax
    amounts = [0.0, 0.01, 1.0]
    for edge in edges[1:]:
        amounts += [edge - 0.01, edge, edge + 0.01]
    amounts += list((edges[:-1] + edges[1:]) / 2) + [edges[-1] + 50_000]
    return np.array(sorted(amounts))


@pytest.mark.parametrize("period", SCHEDULE_PERIODS)
def test_the_gross_up_leaves_the_payment_after_tax(system, period):
    schedule = system.parameters(f"{period}-01-01").gov.ird.income_tax.schedule
    net = _net_amounts(schedule)
    tax = grossed_up_tax(net, schedule)
    assert np.all(tax >= 0)
    assert schedule.calc(net + tax) == pytest.approx(tax, abs=1e-6)


@pytest.mark.parametrize("period", PERIODS)
def test_a_benefit_only_recipient_owes_nothing_beyond_the_msd_tax(system, period):
    schedule = system.parameters(f"{period}-01-01").gov.ird.income_tax.schedule
    net = _net_amounts(schedule)
    people = {f"p{i}": {"age": 30, "jobseeker_support": b} for i, b in enumerate(net)}
    simulation = _people(system, people, period)
    msd_tax = simulation.calculate("jobseeker_support_tax", period)
    taxable = simulation.calculate("taxable_income", period)
    assert taxable - msd_tax == pytest.approx(net, abs=STORED)
    income_tax = simulation.calculate("income_tax", period)
    assert income_tax - msd_tax == pytest.approx(0, abs=STORED)


def test_other_income_leaves_the_msd_tax_unchanged(system):
    wages = [0, 10_000, 60_000, 100_000, 250_000]
    people = {
        f"p{i}": {"age": 30, "jobseeker_support": 19_372.60, "employment_income": w}
        for i, w in enumerate(wages)
    }
    simulation = _people(system, people, 2027)
    msd_tax = simulation.calculate("jobseeker_support_tax", 2027)
    assert msd_tax == pytest.approx([2_785.70] * len(wages), abs=0.01)


def test_each_person_is_grossed_up_on_their_own(system):
    # Four payments given directly to four people, whom the simulation puts
    # in one benefit unit: each person's tax is the gross-up of their own
    # payment, and two equal payments are not pooled.
    payments = [13_936.00, 13_936.00, 19_372.60, 0.0]
    people = {
        f"p{i}": {"age": 40, "jobseeker_support": b} for i, b in enumerate(payments)
    }
    simulation = _people(system, people, 2027)
    schedule = system.parameters("2027-01-01").gov.ird.income_tax.schedule
    expected = [grossed_up_tax(np.array([b]), schedule)[0] for b in payments]
    msd_tax = simulation.calculate("jobseeker_support_tax", 2027)
    assert msd_tax == pytest.approx(expected, abs=STORED)
    assert msd_tax[0] < grossed_up_tax(np.array([2 * 13_936.00]), schedule)[0] / 2


def _couple(system, grants):
    """Two childless partners in one benefit unit and household, in 2026-27."""
    period = "2027"
    situation = {
        "people": {
            name: {
                "age": {period: age},
                "has_partner": {period: True},
                "receiving_jobseeker_support": {period: grant},
            }
            for name, age, grant in (
                ("first", 35, grants[0]),
                ("second", 42, grants[1]),
            )
        },
        "benefit_units": {"unit": {"adults": ["first", "second"], "children": []}},
        "households": {"household": {"members": ["first", "second"]}},
    }
    return Simulation(tax_benefit_system=system, situation=situation)


def _each_partner(simulation, expected):
    for name, amount in expected.items():
        values = simulation.calculate(name, "2027")
        assert values == pytest.approx([amount] * 2, abs=STORED), name


@pytest.mark.parametrize(
    "grants", [(True, False), (True, True)], ids=["one_grant", "both_granted"]
)
def test_each_partner_of_a_linked_couple_is_grossed_up_on_their_own(system, grants):
    # With one grant, clause 1(j)(i) pays the childless couple 633.94 a week,
    # half to each partner under regulation 191(2). With both granted, clause
    # 1(g)(i) pays each partner 316.97 a week. Either way each partner gets
    # 52 x 316.97 = 16,482.44. That leaves 2,520.44 above the 13,962 that
    # $15,600 leaves after tax, which needs 2,520.44 / 0.825 = 3,055.08 of
    # gross income at 17.5%, so each partner's tax is
    # 18,655.08 - 16,482.44 = 2,172.64.
    expected = {
        "jobseeker_support": 16_482.44,
        "jobseeker_support_tax": 2_172.64,
        "taxable_income": 18_655.08,
        "income_tax": 2_172.64,
    }
    _each_partner(_couple(system, grants), expected)


@pytest.fixture(scope="module")
def clause_1g_system():
    """A reform that raises only the clause 1(g)(i) rate, to $401 a week."""

    def modify(parameters):
        rates = parameters.gov.msd.jobseeker.payment_rates.rates
        rates.couple_one_eligible.update(
            start=periods.instant("2026-04-01"), value=401.0
        )
        return parameters

    return _reformed(modify)


@pytest.mark.parametrize(
    "grants, expected",
    [
        ((True, False), (16_482.44, 2_172.64)),
        ((True, True), (20_852.00, 3_099.52)),
    ],
    ids=["one_grant", "both_granted"],
)
def test_two_grants_take_the_clause_1g_rate(clause_1g_system, grants, expected):
    # The couple with one grant keeps clause 1(j)(i). Each partner of the
    # couple with two gets 52 x 401 = 20,852, which leaves 6,890 above 13,962
    # and needs 6,890 / 0.825 = 8,351.52 of gross income at 17.5%, so each
    # partner's tax is 23,951.52 - 20,852 = 3,099.52.
    payment, tax = expected
    amounts = {
        "jobseeker_support": payment,
        "jobseeker_support_tax": tax,
        "taxable_income": payment + tax,
        "income_tax": tax,
    }
    _each_partner(_couple(clause_1g_system, grants), amounts)


def test_a_small_schedule_gives_exact_gross_ups():
    # 10% to 100 and 50% above: 45 after tax is 50 gross, 90 is 100 gross,
    # and 100 is 100 + 10 / 0.5 = 120 gross.
    schedule = SimpleNamespace(thresholds=[0, 100], rates=[0.1, 0.5])
    net = np.array([-5.0, 0.0, 45.0, 90.0, 100.0])
    assert grossed_up_tax(net, schedule) == pytest.approx([0, 0, 5, 10, 20])


def test_a_nan_amount_gives_nan():
    schedule = SimpleNamespace(thresholds=[0, 100], rates=[0.1, 0.5])
    tax = grossed_up_tax(np.array([np.nan, 45.0]), schedule)
    assert np.isnan(tax[0])
    assert tax[1] == pytest.approx(5)


def test_a_tiny_rate_keeps_its_tax_and_a_large_tax_stays_finite():
    # 1,000 at a rate of 1e-20 owes 1e-17. A net amount of 1e308 at 50% owes
    # 1e308, which a 64-bit float holds although the gross amount does not.
    tiny = SimpleNamespace(thresholds=[0], rates=[1e-20])
    assert grossed_up_tax(np.array([1_000.0]), tiny)[0] == pytest.approx(
        1e-17, rel=1e-9
    )
    half = SimpleNamespace(thresholds=[0], rates=[0.5])
    assert grossed_up_tax(np.array([1e308]), half)[0] == 1e308


def test_rates_just_below_one_leave_nothing_untaxed_and_nothing_taxed(system):
    # The 2025-26 schedule with its top three rates just below 1. Nothing
    # after tax owes nothing, and an amount in the first bracket owes
    # 10.5 / 89.5 of itself.
    schedule = system.parameters("2026-01-01").gov.ird.income_tax.schedule
    rates = np.array(schedule.rates, dtype=float)
    rates[-3:] = np.nextafter(1.0, 0.0)
    steep = SimpleNamespace(thresholds=schedule.thresholds, rates=rates)
    tax = grossed_up_tax(np.array([0.0, 1.0, 10_000.0]), steep)
    assert tax[0] == 0
    assert tax[1:] == pytest.approx([0.105 / 0.895, 10_000 * 0.105 / 0.895])


def _exact_bounds(thresholds, rates):
    """The exact net amounts at the thresholds."""
    bounds = [Fraction(0)]
    for k in range(len(thresholds) - 1):
        width = Fraction(thresholds[k + 1]) - Fraction(thresholds[k])
        bounds.append(bounds[-1] + (1 - Fraction(rates[k])) * width)
    return bounds


def _exact_fraction(net, thresholds, rates):
    """The gross-up's tax in exact rational arithmetic, for a reference."""
    net = Fraction(net)
    if net <= 0:
        return Fraction(0)
    bounds = _exact_bounds(thresholds, rates)
    k = max(i for i, bound in enumerate(bounds) if bound <= net)
    gross = Fraction(thresholds[k]) + (net - bounds[k]) / (1 - Fraction(rates[k]))
    return gross - net


def _exact_tax(net, thresholds, rates):
    """The gross-up in exact rational arithmetic, as a float."""
    return float(_exact_fraction(net, thresholds, rates))


def test_a_large_bracket_keeps_its_small_net_width():
    # The middle bracket, at a rate just below 1, leaves 2**-53 of each of its
    # 1e17 - 100 dollars, about 11.10 in all, so 61.10 after tax marks the top
    # bracket. Subtracting a tax near 1e17 from the threshold would lose those
    # 11.10 to rounding.
    thresholds = [0.0, 100.0, 1e17]
    rates = [0.5, float(np.nextafter(1.0, 0.0)), 0.1]
    schedule = SimpleNamespace(thresholds=thresholds, rates=rates)
    net = [55.0, 62.0, 100.0]
    expected = [_exact_tax(n, thresholds, rates) for n in net]
    assert grossed_up_tax(np.array(net), schedule) == pytest.approx(expected, rel=1e-12)


Q = float(np.nextafter(1.0, 0.0))
TOP = float(np.finfo(float).max)
# One unit in the last place of the largest float.
TOP_ULP = Fraction(2) ** 971
SIGNALLING = np.array([0x7F800001], dtype=np.uint32).view(np.float32)


def _around(values, steps=2):
    """Each value and the floats up to steps away on either side."""
    out = set()
    for value in values:
        low = high = float(value)
        out.add(low)
        for _ in range(steps):
            low = float(np.nextafter(low, -np.inf))
            high = float(np.nextafter(high, np.inf))
            out.update([low, high])
    return sorted(out)


def test_a_rounded_net_boundary_takes_the_exact_bracket():
    # 100 after tax is the exact net amount at the threshold of 100, so it
    # owes nothing. The next bracket's 25 dollars leave 25 * 2**-53 after
    # tax, which rounds away, so the next float above 100 owes about 25.
    tied = SimpleNamespace(thresholds=[0.0, 100.0, 125.0], rates=[0.0, Q, 0.0])
    tax = grossed_up_tax(np.array([100.0, float(np.nextafter(100.0, 200.0))]), tied)
    assert tax[0] == 0
    assert tax[1] == pytest.approx(25)
    # 10% of 100 leaves an exact net amount 10 * 2**-54 below 90, which
    # rounds to 90. So 90 lies above it and owes 10 plus that excess times
    # Q / (1 - Q), about 5 more.
    close = SimpleNamespace(thresholds=[0.0, 100.0], rates=[0.1, Q])
    assert grossed_up_tax(np.array([90.0]), close)[0] == pytest.approx(15)


@pytest.mark.parametrize(
    "thresholds, rates",
    [
        ([0.0, 100.0, 125.0], [0.0, Q, 0.0]),
        ([0.0, 100.0], [0.1, Q]),
        # The third review's six-bracket reform, with three rates just below 1.
        (
            [0.0, 12314.1, 12573.35, 66449.16, 78100.0, 180000.0],
            [Q, Q, Q, 0.30, 0.33, 0.39],
        ),
    ],
)
def test_amounts_around_each_net_boundary_owe_the_exact_tax(thresholds, rates):
    bounds = [float(bound) for bound in _exact_bounds(thresholds, rates)]
    nets = [net for net in _around([0.0, *bounds]) if net >= 0]
    tax = grossed_up_tax(
        np.array(nets), SimpleNamespace(thresholds=thresholds, rates=rates)
    )
    for net, value in zip(nets, tax):
        exact = _exact_fraction(net, thresholds, rates)
        error = abs(Fraction(float(value)) - exact)
        assert error <= 4 * Fraction(math.ulp(float(exact))), (net, value)


def test_widths_that_add_past_the_largest_float_give_no_overflow():
    # In 64-bit arithmetic the two widths add up past the largest float. The
    # sums run in exact arithmetic, so no amount overflows.
    schedule = SimpleNamespace(
        thresholds=[0.0, 3 * 2.0**970, TOP], rates=[0.0, 0.0, 0.0]
    )
    with np.errstate(all="raise"):
        tax = grossed_up_tax(np.array([0.0, 1.0, TOP]), schedule)
    assert tax.tolist() == [0, 0, 0]


def test_a_first_bracket_one_subnormal_wide_owes_nothing_on_nothing():
    # Half the smallest subnormal float rounds to 0, so the exact net amount
    # at the second threshold rounds to the first's.
    schedule = SimpleNamespace(thresholds=[0.0, 5e-324, 1.0], rates=[0.5, 0.2, 0.3])
    tax = grossed_up_tax(np.array([-1.0, -0.0, 0.0]), schedule)
    assert tax.tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    "thresholds, rates, net",
    [
        ([0.0, 1.0], [0.75, 0.5], TOP),
        ([0.0], [0.8125], 4.1485226189130364e307),
        ([0.0], [0.54], 1.5313682259938243e308),
        ([0.0], [0.53125], 1.586199824878514e308),
        ([0.0], [0.9999999999999997], 5.987520928604161e292),
        ([0.0, 3.4927205416857597e292, 4.49064069645312e292], [0.5, 0.75, 0.5], TOP),
        ([0.0], [0.5625], 1.3982057715595789e308),
        ([0.0], [0.999999999999987], 2.3351331621556522e294),
        ([0.0, 3.7422005803775996e291], [0.0, 0.75], 5.992310449541053e307),
        ([0.0, 5.987520928604159e292], [0.5, 0.5], TOP),
    ],
)
def test_a_tax_near_the_largest_float_is_close_or_raises(thresholds, rates, net):
    exact = _exact_fraction(net, thresholds, rates)
    schedule = SimpleNamespace(thresholds=thresholds, rates=rates)
    try:
        tax = grossed_up_tax(np.array([net]), schedule)[0]
    except ValueError:
        assert exact >= Fraction(TOP) - 4 * TOP_ULP
    else:
        assert abs(Fraction(float(tax)) - exact) <= 4 * TOP_ULP


@pytest.mark.parametrize(
    "thresholds, rates",
    [
        ([0.0, -TOP, TOP], [0.0, 0.0, 0.0]),
        ([0.0, TOP, -TOP], [0.0, 0.0, 0.0]),
        ([0.0], SIGNALLING),
        (SIGNALLING, [0.5]),
    ],
)
def test_a_bad_schedule_raises_its_own_error_under_strict_numpy(thresholds, rates):
    schedule = SimpleNamespace(thresholds=thresholds, rates=rates)
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="gross-up needs a schedule"):
            grossed_up_tax(np.array([1.0]), schedule)


def test_a_signalling_nan_amount_gives_nan_under_strict_numpy():
    schedule = SimpleNamespace(thresholds=[0.0], rates=[0.5])
    with np.errstate(all="raise"):
        assert np.isnan(grossed_up_tax(SIGNALLING, schedule)).all()
        assert np.isnan(grossed_up_tax(SIGNALLING[0], schedule))


def test_a_tax_too_large_for_a_float_raises():
    steep = SimpleNamespace(thresholds=[0], rates=[np.nextafter(1.0, 0.0)])
    with pytest.raises(ValueError, match="too large for a 64-bit float"):
        grossed_up_tax(np.array([1e300]), steep)


@pytest.mark.parametrize(
    "thresholds, rates",
    [
        ([], []),
        ([10, 100], [0.1, 0.2]),
        ([0, 100, 100], [0.1, 0.2, 0.3]),
        ([0, 100, 50], [0.1, 0.2, 0.3]),
        ([0, 100], [-0.1, 0.2]),
        ([0, 100], [0.1, 1.0]),
        ([0, 100], [0.1, 1.5]),
        ([0, 100], [0.1, np.nan]),
        ([0, 100], [np.nan, 0.2]),
        ([0, np.nan], [0.1, 0.2]),
        ([0, 100, np.nan], [0.1, 0.2, 0.3]),
        ([0, np.inf], [0.1, 0.2]),
        ([0, 100], [0.1, 0.2, 0.3]),
        ([0, 100, 200], [0.1, 0.2]),
        ([[0, 100]], [[0.1, 0.2]]),
        (0, 0.1),
    ],
)
def test_a_schedule_the_gross_up_cannot_invert_raises(thresholds, rates):
    schedule = SimpleNamespace(thresholds=thresholds, rates=rates)
    with pytest.raises(ValueError, match="gross-up needs a schedule"):
        grossed_up_tax(np.array([1_000.0]), schedule)


def test_a_nan_rate_in_a_real_schedule_raises(system):
    # The 2024-25 schedule, with its 12.82% bracket made NaN as a reform could.
    schedule = system.parameters("2025-01-01").gov.ird.income_tax.schedule
    rates = np.array(schedule.rates, dtype=float)
    assert np.sum(rates == 0.1282) == 1
    rates[rates == 0.1282] = np.nan
    broken = SimpleNamespace(thresholds=schedule.thresholds, rates=rates)
    with pytest.raises(ValueError, match="gross-up needs a schedule"):
        grossed_up_tax(np.array([13_000.0, 19_000.0]), broken)


def test_a_nan_rate_set_by_a_reform_raises():
    # The same rate made NaN through Core's Parameter.update.
    def modify(parameters):
        rate = parameters.gov.ird.income_tax.schedule.brackets[1].rate
        rate.update(
            start=periods.instant("2024-04-01"),
            stop=periods.instant("2025-03-31"),
            value=float("nan"),
        )
        return parameters

    simulation = _people(
        _reformed(modify), {"p": {"age": 30, "jobseeker_support": 13_000}}, 2025
    )
    with pytest.raises(ValueError, match="gross-up needs a schedule"):
        simulation.calculate("jobseeker_support_tax", 2025)


def test_an_average_rate_schedule_raises():
    # A reform can give the schedule average rates, which Core builds into a
    # linear average-rate scale. The gross-up inverts only a marginal-rate one.
    def modify(parameters):
        node = parameters.gov.ird.income_tax
        brackets = [
            {"threshold": {"2000-01-01": t}, "average_rate": {"2000-01-01": r}}
            for t, r in ((0, 0.1), (100, 0.3))
        ]
        scale = ParameterScale(
            "gov.ird.income_tax.schedule", {"brackets": brackets}, None
        )
        node.children["schedule"] = scale
        node.schedule = scale
        return parameters

    simulation = _people(
        _reformed(modify), {"p": {"age": 30, "jobseeker_support": 45}}, 2027
    )
    with pytest.raises(TypeError, match="marginal-rate"):
        simulation.calculate("jobseeker_support_tax", 2027)


@pytest.mark.parametrize("flag", FLAGS)
def test_a_recipient_before_april_2022_stops_the_calculation(system, flag):
    # One recipient stops the calculation for everyone in it.
    people = {
        "earner": {"age": 40, "employment_income": 50_000},
        "recipient": {"age": 70, flag: True},
    }
    simulation = _people(system, people, 2022)
    with pytest.raises(ValueError, match=r"from 1 April 2022"):
        simulation.calculate("taxable_income", 2022)


@pytest.mark.parametrize("benefit", BENEFITS)
def test_before_april_2022_an_amount_without_a_flag_is_left_out(system, benefit):
    # Taxable income for such a period leaves out a benefit amount given
    # without a receipt flag, as it did before.
    people = {
        "earner": {"age": 40, "employment_income": 50_000},
        "benefit": {"age": 30, benefit: 10_000},
    }
    simulation = _people(system, people, 2022)
    assert simulation.calculate("taxable_income", 2022) == pytest.approx([50_000, 0])
    assert simulation.calculate("income_tax", 2022) == pytest.approx([8_020, 0])


def test_before_april_2022_an_earner_is_taxed_as_before(system):
    # No benefit input is given, so nothing may run the benefit formulas,
    # which raise for a period before their rates start.
    simulation = _people(
        system, {"earner": {"age": 40, "employment_income": 50_000}}, 2022
    )
    assert simulation.calculate("jobseeker_support_tax", 2022) == pytest.approx([0])
    assert simulation.calculate("taxable_income", 2022) == pytest.approx([50_000])
    assert simulation.calculate("income_tax", 2022) == pytest.approx([8_020])


def test_before_april_2022_false_flags_and_zero_amounts_are_accepted(system):
    people = {
        "earner": {"age": 40, "employment_income": 50_000},
        "zero_benefits": {
            "age": 30,
            "nz_superannuation": 0,
            "jobseeker_support": 0,
            "receiving_nz_super": False,
            "receiving_jobseeker_support": False,
        },
    }
    simulation = _people(system, people, 2022)
    assert simulation.calculate("jobseeker_support_tax", 2022) == pytest.approx([0, 0])
    assert simulation.calculate("taxable_income", 2022) == pytest.approx([50_000, 0])
    assert simulation.calculate("income_tax", 2022) == pytest.approx([8_020, 0])


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize(
    "default, branch, default_raises, branch_raises",
    [
        (None, True, False, True),
        (True, None, True, True),
        (False, True, False, True),
        (True, False, True, False),
    ],
    ids=["branch_only", "default_only", "false_on_default", "false_on_branch"],
)
def test_before_april_2022_each_branch_reads_its_own_flag(
    system, flag, default, branch, default_raises, branch_raises
):
    # A branch inherits the flags stored when it was made, and its own input
    # replaces them. Each read uses a fresh simulation, so neither read sees
    # the other's results.
    for read_branch, raises in ((False, default_raises), (True, branch_raises)):
        earner = {"age": 40, "employment_income": 50_000}
        if default is not None:
            earner[flag] = default
        simulation = _people(system, {"earner": earner}, 2022)
        fork = simulation.get_branch("fork")
        if branch is not None:
            fork.set_input(flag, "2022", np.array([branch]))
        target = fork if read_branch else simulation
        if raises:
            with pytest.raises(ValueError, match=r"from 1 April 2022"):
                target.calculate("taxable_income", 2022)
        else:
            assert target.calculate("taxable_income", 2022) == pytest.approx([50_000])
            assert target.calculate("income_tax", 2022) == pytest.approx([8_020])


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_for_a_year_from_july_2021_raises(system, flag):
    # A year that starts on 1 July 2021 also starts before the benefit rates.
    simulation = _people(system, {"person": {"age": 40}}, 2022)
    simulation.set_input(flag, "year:2021-07", np.array([True]))
    with pytest.raises(ValueError, match=r"from 1 April 2022"):
        simulation.calculate("taxable_income", "year:2021-07")


# Core 3.38.0 reads a year that starts in April, keeps a value on disk under a
# memory limit, and drops a branch's results calculated from an input that
# the branch replaces. Taxable income reads both benefits and both receipt
# flags through each.

# On $60,000 in 2025-26, tax is 1,638 + 6,632.50 + 1,950 = $10,220.50. The
# Jobseeker Support gross-up adds 10,000 * 0.105 / 0.895 = $1,173.18, taxed
# at 30%.
WITH_BENEFIT = {
    "nz_superannuation": (60_000, 10_220.5),
    "jobseeker_support": (61_173.18, 10_572.45),
}


def _earner(system, inputs):
    """One earner aged 40 with inputs as {variable: {period: value}}."""
    person = {"age": {"2022": 40}, **inputs}
    situation = {
        "people": {"earner": person},
        "households": {"household": {"members": ["earner"]}},
    }
    return Simulation(tax_benefit_system=system, situation=situation)


def _on_disk(simulation):
    """Keep every input but age on disk from now on."""
    with pytest.warns(MemoryConfigWarning):
        simulation.memory_config = MemoryConfig(0.0, priority_variables=["age"])


@pytest.mark.parametrize("benefit", BENEFITS)
def test_a_benefit_for_a_year_from_april_leaves_other_years_working(system, benefit):
    wages = {"2023": 50_000, "2027": 50_000}
    simulation = _earner(system, {"employment_income": wages})
    simulation.set_input(benefit, "year:2025-04", np.array([10_000]))
    assert simulation.calculate("taxable_income", "2023") == pytest.approx([50_000])
    assert simulation.calculate("income_tax", "2023") == pytest.approx([8_020])
    assert simulation.calculate("income_tax", "2027") == pytest.approx([7_658])


@pytest.mark.parametrize("benefit", BENEFITS)
def test_a_benefit_for_a_year_from_april_counts_in_that_year(system, benefit):
    year = "year:2025-04"
    inputs = {"employment_income": {year: 50_000}, benefit: {year: 10_000}}
    simulation = _earner(system, inputs)
    taxable, tax = WITH_BENEFIT[benefit]
    assert simulation.calculate("taxable_income", year) == pytest.approx(
        [taxable], abs=STORED
    )
    assert simulation.calculate("income_tax", year) == pytest.approx([tax], abs=STORED)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_for_a_year_from_april_leaves_2022_working(system, flag, value):
    simulation = _earner(system, {"employment_income": {"2022": 50_000}})
    simulation.set_input(flag, "year:2025-04", np.array([value]))
    assert simulation.calculate("taxable_income", "2022") == pytest.approx([50_000])
    assert simulation.calculate("income_tax", "2022") == pytest.approx([8_020])


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_for_a_year_from_april_2021_counts_in_that_year(system, flag):
    year = "year:2021-04"
    for value in (False, True):
        inputs = {"employment_income": {year: 50_000}, flag: {year: value}}
        simulation = _earner(system, inputs)
        if value:
            with pytest.raises(ValueError, match=r"from 1 April 2022"):
                simulation.calculate("taxable_income", year)
        else:
            assert simulation.calculate("income_tax", year) == pytest.approx([8_020])


@pytest.mark.parametrize("flag", FLAGS)
def test_a_flag_kept_on_disk_is_read(system, flag):
    for value in (False, True):
        simulation = _earner(system, {})
        _on_disk(simulation)
        simulation.set_input("employment_income", "2022", np.array([50_000]))
        simulation.set_input(flag, "2022", np.array([value]))
        holder, year = simulation.get_holder(flag), periods.period("2022")
        assert holder._memory_storage.get(year) is None
        assert holder._disk_storage.get(year).tolist() == [value]
        if value:
            with pytest.raises(ValueError, match=r"from 1 April 2022"):
                simulation.calculate("taxable_income", "2022")
        else:
            assert simulation.calculate("income_tax", "2022") == pytest.approx([8_020])


@pytest.mark.parametrize("benefit", BENEFITS)
def test_a_benefit_kept_on_disk_is_taxed(system, benefit):
    simulation = _earner(system, {})
    _on_disk(simulation)
    simulation.set_input("employment_income", "2026", np.array([50_000]))
    simulation.set_input(benefit, "2026", np.array([10_000]))
    holder, year = simulation.get_holder(benefit), periods.period("2026")
    assert holder._memory_storage.get(year) is None
    assert holder._disk_storage.get(year).tolist() == [10_000]
    taxable, tax = WITH_BENEFIT[benefit]
    assert simulation.calculate("taxable_income", "2026") == pytest.approx(
        [taxable], abs=STORED
    )
    assert simulation.calculate("income_tax", "2026") == pytest.approx(
        [tax], abs=STORED
    )


@pytest.mark.parametrize("benefit", BENEFITS)
def test_a_branch_made_after_a_calculation_taxes_its_own_benefit(system, benefit):
    parent = _earner(system, {"employment_income": {"2026": 50_000}})
    assert parent.calculate("income_tax", "2026") == pytest.approx([7_658])
    branch = parent.get_branch("benefit")
    branch.set_input(benefit, "2026", np.array([10_000]))
    taxable, tax = WITH_BENEFIT[benefit]
    assert branch.calculate("taxable_income", "2026") == pytest.approx(
        [taxable], abs=STORED
    )
    assert branch.calculate("income_tax", "2026") == pytest.approx([tax], abs=STORED)
    assert parent.calculate("income_tax", "2026") == pytest.approx([7_658])


_HAS_WIDER_LONGDOUBLE = np.finfo(np.longdouble).max > np.finfo(float).max


@pytest.mark.skipif(
    not _HAS_WIDER_LONGDOUBLE,
    reason="requires a longdouble wider than 64-bit float",
)
def test_wider_floating_inputs_match_quiet_mode_under_strict_numpy():
    basic = SimpleNamespace(thresholds=[0.0], rates=[0.5])
    underflow_rate = SimpleNamespace(
        thresholds=[0.0], rates=np.array([np.longdouble("1e-400")])
    )
    with np.errstate(all="raise"):
        assert grossed_up_tax(np.array([100.0]), underflow_rate).tolist() == [0.0]
        assert grossed_up_tax(np.array([np.longdouble("1e-400")]), basic).tolist() == [
            0.0
        ]
        assert grossed_up_tax(np.array([np.longdouble("-1e-400")]), basic).tolist() == [
            0.0
        ]
        assert grossed_up_tax(np.array([np.longdouble("-1e400")]), basic).tolist() == [
            0.0
        ]
        overflow_net = grossed_up_tax(np.array([np.longdouble("1e400")]), basic)
    with np.errstate(all="ignore"):
        quiet_overflow_net = grossed_up_tax(np.array([np.longdouble("1e400")]), basic)
    assert np.array_equal(overflow_net, quiet_overflow_net)

    for bad_schedule in (
        SimpleNamespace(thresholds=[0.0], rates=np.array([np.longdouble("1e400")])),
        SimpleNamespace(
            thresholds=np.array([np.longdouble("0"), np.longdouble("1e400")]),
            rates=[0.5, 0.5],
        ),
        SimpleNamespace(
            thresholds=np.array([np.longdouble("0"), np.longdouble("1e-400")]),
            rates=[0.5, 0.2],
        ),
    ):
        with np.errstate(all="raise"):
            with pytest.raises(ValueError, match="gross-up needs a schedule"):
                grossed_up_tax(np.array([100.0]), bad_schedule)


def test_a_subnormal_tied_boundary_with_strict_rounding_owes_nothing_on_zero():
    schedule = SimpleNamespace(thresholds=[0.0, 5e-324], rates=[0.75, Q])
    assert grossed_up_tax(np.array([0.0]), schedule).tolist() == [0.0]


def test_nz_super_enters_family_scheme_income_and_abates_wff(system):
    """Issue #18 test case 7: NZ Super ($25,591.28) + partner wages ($40,000)."""
    situation = {
        "people": {
            "superannuitant": {
                "age": {"2027": 70},
                "receiving_nz_super": {"2027": True},
                "has_partner": {"2027": True},
            },
            "partner": {
                "age": {"2027": 40},
                "employment_income": {"2027": 40_000},
                "has_partner": {"2027": True},
            },
            "child": {"age": {"2027": 5}},
        },
        "families": {
            "f": {
                "parents": ["superannuitant", "partner"],
                "children": ["child"],
            }
        },
    }
    sim = Simulation(tax_benefit_system=system, situation=situation)
    assert sim.calculate("family_scheme_income", 2027).tolist() == pytest.approx(
        [25_591.28, 40_000.0, 0.0], abs=STORED
    )
    assert sim.calculate("family_income", 2027)[0] == pytest.approx(
        65_591.28, abs=STORED
    )
    # 20,691 complete dollars over $44,900 × 0.275 = $5,690.025 (rounds to $5,690.03).
    assert sim.calculate("family_credit_abatement", 2027)[0] == pytest.approx(
        5_690.025, abs=0.01
    )
    assert sim.calculate("family_tax_credit", 2027)[0] == pytest.approx(
        7_921.0 - 5_690.025, abs=0.01
    )


def test_jobseeker_and_msd_tax_enter_family_scheme_income_and_best_start(system):
    """Jobseeker Support + s 350 tax enter family_scheme_income, family_income, and best_start_family_income."""
    situation = {
        "people": {
            "parent": {
                "age": {"2027": 30},
                "jobseeker_support": {"2027": 19_372.60},
                "employment_income": {"2027": 65_000},
            },
            "toddler": {
                "child_birth_date": {"ETERNITY": "2024-06-01"},
            },
        },
        "families": {
            "f": {
                "parents": ["parent"],
                "children": ["toddler"],
            }
        },
    }
    sim = Simulation(tax_benefit_system=system, situation=situation)
    # $19,372.60 + $2,785.70 s 350 tax + $65,000 wages = $87,158.30.
    assert sim.calculate("family_scheme_income", 2027)[0] == pytest.approx(
        87_158.30, abs=STORED
    )
    assert sim.calculate("family_income", 2027)[0] == pytest.approx(
        87_158.30, abs=STORED
    )
    assert sim.calculate("best_start_family_income", 2027)[0] == pytest.approx(
        87_158.30, abs=STORED
    )
    # Best Start 2026-27 annual rate is $4,041; threshold is $79,000
    # (21% abatement on 8,158 complete dollars = $1,713.18 off $4,041 = $2,327.82).
    assert sim.calculate("best_start", 2027)[0] == pytest.approx(
        4_041.0 - 8_158 * 0.21, abs=0.02
    )


@pytest.mark.parametrize("flag", FLAGS)
def test_family_scheme_income_raises_for_benefit_flags_before_2022_04_01(system, flag):
    sim = _people(system, {"p": {"age": 70, flag: True}}, 2022)
    with pytest.raises(ValueError, match="1 April 2022"):
        sim.calculate("family_scheme_income", 2022)


def test_family_scheme_income_before_2022_04_01_leaves_out_benefits_when_unflagged(
    system,
):
    sim = _people(
        system,
        {"p": {"age": 70, "employment_income": 30_000, "nz_superannuation": 20_000}},
        2022,
    )
    assert sim.calculate("family_scheme_income", 2022)[0] == pytest.approx(30_000.0)


def test_mftc_does_not_double_count_nz_super_from_family_scheme_income(system):
    """NZ Super now enters family_scheme_income; MFTC must count it once."""
    situation = {
        "people": {
            "parent": {
                "age": {"2027": 66},
                "receiving_nz_super": {"2027": True},
                "living_alone": {"2027": False},
                "employment_income": {"2027": 10_000},
                "mftc_paye_hours_per_week": {"2027": 20},
            },
            "child": {"age": {"2027": 10}},
        },
        "families": {"f": {"parents": ["parent"], "children": ["child"]}},
    }
    sim = Simulation(tax_benefit_system=system, situation=situation)
    nzs = float(sim.calculate("nz_superannuation", 2027)[0])
    assert sim.calculate("family_scheme_income", 2027)[0] == pytest.approx(
        10_000.0 + nzs, abs=STORED
    )
    # Gross adjusted income = $10,000 + $30,969.64 = $40,969.64 (not +2*nzs).
    schedule = system.parameters("2027-01-01").gov.ird.income_tax.schedule
    gross = 10_000.0 + nzs
    expected_net = gross - float(schedule.calc(np.array([gross]))[0])
    assert sim.calculate("mftc_net_family_scheme_income", 2027)[0] == pytest.approx(
        expected_net, abs=0.05
    )
