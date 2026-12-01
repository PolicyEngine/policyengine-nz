"""Benefit income tax rules that YAML cases cannot state.

Section 350(3) of the Social Security Act 2018 grosses Jobseeker Support up so
that what remains after tax equals the payment. These tests check that inverse
against the income tax schedule itself, at every bracket boundary of each tax
year from 2021-22 to 2027-28, and check simulations from 2022-23, when the
benefit rates start, to 2027-28. They also check what taxable income does
with the receipt flags and benefit amounts for a period that starts before
1 April 2022.
"""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from policyengine_core import periods
from policyengine_core.parameters import ParameterScale
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation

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


def _exact_tax(net, thresholds, rates):
    """The gross-up in exact rational arithmetic, for a reference."""
    net = Fraction(net)
    t = [Fraction(x) for x in thresholds]
    r = [Fraction(x) for x in rates]
    bounds = [Fraction(0)]
    for k in range(len(t) - 1):
        bounds.append(bounds[-1] + (1 - r[k]) * (t[k + 1] - t[k]))
    k = max(i for i, bound in enumerate(bounds) if bound <= net)
    return float(t[k] + (net - bounds[k]) / (1 - r[k]) - net)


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
    # replaces them. Each read uses a fresh simulation, since Core 3.20 hands
    # a branch the results its parent had already calculated.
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
