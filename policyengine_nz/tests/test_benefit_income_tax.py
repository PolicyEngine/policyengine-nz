"""Benefit income tax rules that YAML cases cannot state.

Section 350(3) of the Social Security Act 2018 grosses Jobseeker Support up so
that what remains after tax equals the payment. These tests check that inverse
against the income tax schedule itself, at every bracket boundary of each
modelled tax year.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)

PERIODS = range(2023, 2029)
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


@pytest.mark.parametrize("period", PERIODS)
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
    # Two partners' shares of a couple rate and a single grant, in one
    # simulation: each person's tax is the gross-up of their own payment.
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


def test_a_small_schedule_gives_exact_gross_ups():
    # 10% to 100 and 50% above: 45 after tax is 50 gross, 90 is 100 gross,
    # and 100 is 100 + 10 / 0.5 = 120 gross.
    schedule = SimpleNamespace(thresholds=[0, 100], rates=[0.1, 0.5])
    net = np.array([-5.0, 0.0, 45.0, 90.0, 100.0])
    assert grossed_up_tax(net, schedule) == pytest.approx([0, 0, 5, 10, 20])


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
    ],
)
def test_a_schedule_the_gross_up_cannot_invert_raises(thresholds, rates):
    schedule = SimpleNamespace(thresholds=thresholds, rates=rates)
    with pytest.raises(ValueError, match="gross-up needs a schedule"):
        grossed_up_tax(np.array([1_000.0]), schedule)


@pytest.mark.parametrize("flag", ["receiving_nz_super", "receiving_jobseeker_support"])
def test_a_recipient_before_april_2022_raises(system, flag):
    simulation = _people(system, {"p": {"age": 70, flag: True}}, 2022)
    with pytest.raises(ValueError, match=r"from 1 April 2022"):
        simulation.calculate("taxable_income", 2022)


@pytest.mark.parametrize("benefit", ["nz_superannuation", "jobseeker_support"])
def test_a_benefit_amount_before_april_2022_raises(system, benefit):
    people = {
        "earner": {"age": 40, "employment_income": 50_000},
        "benefit": {"age": 30, benefit: 10_000},
    }
    simulation = _people(system, people, 2022)
    with pytest.raises(ValueError, match=r"from 1 April 2022"):
        simulation.calculate("taxable_income", 2022)


def test_before_april_2022_an_earner_is_taxed_as_before(system):
    # No benefit amount is given, so nothing may read the benefit variables,
    # which raise for a period before their rates start.
    simulation = _people(
        system, {"earner": {"age": 40, "employment_income": 50_000}}, 2022
    )
    assert simulation.calculate("jobseeker_support_tax", 2022) == pytest.approx([0])
    assert simulation.calculate("taxable_income", 2022) == pytest.approx([50_000])
    assert simulation.calculate("income_tax", 2022) == pytest.approx([8_020])


def test_before_april_2022_zero_benefit_amounts_are_accepted(system):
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
