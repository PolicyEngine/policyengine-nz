"""An amount entered for one person leaves everybody else's worked out."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem

LEAVE, RATE = "paid_parental_leave", "paid_parental_leave_weekly_rate"
ORPHANS, UNSUPPORTED = "orphans_benefit", "unsupported_childs_benefit"
# 26 weeks at $600 are $15,600.
ON_LEAVE = {
    "age": 30,
    "paid_parental_leave_eligible": True,
    "paid_parental_leave_ordinary_weekly_pay": 600,
    "paid_parental_leave_weeks_taken": 26,
}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulate(system, people, families=None, period="2027"):
    situation = {
        "people": {
            name: {key: {period: value} for key, value in person.items()}
            for name, person in people.items()
        }
    }
    if families:
        situation["benefit_units"] = families
        situation["families"] = {
            key: {"parents": unit["adults"], "children": unit["children"]}
            for key, unit in families.items()
        }
    return Simulation(tax_benefit_system=system, situation=situation)


def _child(benefit, **inputs):
    return {"age": 8, f"receiving_{benefit}": True, **inputs}


@pytest.mark.parametrize("entered", [0, 9_000])
@pytest.mark.parametrize("name", [LEAVE, RATE])
def test_leave_entered_for_one_person(system, name, entered):
    people = {"a": {**ON_LEAVE, name: entered}, "b": ON_LEAVE, "c": {"age": 40}}
    results = _simulate(system, people).calculate(name, 2027)
    assert results.tolist() == [entered, 15_600 if name == LEAVE else 600, 0]


def test_a_rate_entered_for_one_person_sets_only_their_leave(system):
    people = {"a": {**ON_LEAVE, RATE: 700}, "b": ON_LEAVE}
    assert _simulate(system, people).calculate(LEAVE, 2027).tolist() == [18_200, 15_600]


def test_entered_leave_needs_no_other_inputs(system):
    # Nobody else's leave needs working out, so the formula asks for nothing.
    people = {"a": {"age": 30, LEAVE: 5_000}, "b": {"age": 40}}
    for period in ("2027", "year:2026-04"):
        simulation = _simulate(system, people, period=period)
        assert simulation.calculate(LEAVE, period).tolist() == [5_000, 0]
    # The person's own weeks and pay aren't checked, and the others' still are.
    bare = {"age": 30, "paid_parental_leave_eligible": True}
    loss = {"paid_parental_leave_self_employed_average_weekly_income": -500}
    for given in (bare, {**bare, **loss}, {**ON_LEAVE, **loss}):
        people = {"a": {**given, LEAVE: 5_000}, "b": ON_LEAVE}
        results = _simulate(system, people).calculate(LEAVE, 2027)
        assert results.tolist() == [5_000, 15_600]
    # That holds for a rate when everybody's leave is entered too.
    first = {**bare, LEAVE: 7_000, RATE: 700}
    people = {"a": first, "b": {**bare, LEAVE: 9_600}}
    for others in ({}, {"c": {"age": 5}}):
        rates = _simulate(system, {**people, **others}).calculate(RATE, 2027)
        assert rates.tolist() == [700, 0, 0][: len(rates)]
    # A rate asked for on its own still uses the person's valid pay.
    people = {"a": {**ON_LEAVE, LEAVE: 5_000}, "b": {"age": 40}}
    assert _simulate(system, people).calculate(RATE, 2027).tolist() == [600, 0]
    with pytest.raises(ValueError, match="needs paid_parental_leave_weeks_taken"):
        _simulate(system, {"a": ON_LEAVE | {LEAVE: 5_000}, "b": bare}).calculate(
            LEAVE, 2027
        )


@pytest.mark.parametrize("entered", [0, 9_000])
@pytest.mark.parametrize("benefit", [ORPHANS, UNSUPPORTED])
def test_a_care_benefit_entered_for_one_child(system, benefit, entered):
    alone = _simulate(system, {"b": _child(benefit)}).calculate(benefit, 2027)[0]
    assert alone > 10_000
    people = {
        "a": _child(benefit, **{benefit: entered}),
        "b": _child(benefit),
        "c": {"age": 8},
    }
    results = _simulate(system, people).calculate(benefit, 2027)
    assert results.tolist() == [entered, alone, 0]


def test_a_care_benefit_entered_for_every_child_that_has_one(system):
    people = {"a": _child(ORPHANS, **{ORPHANS: 9_000}), "c": {"age": 8}}
    assert _simulate(system, people).calculate(ORPHANS, 2027).tolist() == [9_000, 0]


@pytest.mark.parametrize("period", ["2023", "2026"])
def test_a_care_benefit_entered_before_the_model_has_rates(system, period):
    people = {"a": {"age": 8, ORPHANS: 9_000}, "b": _child(ORPHANS)}
    simulation = _simulate(system, people, period=period)
    assert simulation.calculate(ORPHANS, period).tolist() == [9_000, 0]


def test_an_entered_care_benefit_leaves_other_families_alone(system):
    # Another family's child with an entered amount must not bring back the
    # Family Tax Credit for a child whose care benefit the model works out.
    carer, child = {"age": 45}, _child(UNSUPPORTED)
    families = {"u": {"adults": ["carer"], "children": ["child"]}}
    family = {"carer": carer, "child": child}
    credit = "family_tax_credit"
    alone = _simulate(system, family, families).calculate(credit, 2027)[0]
    assert alone == 0
    people = {**family, "other": {"age": 45}, "ward": {"age": 8, UNSUPPORTED: 9_000}}
    families = {**families, "v": {"adults": ["other"], "children": ["ward"]}}
    simulation = _simulate(system, people, families)
    assert simulation.calculate(credit, 2027).tolist() == [0, 0]


def test_entered_leave_in_the_income_test_of_a_young_parent(system):
    # $15,600 is $300 a week, 15 whole dollars over 284.70: 52 x 506.52.
    mother = {"age": 19, "receiving_young_parent_payment": True}
    people = {
        "entered": {**mother, LEAVE: 15_600},
        "worked out": {**mother, **ON_LEAVE, "age": 19},
        "none": mother,
    }
    results = _simulate(system, people).calculate("young_parent_payment", 2027)
    assert results == pytest.approx([26_339.04, 26_339.04, 27_119.04])


def test_two_young_parents_of_whom_one_has_entered_leave(system):
    # Nobody is marked as on leave, so only the entered amount is there to read.
    mother = {"age": 19, "receiving_young_parent_payment": True}
    people = {"a": {**mother, LEAVE: 15_600}, "b": mother}
    for period in ("2027", "year:2026-04"):
        simulation = _simulate(system, people, period=period)
        results = simulation.calculate("young_parent_payment", period)
        assert results == pytest.approx([26_339.04, 27_119.04])


@pytest.mark.parametrize("entered, weeks, fits", [(9_000, 15, 11), (9_000, 30, 0)])
def test_a_couples_26_weeks_count_an_entered_payment(system, entered, weeks, fits):
    units = {"u": {"adults": ["a", "b"], "children": []}}
    taken = "paid_parental_leave_weeks_taken"

    def leave(other, amount=entered, **a):
        people = {
            "a": {"age": 30, LEAVE: amount, **a},
            "b": {**ON_LEAVE, taken: other},
        }
        return _simulate(system, people, units).calculate(LEAVE, 2027).tolist()

    assert leave(fits, **{taken: weeks}) == [entered, 600 * fits]
    with pytest.raises(ValueError, match="more than 26 weeks for two partners"):
        leave(fits + 1, **{taken: weeks})
    # Without weeks, or with a payment of $0, nothing comes off the partner's.
    assert leave(26) == [entered, 15_600]
    assert leave(26, amount=0, **{taken: weeks}) == [0, 15_600]


@pytest.mark.parametrize(
    "entered, granted", [(ORPHANS, UNSUPPORTED), (UNSUPPORTED, ORPHANS)]
)
def test_a_child_has_one_care_benefit(system, entered, granted):
    # An amount above $0 of one benefit rules out a grant of the other.
    alone = _simulate(system, {"a": _child(granted)}).calculate(granted, 2027)[0]
    for amount, expected in ((9_000, 0), (0, alone)):
        a = _child(granted, **{entered: amount})
        for others in ({}, {"b": {"age": 8, granted: 5_000}}):
            simulation = _simulate(system, {"a": a, **others})
            assert simulation.calculate(entered, 2027)[0] == amount
            assert simulation.calculate(granted, 2027)[0] == expected


def test_an_entered_care_benefit_asks_nothing_about_others(system):
    # On its own, the grant without weeks at 18 stops the run.
    teenager = {"age": 18, "receiving_youth_payment": True}
    with pytest.raises(ValueError):
        _simulate(system, {"b": teenager}).calculate(ORPHANS, 2027)
    people = {"a": {"age": 8, ORPHANS: 9_000}, "b": teenager}
    for period in ("2027", "year:2026-04"):
        simulation = _simulate(system, people, period=period)
        assert simulation.calculate(ORPHANS, period).tolist() == [9_000, 0]


def test_amounts_for_several_years_and_for_everybody(system):
    alone = _simulate(system, {"b": _child(ORPHANS)}).calculate(ORPHANS, 2027)[0]
    grant = {"age": {"2027": 8, "2028": 9}}
    grant["receiving_orphans_benefit"] = {"2027": True, "2028": True}
    people = {
        "a": {**grant, ORPHANS: {"2027": 9_000, "2028": None}},
        "b": {**grant, ORPHANS: {"2028": 0}},
    }
    simulation = Simulation(tax_benefit_system=system, situation={"people": people})
    assert simulation.calculate(ORPHANS, 2027).tolist() == [9_000, alone]
    later = simulation.calculate(ORPHANS, 2028)
    assert later[0] > 10_000 and later[1] == 0
    simulation = _simulate(system, {"a": _child(ORPHANS), "b": _child(ORPHANS)})
    simulation.set_input(ORPHANS, 2027, np.array([1_000.0, 2_000.0]))
    assert simulation.calculate(ORPHANS, 2027).tolist() == [1_000, 2_000]


def test_an_axis_over_one_persons_amount(system):
    axis = {"name": ORPHANS, "min": 0, "max": 9_000, "count": 2, "period": "2027"}
    people = {"a": _child(ORPHANS), "b": _child(ORPHANS)}
    simulation = _simulate(system, people)
    alone = simulation.calculate(ORPHANS, 2027)[1]
    situation = {
        "people": {
            k: {n: {"2027": v} for n, v in p.items()} for k, p in people.items()
        },
        "axes": [[axis]],
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    results = simulation.calculate(ORPHANS, 2027).reshape(2, 2)
    assert results.tolist() == [[0, alone], [9_000, alone]]
