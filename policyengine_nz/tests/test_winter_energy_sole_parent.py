"""Winter Energy Payment for Sole Parent Support recipients (SSA ss 71-74)."""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _family(period="2027", *, adults=("parent",), child=True, **inputs):
    parent = {"age": 30, "receiving_sole_parent_support": True, **inputs}
    people = {}
    for adult in adults:
        values = parent if adult == "parent" else {"age": 30}
        people[adult] = {name: {period: value} for name, value in values.items()}
        if len(adults) == 2:
            people[adult]["has_partner"] = {period: True}
        if adult == "jobseeker":
            people[adult]["receiving_jobseeker_support"] = {period: True}
    unit = {"adults": list(adults)}
    if child:
        people["child"] = {"age": {period: 5}}
        unit["children"] = ["child"]
    return {
        "people": people,
        "benefit_units": {"unit": unit},
        "households": {"home": {"members": list(people)}},
    }


def _simulate(situation):
    return Simulation(
        situation=situation, tax_benefit_system=NewZealandTaxBenefitSystem()
    )


def _check(sim, period, entitled, weekly, payment, rate=700, index=0):
    def value(name):
        return sim.calculate(name, period)[index]

    assert bool(value("entitled_to_winter_energy_payment")) is entitled
    assert value("winter_energy_payment_rate") == pytest.approx(rate, abs=0.001)
    assert value("winter_energy_payment_weekly_instalment") == pytest.approx(
        weekly, abs=0.001
    )
    assert value("winter_energy_payment") == pytest.approx(payment, abs=0.005)


@pytest.mark.parametrize(
    "inputs, support, payment",
    [
        ({}, 27119.04, 700.04),
        ({"sole_parent_support_weekly_assessable_income": 956}, 16.64, 700.04),
        ({"sole_parent_support_weekly_assessable_income": 957}, 0, 0),
        ({"age": 19}, 0, 0),
        (
            {"winter_energy_payment_receiving_other_qualifying_benefit": True},
            27119.04,
            700.04,
        ),
        (
            {"winter_energy_payment_qualifying_benefit_status": "NOT_PAYABLE"},
            27119.04,
            0,
        ),
        ({"winter_energy_payment_opted_out": True}, 27119.04, 0),
        ({"winter_energy_payment_absent_days": 35}, 27119.04, 668.22),
        ({"child": False, "is_sole_parent": True}, 27119.04, 700.04),
    ],
)
def test_parent(inputs, support, payment):
    sim = _simulate(_family(**inputs))
    assert sim.calculate("sole_parent_support", "2027")[0] == pytest.approx(
        support, abs=0.01
    )
    _check(sim, "2027", payment > 0, 31.82 if payment else 0, payment)


def test_first_year_with_modelled_support():
    sim = _simulate(_family("2023"))
    assert sim.calculate("sole_parent_support", "2023")[0] == pytest.approx(
        22929.92, abs=0.01
    )
    _check(sim, "2023", True, 31.82, 700.04)


@pytest.mark.parametrize(
    "period, rate, weekly, payment",
    [("2022", 700, 31.82, 700.04), ("2021", 1400, 63.64, 1400.08)],
)
def test_grant_before_modelled_rates(period, rate, weekly, payment):
    sim = _simulate(_family(period))
    _check(sim, period, True, weekly, payment, rate=rate)


@pytest.mark.parametrize(
    "adults",
    [("parent", "partner"), ("parent", "jobseeker"), ("jobseeker", "parent")],
)
def test_only_first_adult_paid(adults):
    sim = _simulate(_family(adults=adults))
    assert sim.calculate("sole_parent_support", "2027")[
        adults.index("parent")
    ] == pytest.approx(27119.04, abs=0.01)
    _check(sim, "2027", True, 31.82, 700.04)
    _check(sim, "2027", False, 0, 0, index=1)


def test_separate_households():
    situation = _family()
    for adult in ("single", "jobseeker"):
        situation["people"][adult] = {"age": {"2027": 30}}
        situation["benefit_units"][adult] = {"adults": [adult]}
        situation["households"][adult] = {"members": [adult]}
    situation["people"]["jobseeker"]["receiving_jobseeker_support"] = {"2027": True}
    sim = _simulate(situation)
    assert list(sim.calculate("winter_energy_payment", "2027")) == pytest.approx(
        [700.04, 0, 0, 450.12], abs=0.005
    )
