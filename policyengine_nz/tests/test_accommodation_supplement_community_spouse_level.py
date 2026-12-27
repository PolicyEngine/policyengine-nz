"""Regulation 18 income levels and annual payable Accommodation Supplement."""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

LEVEL = "accommodation_supplement_weekly_income_level"
REDUCTION = "accommodation_supplement_weekly_income_reduction"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def renter(
    system,
    income=1000,
    period="2027",
    linked=True,
    reverse=False,
    child=False,
    partner_benefit=None,
    **inputs,
):
    applicant = {
        "age": 60,
        "has_partner": True,
        "accommodation_supplement_is_community_spouse": True,
        "accommodation_supplement_area": 1,
        "accommodation_supplement_weekly_costs": 300,
        "accommodation_supplement_cash_assets": 2000,
        "accommodation_supplement_assessed_weekly_income": income,
        **inputs,
    }
    people = {"applicant": {k: {period: v} for k, v in applicant.items()}}
    if linked:
        people["partner"] = {
            "age": {period: 80},
            "accommodation_supplement_assessed_weekly_income": {period: 500},
        }
        if partner_benefit:
            people["partner"][partner_benefit] = {period: True}
    if reverse:
        people = dict(reversed(people.items()))
    unit = {"adults": list(people)}
    if child:
        people["child"] = {"age": {period: 5}}
        unit["children"] = ["child"]
    sim = Simulation(
        tax_benefit_system=system,
        situation={"people": people, "benefit_units": {"unit": unit}},
    )
    index = list(people).index("applicant")
    return lambda variable: sim.calculate(variable, period)[index]


@pytest.mark.parametrize(
    "income, reduction, weekly",
    [
        (693, 0, 145),
        (694, 0.25, 145),
        (1000, 76.75, 69),
        (1066, 93.25, 52),
        (1272, 144.75, 1),
        (1273, 145, 0),
    ],
)
def test_income_boundaries(system, income, reduction, weekly):
    value = renter(system, income)
    assert value("accommodation_supplement_weekly_base_rate") == pytest.approx(372.55)
    assert value("accommodation_supplement_weekly_before_abatement") == pytest.approx(
        144.80375
    )
    assert value(LEVEL) == 693
    assert value(REDUCTION) == reduction
    assert value("accommodation_supplement") == weekly * 52


@pytest.mark.parametrize(
    "options, level, reduction, weekly",
    [
        (dict(reverse=True), 693, 76.75, 69),
        (dict(partner_benefit="receiving_nz_super"), 693, 76.75, 69),
        (dict(partner_benefit="receiving_jobseeker_support"), 693, 76.75, 69),
        (dict(linked=False), 693, 76.75, 69),
        (dict(linked=False, jobseeker_partner_has_main_benefit=True), 693, 76.75, 69),
        (dict(child=True), 906, 23.5, 69),
        (dict(child=True, income=1117), 906, 52.75, 40),
        (dict(accommodation_supplement_cash_assets=5500), 693, 77, 68),
        (dict(period="2023", income=700), 610, 22.5, 133),
        (dict(income=0, receiving_jobseeker_support=True), 693, 0, 145),
        (
            dict(accommodation_supplement_is_community_spouse=False, income=566),
            1066,
            0,
            100,
        ),
        (
            dict(
                linked=False,
                has_partner=False,
                accommodation_supplement_is_community_spouse=False,
            ),
            693,
            76.75,
            69,
        ),
        ({LEVEL: 900}, 900, 25, 120),
        ({REDUCTION: 10}, 693, 10, 135),
    ],
)
def test_level_and_payment(system, options, level, reduction, weekly):
    value = renter(system, **options)
    assert value(LEVEL) == level
    assert value(REDUCTION) == reduction
    assert value("accommodation_supplement") == weekly * 52


def test_regulation_scope(system):
    assert renter(system, period="year:2022-04")(LEVEL) == 926
    assert (
        renter(system, accommodation_supplement_outside_2022_amendment=True)(LEVEL)
        == 693
    )


def test_sole_parent_uses_income_test_3(system):
    assert renter(system, child=True, is_sole_parent=True)(LEVEL) == 906


def test_unrelated_housemates(system):
    sim = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "adult": {"age": {"2027": 60}},
                "parent": {"age": {"2027": 35}},
                "child": {"age": {"2027": 5}},
            },
            "households": {"home": {"members": ["adult", "parent", "child"]}},
            "benefit_units": {
                "one": {"adults": ["adult"]},
                "two": {"adults": ["parent"], "children": ["child"]},
            },
        },
    )
    assert list(sim.calculate(LEVEL, "2027")[:2]) == [693, 906]
