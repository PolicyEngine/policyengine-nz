"""Schedule 4 Part 7 clauses 6A and 6B, effective from period 2028."""

import pytest
from policyengine_core import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

SPECIFIED = "accommodation_supplement_is_specified_person"
SUPPORTED = "accommodation_supplement_receives_supported_living_payment"
GRANT = "receiving_supported_living_payment"
SLP_OUTSIDE = "supported_living_payment_partner_has_super_or_veterans_pension"
COMMUNITY = "accommodation_supplement_is_community_spouse"
OUTSIDE = "jobseeker_partner_has_super_or_veterans_pension"
SUPER = {"age": 80, "receiving_nz_super": True}
VETERAN = {"receiving_veterans_pension": True}


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


@pytest.mark.parametrize(
    "applicant, other, specified, annual",
    [
        ({}, None, False, 5096),
        ({SUPPORTED: True}, None, True, 6552),
        (VETERAN, None, True, 6552),
        ({GRANT: True}, None, True, 6552),
        ({}, {GRANT: True}, True, 6552),
        ({"has_partner": True, SLP_OUTSIDE: True}, None, True, 6552),
        ({"receiving_jobseeker_support": True}, None, False, 5096),
        ({"receiving_nz_super": True}, None, False, 5096),  # Under 65
        ({"nz_superannuation": 10000}, None, True, 6552),
        ({**SUPER, SPECIFIED: False}, None, False, 5096),
        ({}, SUPER, True, 6552),
        ({}, {SUPPORTED: True}, True, 6552),
        ({"has_partner": False}, SUPER, False, 5096),
        ({"accommodation_supplement_is_partnered": False}, SUPER, False, 5096),
        ({COMMUNITY: True}, SUPER, False, 5096),
        ({COMMUNITY: True, "age": 70, "receiving_nz_super": True}, SUPER, True, 6552),
        ({COMMUNITY: True}, VETERAN, False, 5096),
        ({COMMUNITY: True}, {SUPPORTED: True}, False, 5096),
        ({COMMUNITY: True, SPECIFIED: True}, SUPER, True, 6552),
        ({"has_partner": True, OUTSIDE: True}, None, True, 6552),
        ({"has_partner": True, COMMUNITY: True, OUTSIDE: True}, None, False, 5096),
    ],
)
def test_homeowner(system, applicant, other, specified, annual):
    simulation = make_simulation(system, applicant, other)
    assert bool(simulation.calculate(SPECIFIED, "2028")[0]) == specified
    assert simulation.calculate("accommodation_supplement", "2028")[0] == annual


def test_community_spouse_renting(system):
    simulation = make_simulation(
        system, {COMMUNITY: True, "accommodation_supplement_is_homeowner": False}, SUPER
    )
    assert simulation.calculate("accommodation_supplement", "2028")[0] == 7280


def test_before_april_2027(system):
    simulation = make_simulation(system, {COMMUNITY: True}, SUPER, "2027")
    assert not simulation.calculate(SPECIFIED, "2027")[1]
    assert simulation.calculate("accommodation_supplement", "2027")[0] == 6552


# The formula replaces a flag carried over from an earlier year. The input for
# Supported Living Payment has no formula, so Core carries it over.
@pytest.mark.parametrize("year", [2027, 2028])
@pytest.mark.parametrize("reported, annual", [(SPECIFIED, 5096), (SUPPORTED, 6552)])
def test_only_the_payment_input_carries_over(system, year, reported, annual):
    simulation = make_simulation(system, {reported: True}, None, str(year))
    result = simulation.calculate("accommodation_supplement", str(year + 1))
    assert result[0] == annual


def make_simulation(system, applicant, other, year="2028"):
    # With a $400 base the 30% and 40% thresholds give $126 and $98 a week.
    people = {
        "applicant": {
            "age": 60,
            "has_partner": other is not None,
            "accommodation_supplement_area": 1,
            "accommodation_supplement_weekly_costs": 300,
            "accommodation_supplement_cash_assets": 2000,
            "accommodation_supplement_is_homeowner": True,
            "accommodation_supplement_assessed_weekly_base_rate": 400,
            **applicant,
        }
    }
    if other is not None:
        people["other"] = {
            "age": 80,
            "nz_super_in_long_term_residential_care": applicant.get(COMMUNITY, False),
            **other,
        }
    return Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                name: {key: {year: value} for key, value in inputs.items()}
                for name, inputs in people.items()
            },
            "benefit_units": {"unit": {"adults": list(people)}},
            "households": {"home": {"members": list(people)}},
        },
    )
