"""Regulation 17 and Work and Income's Accommodation Supplement tables."""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

SUPER = dict(age=70, receiving_nz_super=True)
ALONE = dict(**SUPER, living_alone=True)
SAVED = dict(**SUPER, has_partner=True, nz_super_saved_couple_rate_eligible=True)
EARLY = dict(**SAVED, nz_super_saved_couple_pre_1991=True)
PARTNER = dict(age=60)
JOB = dict(age=60, receiving_jobseeker_support=True)
SPS = dict(age=60, receiving_sole_parent_support=True)
BASE = "accommodation_supplement_weekly_base_rate"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


@pytest.mark.parametrize(
    "year, applicant, partner, child, area, costs, base, weekly",
    [
        # Work and Income, NZ Super examples 1 and 3, then different benefits 1.
        (2027, dict(**ALONE, employment_income=10400), None, False, 1, 150, 555.15, 8),
        (
            2027,
            dict(**SAVED, employment_income=3900),
            PARTNER,
            False,
            2,
            220,
            812.06,
            12,
        ),
        (2027, SUPER, JOB, False, 1, 400, 744.01, 150),
        (2027, SUPER, None, False, 2, 200, 512.45, 51),
        (2027, SUPER, SUPER, False, 1, 300, 854.08, 61),
        (2027, EARLY, PARTNER, False, 2, 220, 854.08, 5),
        (2027, SAVED, None, False, 2, 220, 812.06, 12),
        (2027, EARLY, None, False, 2, 220, 854.08, 5),
        (2027, PARTNER, SAVED, False, 2, 220, 812.06, 12),
        (2027, PARTNER, EARLY, False, 2, 220, 854.08, 5),
        (
            2027,
            dict(**ALONE, accommodation_supplement_is_homeowner=True),
            None,
            False,
            1,
            250,
            555.15,
            59,
        ),
        (2027, SUPER, None, True, 2, 250, 512.45 + 7921 / 52, 59),
        (2027, JOB, SUPER, False, 1, 400, 744.01, 150),
        (2027, SPS, SUPER, True, 1, 400, 1100.8869, 88),
        (2027, dict(**JOB, is_sole_parent=True), SUPER, True, 1, 400, 1100.8869, 88),
        (2027, SUPER, PARTNER, False, 2, 200, 427.04, 66),
        (2025, ALONE, None, False, 1, 150, 521.62, 14),
        (2026, SUPER, None, False, 2, 200, 497.00, 54),
        (2027, dict(JOB, age=30), None, False, 2, 200, 372.55, 75),
        (
            2027,
            dict(**SUPER, accommodation_supplement_assessed_weekly_base_rate=400),
            None,
            False,
            2,
            200,
            400,
            70,
        ),
        (
            2027,
            dict(**ALONE, nz_super_hospital_weeks=20),
            None,
            False,
            1,
            150,
            555.15,
            8,
        ),
        (2027, SAVED, SUPER, False, 1, 300, 854.08, 61),
    ],
)
def test_base_and_payment(
    system, year, applicant, partner, child, area, costs, base, weekly
):
    year = str(year)
    people = {
        "applicant": dict(
            applicant,
            accommodation_supplement_area=area,
            accommodation_supplement_weekly_costs=costs,
            accommodation_supplement_cash_assets=0,
        )
    }
    if partner:
        people["applicant"]["has_partner"] = True
        people["partner"] = dict(partner, has_partner=True)
    unit = {"adults": list(people)}
    if child:
        people["child"] = dict(age=5)
        unit["children"] = ["child"]
    household = {"members": list(people)}
    # This unrelated Jobseeker recipient must keep the same base in every run.
    people["other"] = dict(JOB, age=30)
    sim = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                name: {k: {year: v} for k, v in inputs.items()}
                for name, inputs in people.items()
            },
            "benefit_units": {"unit": unit, "other": {"adults": ["other"]}},
            "households": {"home": household, "other": {"members": ["other"]}},
        },
    )
    rates = sim.calculate(BASE, year)
    assert rates[0] == pytest.approx(base)
    assert sim.calculate("accommodation_supplement", year)[0] == weekly * 52
    if year == "2027":
        assert rates[-1] == pytest.approx(372.55)


# Work and Income Accommodation Supplement tables for NZ Super and couples
# on different benefits, including the mid-year tax change on 31 July 2024.
@pytest.mark.parametrize(
    "date, alone, sharing, couple, saved, mixed",
    [
        ("2022-04-01", (116, 139), (107, 128), (178, 214), (169, 203), 156),
        ("2023-04-01", (124, 149), (115, 137), (191, 229), (181, 218), 167),
        ("2024-04-01", (130, 156), (120, 144), (200, 240), (190, 228), 175),
        ("2024-07-31", (130, 156), (120, 144), (201, 241), (191, 229), 176),
        ("2025-04-01", (135, 162), (124, 149), (207, 249), (197, 236), 180),
        ("2026-04-01", (139, 167), (128, 154), (214, 256), (203, 244), 186),
    ],
)
def test_printed_thresholds(system, date, alone, sharing, couple, saved, mixed):
    msd = system.parameters(date).gov.msd
    rates = msd.superannuation.after_tax_rates
    for amount, expected in [
        (rates.single_living_alone, alone),
        (rates.single_sharing, sharing),
        (2 * rates.couple_each, couple),
        (rates.saved_couple_pre_1991, couple),
        (rates.saved_couple, saved),
    ]:
        assert (round(amount * 0.25), round(amount * 0.30)) == expected
    job = msd.jobseeker.payment_rates.rates.couple_one_eligible
    assert round((rates.couple_each + job) * 0.25) == mixed
