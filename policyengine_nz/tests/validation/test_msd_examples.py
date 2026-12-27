"""Work and Income examples for 1 April 2026 to 31 March 2027.

Ages within published categories and representative child ages are our
choices unless the example specifies them. Cut-out tables print the first
nil income. Positive entitlement one dollar below it is inferred.
"""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

YEAR = "2027"
JS = "jobseeker_support"
SPS = "sole_parent_support"
SUPER = "nz_superannuation"
AS = "accommodation_supplement"
BASE = "accommodation_supplement_weekly_base_rate"
REDUCTION = "accommodation_supplement_weekly_income_reduction"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def household(age, partner=None, children=(), **inputs):
    adults = [{"age": age, **inputs}]
    if partner:
        adults.append(partner)
    return adults, children


def simulate(system, home, *, js_income=None, **inputs):
    adults, children = home
    people = {f"adult{i}": dict(adult) for i, adult in enumerate(adults)}
    people["adult0"].update(inputs)
    if len(adults) == 2:
        for adult in people.values():
            adult["has_partner"] = True
    kids = {f"child{i}": {"age": age} for i, age in enumerate(children)}
    unit = {"adults": list(people), "children": list(kids)}
    if js_income is not None:
        unit["jobseeker_weekly_assessable_income"] = {YEAR: js_income}
    people.update(kids)
    return Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                name: {key: {YEAR: value} for key, value in person.items()}
                for name, person in people.items()
            },
            "benefit_units": {"unit": unit},
            "households": {"home": {"members": list(people)}},
        },
    )


def weekly(sim, variable):
    return sim.calculate(variable, YEAR).astype(float) / 52


def cents(amount):
    return pytest.approx(amount, abs=0.006)


# A. Rates at 1 April 2026 (updated 13 July 2026), read 25 December 2026.
# https://www.workandincome.govt.nz/products/benefit-rates/benefit-rates-april-2026.html
# Cut-outs at 1 April 2026, read 25 December 2026.
# https://map.workandincome.govt.nz/map/deskfile/main-benefits-cut-out-points/jobseeker-support-cut-out-points-current.html
# https://map.workandincome.govt.nz/map/deskfile/main-benefits-cut-out-points/sole-parent-support-cut-out-points-current.html
def jobseeker(age=40, **facts):
    return household(age, receiving_jobseeker_support=True, **facts)


single = jobseeker()
couple = jobseeker(partner={"age": 40})
family = jobseeker(partner={"age": 40}, children=(8,))
pensioner = {"age": 66, "receiving_nz_super": True}
parent = jobseeker(is_sole_parent=True, children=(15,))
sps = household(30, receiving_sole_parent_support=True, children=(8,))


@pytest.mark.parametrize(
    "home,benefit,net,gross,cutout",
    [
        pytest.param(
            jobseeker(19, jobseeker_lives_with_parent=True),
            JS,
            276.46,
            309.65,
            555,
            id="1-home",
        ),
        pytest.param(jobseeker(22), JS, 324.50, 367.88, 624, id="2-young"),
        pytest.param(single, JS, 372.55, 426.12, 693, id="3-single"),
        pytest.param(
            jobseeker(60, jobseeker_2013_transfer=True),
            JS,
            384.52,
            None,
            761,
            id="4-transfer",
        ),
        pytest.param(couple, JS, 633.94, 717.50, 1066, id="5-couple"),
        pytest.param(family, JS, 669.40, 760.48, 1117, id="6-family"),
        pytest.param(
            jobseeker(partner=pensioner, children=(8,)),
            JS,
            334.70,
            380.24,
            1117,
            id="7-super",
        ),
        pytest.param(parent, JS, 521.52, 606.69, 957, id="8-parent"),
        pytest.param(sps, SPS, 521.52, 606.69, 957, id="9-sps"),
    ],
)
def test_rates_and_cutouts(system, home, benefit, net, gross, cutout):
    sim = simulate(system, home)
    paid = weekly(sim, benefit)
    assert paid.sum() == cents(net)
    if gross is not None:
        before_tax = paid + weekly(sim, benefit + "_tax")
        assert before_tax.sum() == cents(gross)
    if home in (couple, family):
        for i in (0, 1):
            assert paid[i] == cents(net / 2)
            assert before_tax[i] == cents(gross / 2)

    key = (
        "js_income" if benefit == JS else "sole_parent_support_weekly_assessable_income"
    )
    for income in (cutout, cutout - 1):
        amount = weekly(simulate(system, home, **{key: income}), benefit).sum()
        if income == cutout:
            assert amount == cents(0)
        else:
            assert amount > 0


@pytest.mark.parametrize("income", [49736, 49735], ids=["9-annual", "9-below"])
def test_annual_cutout(system, income):
    amount = weekly(simulate(system, sps, employment_income=income), SPS)[0]
    if income == 49736:
        assert amount == cents(0)
    else:
        assert amount > 0


# B. Undated, 2026-27 thresholds, read 25 December 2026.
# https://map.workandincome.govt.nz/map/income-support/main-benefits/jobseeker-support/weekly-income-example-single-clients-and-couples-01.html
# https://map.workandincome.govt.nz/map/income-support/main-benefits/jobseeker-support/weekly-income-example-sole-parents-01.html
# Row 14 at 1 April 2026, read 25 December 2026.
# https://map.workandincome.govt.nz/map/income-support/main-benefits/jobseeker-support/jobseeker-support-client-with-new-zealand-superannuation-partner-income-assessment.html
mixed = jobseeker(partner=pensioner)


@pytest.mark.parametrize(
    "home,income,fall",
    [
        pytest.param(single, 250, 63, id="10-single"),
        pytest.param(single, 500, 238, id="11-single"),
        pytest.param(parent, 350, 97, id="12-parent"),
        pytest.param(parent, 400, 132, id="13-parent"),
        pytest.param(mixed, 275, 40.25, id="14-super"),
    ],
)
def test_jobseeker_reduction(system, home, income, fall):
    full = weekly(simulate(system, home, js_income=0), JS)[0]
    sim = simulate(system, home, js_income=income)
    reduced = weekly(sim, JS)[0]
    assert full - reduced == cents(fall)
    if home == mixed:
        assert reduced == cents(276.72)
        assert weekly(sim, SUPER)[1] == cents(492.14)


# C. Entry thresholds at 1 April 2026, updated 13 July 2026, read 25 December 2026.
# https://www.workandincome.govt.nz/products/benefit-rates/benefit-rates-april-2026.html
@pytest.mark.parametrize(
    "home,rent,mortgage",
    [
        pytest.param(single, 93, 112, id="15-single"),
        pytest.param(couple, 158, 190, id="16-couple"),
        pytest.param(parent, 168, 202, id="17-jobseeker"),
        pytest.param(sps, 168, 202, id="17-sps"),
        pytest.param(family, 205, 247, id="18-family"),
    ],
)
def test_entry_thresholds(system, home, rent, mortgage):
    base = float(simulate(system, home).calculate(BASE, YEAR)[0])
    assert round(base * 0.25) == rent
    assert round(base * 0.30) == mortgage


def housing(system, home, area, costs, assets=0, **inputs):
    return simulate(
        system,
        home,
        accommodation_supplement_area=area,
        accommodation_supplement_weekly_costs=costs,
        accommodation_supplement_cash_assets=assets,
        **inputs,
    )


# D. Non-beneficiaries at 1 April 2026, read 25 December 2026.
# https://map.workandincome.govt.nz/map/deskfile/extra-help-information/accommodation-supplement-tables/income-cut-out-points-for-non-beneficiaries-curren.html
# We chose $1,000 costs to reach every cap, zero assets and one applicant
# reporting the whole household's income. Pairs are (maximum, cut-out).
@pytest.mark.parametrize("area", range(1, 5))
@pytest.mark.parametrize(
    "home,start,areas",
    [
        pytest.param(
            household(35),
            693,
            [(165, 1353), (105, 1113), (80, 1013), (70, 973)],
            id="19-single",
        ),
        pytest.param(
            household(35, partner={"age": 35}),
            1066,
            [(235, 2006), (155, 1686), (105, 1486), (80, 1386)],
            id="20-couple",
        ),
        pytest.param(
            household(35, partner={"age": 35}, children=(8,)),
            1117,
            [(305, 2337), (220, 1997), (160, 1757), (120, 1597)],
            id="21-family",
        ),
        pytest.param(
            household(35, children=(8,), is_sole_parent=True),
            906,
            [(235, 1846), (155, 1526), (105, 1326), (80, 1226)],
            id="22-one-child",
        ),
        pytest.param(
            household(35, children=(8, 5), is_sole_parent=True),
            906,
            [(305, 2126), (220, 1786), (160, 1546), (120, 1386)],
            id="23-two-children",
        ),
    ],
)
def test_area_rates(system, home, start, areas, area):
    maximum, cutout = areas[area - 1]
    for income, expected in [(start, maximum), (cutout, 0), (cutout - 1, 1)]:
        sim = housing(
            system,
            home,
            area,
            1000,
            accommodation_supplement_assessed_weekly_income=income,
        )
        assert weekly(sim, AS)[0] == expected, income


# E. Rows 24-29 at 1 April 2026, read 25 December 2026, in row order.
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/example-calculating-rate-01.html
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/example-calculating-income-changes-non-beneficiari-01.html
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/examples-new-zealand-superannuation-and-veterans-p-01.html
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/examples-new-zealand-superannuation-or-veterans-pension-partner-gets-different-benefit.html
# We assume zero assets. Lev's $400 board counts at 62%. The renter's
# age (26) is given. We chose 70 for Super recipients and 60 for partners.
alone = household(70, receiving_nz_super=True, living_alone=True)
working_alone = household(
    70, receiving_nz_super=True, living_alone=True, employment_income=200 * 52
)
renter = household(26, employment_income=750 * 52)
working_partner = household(
    70, receiving_nz_super=True, partner={"age": 60, "employment_income": 1100 * 52}
)
saved = household(
    70,
    receiving_nz_super=True,
    nz_super_saved_couple_rate_eligible=True,
    employment_income=75 * 52,
    partner={"age": 60},
)
with_jobseeker = household(
    70,
    receiving_nz_super=True,
    partner={"age": 60, "receiving_jobseeker_support": True},
)


@pytest.mark.parametrize(
    "home,area,costs,expected",
    [
        pytest.param(sps, 1, 248, 56, id="24-board"),
        pytest.param(renter, 1, 180, 47, id="25-rent"),
        pytest.param(
            working_alone,
            1,
            150,
            8,
            id="26-alone",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "Model $0. The base rate counts NZ Super before tax, so the "
                    "threshold is $161.84. MSD's $139 matches the rate after tax."
                ),
            ),
        ),
        pytest.param(working_partner, 1, 250, 0, id="27-partner"),
        pytest.param(
            saved,
            2,
            220,
            12,
            id="28-saved",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "Model $0. The base rate counts twice the ordinary couple rate "
                    "before tax, so the threshold is $246.07. MSD's $203 matches "
                    "the saved couple rate after tax."
                ),
            ),
        ),
        pytest.param(
            with_jobseeker,
            1,
            400,
            150,
            id="29-mixed",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "Model $139. The base rate adds NZ Super before tax to Jobseeker "
                    "Support after tax, so the threshold is $202.28. MSD's $186 "
                    "matches both rates after tax."
                ),
            ),
        ),
    ],
)
def test_supplement(system, home, area, costs, expected):
    assert weekly(housing(system, home, area, costs), AS)[0] == expected


@pytest.mark.parametrize(
    "home,costs,variable,expected",
    [
        pytest.param(renter, 180, REDUCTION, 14.25, id="25-reduction"),
        pytest.param(working_alone, 150, SUPER, 647.37, id="26-gross"),
    ],
)
def test_worked_amounts(system, home, costs, variable, expected):
    sim = housing(system, home, 1, costs)
    amount = weekly(sim, SUPER) if variable == SUPER else sim.calculate(variable, YEAR)
    assert amount[0] == cents(expected)


# Rows 30-32 undated, read 25 December 2026.
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/example-calculating-value-of-assets-beneficiaries-01.html
# https://map.workandincome.govt.nz/map/income-support/extra-help/accommodation-supplement/example-calculating-income-from-assets-non-benefic-01.html
# https://map.workandincome.govt.nz/map/deskfile/extra-help-information/accommodation-supplement-tables/cash-asset-limit.html
# We chose the benefits, Area 2 and rents, and compare with zero assets
# or the first dollar over the published limit.
@pytest.mark.parametrize(
    "home,rent,paid,excluded",
    [
        pytest.param(single, 200, 0, 9000, id="30-assets"),
        pytest.param(single, 200, 8100, 8101, id="32-single"),
        pytest.param(couple, 300, 16200, 16201, id="32-couple"),
        pytest.param(parent, 300, 16200, 16201, id="32-parent"),
    ],
)
def test_asset_limits(system, home, rent, paid, excluded):
    assert weekly(housing(system, home, 2, rent, paid), AS)[0] > 0
    assert weekly(housing(system, home, 2, rent, excluded), AS)[0] == 0


@pytest.mark.parametrize(
    "assets,reduction",
    [
        pytest.param(3100, 1, id="31-assets"),
        pytest.param(0, 0, id="31-control"),
    ],
)
def test_income_from_assets(system, assets, reduction):
    # We chose pay at the $693 threshold to isolate 25% of the published $4.
    sim = housing(system, household(35, employment_income=693 * 52), 2, 200, assets)
    assert sim.calculate(REDUCTION, YEAR)[0] == cents(reduction)


# F. Current rates at 1 May 2022 and winter 2026, read 25 December 2026.
# https://map.workandincome.govt.nz/map/deskfile/extra-help-information/winter-energy-payment-tables/winter-energy-payment-rates-current.html
# https://www.workandincome.govt.nz/products/a-z-benefits/winter-energy-payment.html
# We chose the recipients above and a couple aged 70 and 68. Eligibility
# follows from the benefits alone, including Sole Parent Support.
both_super = household(
    70, receiving_nz_super=True, partner={"age": 68, "receiving_nz_super": True}
)


@pytest.mark.parametrize(
    "home,frequency,expected",
    [
        pytest.param(single, "weekly", 20.46, id="33-single"),
        pytest.param(couple, "weekly", 31.82, id="34-couple"),
        pytest.param(parent, "weekly", 31.82, id="34-parent"),
        pytest.param(sps, "weekly", 31.82, id="34-sps"),
        pytest.param(
            alone,
            "fortnightly",
            40.92,
            id="35-alone",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "Model $40.91, as section 74(2)(b) and (3) of the Social Security "
                    "Act 2018 requires ($450 / 11, rounded up to the cent). MSD "
                    "prints twice $20.46. Do not change the model for this row."
                ),
            ),
        ),
        pytest.param(both_super, "fortnightly", 63.64, id="36-couple"),
    ],
)
def test_winter_instalment(system, home, frequency, expected):
    sim = simulate(system, home)
    payments = sim.calculate(f"winter_energy_payment_{frequency}_instalment", YEAR)
    assert payments.sum() == cents(expected)
    if len(home[0]) == 2:
        assert (payments > 0).sum() == 1


@pytest.mark.parametrize(
    "home,expected",
    [
        pytest.param(single, 450, id="33-single"),
        pytest.param(couple, 700, id="34-couple"),
        pytest.param(parent, 700, id="34-parent"),
        pytest.param(sps, 700, id="34-sps"),
        pytest.param(alone, 450, id="35-alone"),
        pytest.param(both_super, 700, id="36-couple"),
    ],
)
def test_winter_rate(system, home, expected):
    sim = simulate(system, home)
    recipient = 0
    if len(home[0]) == 2:
        recipient = sim.calculate("winter_energy_payment", YEAR).argmax()
    assert sim.calculate("winter_energy_payment_rate", YEAR)[recipient] == cents(
        expected
    )
