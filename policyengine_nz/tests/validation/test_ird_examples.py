"""Inland Revenue examples for 1 April 2026 to 31 March 2027.

Ages are at 31 March 2027. We use age 35 for adults and wages for
unspecified income. Annual amounts are in dollars, including cents.
"""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

YEAR = "2027"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _person(age, **inputs):
    return {"age": {YEAR: age}, **{k: {YEAR: v} for k, v in inputs.items()}}


def _worker(wages, **inputs):
    return _person(35, employment_income=wages, **inputs)


def _household(system, parents, children=()):
    adults = {f"adult{i}": person for i, person in enumerate(parents)}
    kids = {f"child{i}": person for i, person in enumerate(children)}
    family = {"parents": list(adults), "children": list(kids)}
    sim = Simulation(
        tax_benefit_system=system,
        situation={"people": {**adults, **kids}, "families": {"family": family}},
    )

    def amount(variable):
        # Family amounts or the first adult's personal amounts.
        return float(sim.calculate(variable, YEAR)[0])

    return amount


def _truncated(actual, printed, unit=1):
    # Allow a tenth of a cent for float32 storage, and in row 38 for the
    # maximum levy, which Inland Revenue rounds (exact figure $1,181.49995).
    assert printed - 0.001 <= actual < printed + unit


def _credit(annual, expected, weekly):
    assert annual == pytest.approx(expected, abs=0.01)
    _truncated(annual / 52, weekly)


# A. Worked examples, read 25 December 2026.
# https://www.ird.govt.nz/working-for-families/types/family-tax-credit (25 February 2026)
# https://www.ird.govt.nz/working-for-families/types/in-work-tax-credit (24 March 2026)
# The $7,670 In-Work amount holds unless an Order in Council ends it early.
# We split each couple's $100,000 equally and assume Jaimee is single.
# Sarah's 7-month-old and Brooklyn's 3-year-old have chosen birth dates
# for full-year care and, for Brooklyn, no Best Start eligibility.
@pytest.mark.parametrize(
    "parents, children, ftc, iwtc",
    [
        pytest.param(
            [_worker(37_800)],
            [_person(4), _person(1, child_birth_date="2025-09-01")],
            (14_375, 276),
            None,
            id="1-Sarah",
        ),
        pytest.param(
            [_worker(50_000), _worker(50_000)],
            [_person(13), _person(9), _person(7)],
            (5_676.50, 109),
            None,
            id="2-Rahui",
        ),
        pytest.param(
            [_worker(50_000), _worker(50_000)],
            [_person(9), _person(6)],
            (0, 0),
            (6_892.50, 132),
            id="3-Claire-and-Laura",
        ),
        pytest.param(
            [_worker(41_600)],
            [_person(age) for age in (13, 10, 8, 4, 1)],
            None,
            (9_230, 177),
            id="4-Jaimee",
        ),
        pytest.param(
            [_worker(47_000)],
            [_person(4, child_birth_date="2023-01-01", wff_care_payment_child=True)],
            (0, 0),
            (7_092.50, 136),
            id="5-Brooklyn",
        ),
    ],
)
def test_worked_credits(system, parents, children, ftc, iwtc):
    amount = _household(system, parents, children)
    if ftc is not None:
        _credit(amount("family_tax_credit"), *ftc)
    if iwtc is not None:
        _credit(amount("in_work_tax_credit"), *iwtc)


# B. IR271 p. 1, April 2026, read 25 December 2026.
# https://www.ird.govt.nz/-/media/project/ir/home/documents/forms-and-guides/ir200---ir299/ir271/ir271-2027.pdf
# Use each band's upper income and read blanks as zero. We chose a single
# earner and distinct ages outside Best Start for the listed child counts.
@pytest.mark.parametrize(
    "count, income, ftc, iwtc",
    [
        pytest.param(1, 45_500, 149, 147, id="6"),
        pytest.param(1, 74_000, 0, 145, id="7"),
        pytest.param(1, 101_000, 0, 3, id="8"),
        pytest.param(2, 98_000, 0, 143, id="9"),
        pytest.param(3, 119_000, 8, 147, id="10"),
        pytest.param(4, 120_500, 124, 162, id="11"),
        pytest.param(5, 80_000, 463, 177, id="12"),
        pytest.param(6, 120_500, 373, 192, id="13"),
    ],
)
def test_weekly_credits(system, count, income, ftc, iwtc):
    children = [_person(5 + i) for i in range(count)]
    amount = _household(system, [_worker(income)], children)
    _truncated(amount("family_tax_credit") / 52, ftc)
    _truncated(amount("in_work_tax_credit") / 52, iwtc)


# C. Minimum family tax credit, read 25 December 2026.
# https://www.ird.govt.nz/working-for-families/types/minimum-family-tax-credit (25 February 2026)
# IR271 p. 2, April 2026:
# https://www.ird.govt.nz/-/media/project/ir/home/documents/forms-and-guides/ir200---ir299/ir271/ir271-2027.pdf
# Both worked examples specify 22 hours of paid employment. Jeremy's
# child support enters family income after tax.
@pytest.mark.parametrize(
    "parent, ages, tax, net, annual, weekly",
    [
        pytest.param(
            _worker(
                27_000, mftc_paye_hours_per_week=22, mftc_mb1_amount_received=1_000
            ),
            (9, 4),
            3_633,
            24_367,
            12_237,
            235,
            id="14-Jeremy",
        ),
        pytest.param(
            _worker(31_000, mftc_paye_hours_per_week=22, self_employment_income=2_000),
            (15, 10, 3),
            4_683,
            28_317,
            8_287,
            159,
            id="15-Casey",
        ),
    ],
)
def test_minimum_credit(system, parent, ages, tax, net, annual, weekly):
    amount = _household(system, [parent], [_person(age) for age in ages])
    assert amount("income_tax") == pytest.approx(tax, abs=0.01)
    assert amount("mftc_net_family_scheme_income") == pytest.approx(net, abs=0.01)
    _credit(amount("minimum_family_tax_credit"), annual, weekly)


# Match the top income to the second payment in each range. We chose
# one child aged 8 and 20 hours of wages (30 with a non-earning partner).
@pytest.mark.parametrize(
    "income, couple, weekly",
    [
        pytest.param(9_500, False, 540, id="16"),
        pytest.param(27_500, False, 246, id="17"),
        pytest.param(38_000, True, 80, id="18"),
        pytest.param(43_044, False, 0, id="19"),
    ],
)
def test_weekly_minimum_credit(system, income, couple, weekly):
    parents = [_worker(income, mftc_paye_hours_per_week=30 if couple else 20)]
    if couple:
        parents.append(_worker(0))
    amount = _household(system, parents, [_person(8)])
    _truncated(amount("minimum_family_tax_credit") / 52, weekly)


# D. Best Start, read 25 December 2026.
# https://www.ird.govt.nz/working-for-families/types/best-start (25 February 2026)
# IR271 p. 2, April 2026:
# https://www.ird.govt.nz/-/media/project/ir/home/documents/forms-and-guides/ir200---ir299/ir271/ir271-2027.pdf
# We chose one earner and births on 1 April for a full income-tested year.
# The Farajs are a couple. One parent here gives the same amount.
@pytest.mark.parametrize(
    "count, income, weekly, fortnightly",
    [
        # Faraj's baby was born 1 June 2026 with paid parental leave to
        # 14 October. Best Start here ignores leave, so check only the full-year rate.
        pytest.param(1, 83_500, 59, None, id="20-Faraj"),
        pytest.param(1, 80_000, 73, 146, id="21"),
        pytest.param(2, 78_500, 154, 309, id="22"),
        pytest.param(2, 116_000, 5, 11, id="23"),
        pytest.param(3, 120_500, 65, 130, id="24"),
    ],
)
def test_best_start(system, count, income, weekly, fortnightly):
    children = [_person(0, child_birth_date="2026-04-01") for _ in range(count)]
    annual = _household(system, [_worker(income)], children)("best_start")
    if fortnightly is None:
        _credit(annual, 3_096, weekly)
    else:
        # IR271 uses days at the band maximum. Dividing by 52 gives $155 in row 22.
        _truncated(annual * 7 / 365, weekly)
        _truncated(annual * 14 / 365, fortnightly)


# E. FamilyBoost, read 25 December 2026.
# October 2025, p. 4, table 2:
# https://www.taxpolicy.ird.govt.nz/-/media/project/ir/tp/publications/2025/act-commentary-familyboost-tax-bill.pdf
# https://www.ird.govt.nz/familyboost/how-much-familyboost-can-you-claim (9 April 2026)
# Repeat each published quarter four times with table 1's $3,900 maximum fees.
@pytest.mark.parametrize(
    "income, quarterly",
    [
        pytest.param(35_000, 1_560, id="25"),
        pytest.param(40_000, 1_210, id="26"),
        pytest.param(45_000, 860, id="27"),
        pytest.param(50_000, 510, id="28"),
        pytest.param(55_000, 160, id="29"),
        pytest.param(57_286, 0, id="30"),
    ],
)
def test_familyboost(system, income, quarterly):
    claimant = _person(
        35,
        familyboost_quarterly_tax_credit_income=income,
        familyboost_annual_ece_fees=15_600,
    )
    amount = _household(system, [claimant])
    assert amount("familyboost_tax_credit") == pytest.approx(4 * quarterly, abs=0.01)


# F. PAYE, ACC and independent earner credit, read 25 December 2026.
# IR340, April 2026 (rows 31 to 38 on pp. 17, 20, 27, 37, 38, 43, 81 and 103):
# https://www.ird.govt.nz/-/media/project/ir/home/documents/forms-and-guides/ir300---ir399/ir340/ir340-apr-2026.pdf
# IR335, September 2026, pp. 24 and 28 (John and Lani, code_m):
# https://www.ird.govt.nz/-/media/project/ir/home/documents/forms-and-guides/ir300---ir399/ir335/ir335.pdf
# Lani's weekly tax and levy are worked out from her PAYE at 1.75%, not printed.
# John's $600 is one short week on code M SL. We leave out his student loan.
# We chose a single childless employee with 52 identical weeks of pay.
@pytest.mark.parametrize(
    "pay, code_m, code_me, tax, levy",
    [
        pytest.param(464, 68.32, 58.32, None, None, id="31"),
        pytest.param(600, 94.50, 84.50, 84.00, 10.50, id="32-John"),
        pytest.param(880, 148.40, 138.40, 133.00, 15.40, id="33-Lani"),
        pytest.param(1_270, 253.61, 243.71, None, None, id="34"),
        pytest.param(1_300, 263.14, 257.14, None, None, id="35"),
        pytest.param(1_500, 326.64, 326.64, None, None, id="36"),
        pytest.param(3_013, 852.34, 852.34, None, None, id="37"),
        pytest.param(3_926, 1_181.50, None, None, None, id="38"),
    ],
)
def test_paye(system, pay, code_m, code_me, tax, levy):
    amount = _household(system, [_worker(pay * 52)])
    income_tax = amount("income_tax")
    acc = amount("acc_earners_levy")
    _truncated((income_tax + acc) / 52, code_m, 0.01)
    if code_me is not None:
        _truncated((amount("income_tax_after_credits") + acc) / 52, code_me, 0.01)
    if tax is not None:
        _truncated(income_tax / 52, tax, 0.01)
        _truncated(acc / 52, levy, 0.01)


# 6 March 2025, read 25 December 2026. We added $200,000 above the published cap.
# https://www.ird.govt.nz/income-tax/income-tax-for-individuals/acc-clients-and-carers/acc-earners-levy-rates
@pytest.mark.parametrize("incomes", [pytest.param((156_641, 200_000), id="39")])
def test_maximum_levy(system, incomes):
    for income in incomes:
        amount = _household(system, [_worker(income)])
        assert amount("acc_earners_levy") == pytest.approx(2_741.22, abs=0.01)


# 31 March 2025, read 25 December 2026. Check both published endpoints.
# https://www.ird.govt.nz/income-tax/income-tax-for-individuals/individual-tax-credits/independent-earner-tax-credit-ietc
@pytest.mark.parametrize("incomes", [pytest.param((24_000, 66_000), id="40")])
def test_independent_earner_credit(system, incomes):
    for income in incomes:
        amount = _household(system, [_worker(income)])
        _credit(amount("independent_earner_tax_credit"), 520, 10)
