"""Working for Families rules on dates, entitlement periods and eligibility.

Amounts are for 2026-27 unless a test says otherwise: Family Tax Credit
$7,921 for the eldest child and $6,454 for each other, abated at 27.5% over
$44,900; In-Work Tax Credit $7,670; Best Start $4,041, abated at 21% over
$79,000. Sections are of the Income Tax Act 2007.
"""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.working_for_families import (
    abated,
    changes,
    complete_dollars,
    in_work_amount,
    iso_dates,
    net_credits,
    weekly_amounts,
    whole_cents,
)

FTC, IWTC, BEST_START = "family_tax_credit", "in_work_tax_credit", "best_start"
WORKER = {"age": 35, "employment_income": 30_000}
PARTNER = {"age": 35, "has_partner": True}
CHILD = {"age": 8}
TODDLER = {"age": 2}  # taken as born 1 October 2024, so under 3 all year


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _simulation(system, families, period="2027"):
    """Build one simulation from (parents, children, family inputs) triples."""
    eternal = {"child_birth_date", "child_due_date", "wff_child_last_day"}
    situation = {"people": {}, "families": {}}
    for i, (parents, children, inputs) in enumerate(families):
        names = {"parents": [], "children": []}
        for role, members in (("parents", parents), ("children", children)):
            for j, member in enumerate(members):
                name = f"{role}_{i}_{j}"
                names[role].append(name)
                situation["people"][name] = {
                    key: {"ETERNITY" if key in eternal else period: value}
                    for key, value in member.items()
                }
        situation["families"][f"family_{i}"] = {
            **names,
            **{key: {period: value} for key, value in inputs.items()},
        }
    people = list(situation["people"])
    situation["households"] = {"household": {"members": people}}
    return Simulation(tax_benefit_system=system, situation=situation)


def _amounts(system, parents, children, inputs=None, period="2027", names=None):
    """Return one family's three credits, or the variables named."""
    simulation = _simulation(system, [(parents, children, inputs or {})], period)
    return [
        float(simulation.calculate(name, period)[0])
        for name in names or (FTC, IWTC, BEST_START)
    ]


def _close(*expected):
    return pytest.approx(list(expected), abs=0.002)


# Entitlement periods (sections MC 8, MC 11, MD 1, MD 2 and MD 13)


def test_unused_abatement_stays_in_its_entitlement_period(system):
    # 2025-26: $80,000 gives a full-year abatement of 37,300 x 0.27 = 10,071.
    # A second child born on 1 October starts a second period of 182 days.
    children = [CHILD, {"age": 0, "child_birth_date": "2025-10-01"}]
    investor = {"age": 35, "investment_income": 80_000}
    names = [FTC, IWTC, "family_credit_abatement"]
    amounts = _amounts(system, [investor], children, period="2026", names=names)
    # The first period's 7,524 is below 10,071; the second's 13,654 is above.
    assert amounts == _close((13_654 - 10_071) * 182 / 365, 0, 10_071)


def test_leftover_abatement_reduces_the_same_periods_in_work_tax_credit(system):
    children = [CHILD, {"age": 0, "child_birth_date": "2025-10-01"}]
    worker = {"age": 35, "employment_income": 80_000}
    ftc, iwtc, _ = _amounts(system, [worker], children, period="2026")
    # 26 whole weeks end in each period. Only the first has leftover abatement.
    first = 5_070 * 26 / 52 - (10_071 - 7_524) * 183 / 365
    assert [ftc, iwtc] == _close((13_654 - 10_071) * 182 / 365, first + 2_535)


def test_the_in_work_tax_credit_starting_midyear_starts_a_period(system):
    # $90,000 abates 45,100 x 0.275 = 12,402.50, which leaves 4,481.50 after
    # the Family Tax Credit. Only the 182 days from 1 October reach the
    # In-Work Tax Credit's 26 weeks.
    worker = {"age": 35, "employment_income": 90_000}
    inputs = {"in_work_tax_credit_first_day": "2026-10-01"}
    ftc, iwtc, _ = _amounts(system, [worker], [CHILD], inputs)
    assert [ftc, iwtc] == _close(0, 7_670 * 26 / 52 - 4_481.5 * 182 / 365)


def test_a_care_payment_child_shares_the_in_work_tax_credit_abatement(system):
    # 2025-26: $50,000 abates 7,300 x 0.27 = 1,971.
    worker = {"age": 35, "employment_income": 50_000}
    child = {**CHILD, "wff_care_payment_child": True}
    names = [FTC, "family_credit_abatement", IWTC]
    amounts = _amounts(system, [worker], [child], period="2026", names=names)
    assert amounts == _close(0, 1_971, 5_070 - 1_971)


def test_a_swap_of_children_starts_a_period(system):
    # One child's days end as the other's start, so the counts never change.
    # $99,000 abates 54,100 x 0.275 = 14,877.50, or 6,956.50 after the Family
    # Tax Credit. The first 9 days hold one whole week, less than their share.
    baby = {"age": 0, "child_birth_date": "2026-04-10"}
    eighteen = {"age": 18, "child_birth_date": "2008-04-10"}
    worker = {"age": 35, "employment_income": 99_000}
    ftc, iwtc, _ = _amounts(system, [worker], [baby, eighteen])
    second = 7_670 * 51 / 52 - 6_956.5 * 356 / 365
    assert [ftc, iwtc] == _close(0, second)


def test_a_swap_of_three_children_starts_a_period(system):
    # On 2 April one child turns 18, one turns 3 and one is born, so no credit's
    # count changes. 17,902.50 abates 14,375 of Family Tax Credit to 0.
    children = [
        {"age": 18, "child_birth_date": "2008-04-02"},
        {"age": 3, "child_birth_date": "2023-04-02"},
        {"age": 0, "child_birth_date": "2026-04-02"},
    ]
    worker = {"age": 35, "employment_income": 110_000}
    amounts = _amounts(system, [worker], children)
    assert amounts == _close(0, 7_670 - 3_527.5 * 364 / 365, 0)


# Best Start is part of the WFF tax credit (sections MC 1(2) and MC 8(1)(e))


def test_a_third_birthday_starts_a_period(system):
    # $90,000 leaves 4,481.50 of abatement after the Family Tax Credit. No whole
    # week ends on 1 April, so that day's share reduces no In-Work Tax Credit.
    worker = {"age": 35, "employment_income": 90_000}
    child = {"age": 3, "child_birth_date": "2023-04-02"}
    amounts = _amounts(system, [worker], [child])
    expected = 7_670 - 4_481.5 * 364 / 365, (4_041 - 2_310) / 365
    assert amounts == _close(0, *expected)


def test_one_of_two_third_birthdays_starts_a_period(system):
    # $110,000 leaves 3,527.50 after 14,375 of Family Tax Credit, and abates Best
    # Start by 6,510, less than two children's 8,082 and more than one's 4,041.
    worker = {"age": 35, "employment_income": 110_000}
    children = [{"age": 3, "child_birth_date": "2023-04-02"}, TODDLER]
    amounts = _amounts(system, [worker], children)
    expected = 7_670 - 3_527.5 * 364 / 365, (8_082 - 6_510) / 365
    assert amounts == _close(0, *expected)


def test_a_first_birthday_starts_no_period(system):
    # Section MG 3(2)(b)(i) leaves the exempt day out of the abatement by days.
    worker = {"age": 35, "employment_income": 90_000}
    child = {"age": 1, "child_birth_date": "2025-04-02"}
    amounts = _amounts(system, [worker], [child])
    assert amounts == _close(0, 7_670 - 4_481.5, (4_041 + 1_731 * 364) / 365)


def test_a_child_who_stops_by_their_last_day_starts_a_period(system):
    worker = {"age": 35, "employment_income": 90_000}
    toddler = {**TODDLER, "wff_child_last_day": "2026-04-01"}
    ftc, iwtc, best_start = _amounts(system, [worker], [CHILD, toddler])
    # 1 April has two children and the other 364 days one.
    first = (14_375 - 12_402.5) / 365
    assert [ftc, iwtc] == _close(first, 7_670 - 4_481.5 * 364 / 365)
    assert best_start == pytest.approx(1_731 / 365, abs=0.002)


def test_a_child_turning_18_starts_a_period_without_the_in_work_tax_credit(system):
    # 2025-26: two children to 30 September, when 13,654 exceeds 10,071, then one.
    investor = {"age": 35, "investment_income": 80_000}
    children = [CHILD, {"age": 18, "child_birth_date": "2007-10-01"}]
    amounts = _amounts(system, [investor], children, period="2026")
    assert amounts == _close((13_654 - 10_071) * 183 / 365, 0, 0)


def test_a_care_payment_child_below_the_three_child_floor_starts_no_period(system):
    # Section MD 10(3)(c) takes two children, then one, as three, so the second
    # child's 18th birthday changes neither the amount nor the type of a credit.
    worker = {"age": 35, "employment_income": 90_000}
    eighteen = {"age": 18, "child_birth_date": "2008-04-02"}
    amounts = _amounts(
        system, [worker], [CHILD, {**eighteen, "wff_care_payment_child": True}]
    )
    assert amounts == _close(0, 7_670 - 4_481.5, 0)


def test_a_fourth_care_payment_child_stopping_starts_a_period(system):
    # $103,000 abates 15,977.50, or 8,056.50 after the Family Tax Credit. Four
    # children's 8,450 exceeds that and three children's 7,670 does not.
    worker = {"age": 35, "employment_income": 103_000}
    paid = {**CHILD, "wff_care_payment_child": True}
    eighteen = {**paid, "age": 18, "child_birth_date": "2008-10-01"}
    amounts = _amounts(system, [worker], [CHILD, paid, paid, eighteen])
    assert amounts == _close(0, 8_450 * 26 / 52 - 8_056.5 * 183 / 365, 0)


def test_a_swap_of_best_start_children_with_care_payments_starts_no_period(system):
    # One stops and one is born on 2 April, so no credit's amount or type
    # changes, and section MC 8(1)(c) and (d) cover only the Family Tax Credit's
    # children.
    worker = {"age": 35, "employment_income": 90_000}
    paid = {"wff_care_payment_child": True}
    stops = {**TODDLER, **paid, "wff_child_last_day": "2026-04-01"}
    born = {"age": 0, "child_birth_date": "2026-04-02", **paid}
    amounts = _amounts(system, [worker], [CHILD, stops, born])
    assert amounts == _close(0, 7_670 - 4_481.5, 4_041 - 2_310)


def test_twins_replacing_a_best_start_child_start_a_period(system):
    # Best Start's amount doubles on 2 April. $90,000 abates Best Start by
    # 11,000 x 0.21 = 2,310 a day-year, shared by the abatable children.
    worker = {"age": 35, "employment_income": 90_000}
    paid = {"wff_care_payment_child": True}
    stops = {**TODDLER, **paid, "wff_child_last_day": "2026-04-01"}
    born = {"age": 0, "child_birth_date": "2026-04-02", **paid}
    amounts = _amounts(system, [worker], [CHILD, stops, born, born])
    best_start = (1_731 + (2 * 4_041 - 2_310) * 364) / 365
    assert amounts == _close(0, 7_670 - 4_481.5 * 364 / 365, best_start)


def test_a_birth_that_brings_in_no_credit_starts_no_period():
    # With Best Start's age limit at 0, a newborn with a care payment brings the
    # investor no credit. $90,000 abates 12,402.50 for 183 days and 0 for 182.
    system = _reformed("best_start.eligibility.max_age_months", "2026-04-01", 0)
    thresholds = system.parameters.gov.ird.working_for_families
    thresholds = thresholds.family_tax_credit_income_test.thresholds
    thresholds.full_payment_threshold.update(start="2026-10-01", value=90_000)
    investor = {"age": 35, "investment_income": 90_000}
    born = {"child_birth_date": "2026-10-01", "wff_care_payment_child": True}
    amounts = _amounts(system, [investor], [CHILD, {"age": 0, **born}])
    assert amounts == _close(7_921 - 12_402.5 * 183 / 365, 0, 0)


def test_a_swap_of_children_starts_a_period_without_best_start():
    # The same days and amounts as in test_a_swap_of_children_starts_a_period.
    system = _reformed("best_start.eligibility.max_age_months", "2026-04-01", 0)
    baby = {"age": 0, "child_birth_date": "2026-04-10"}
    eighteen = {"age": 18, "child_birth_date": "2008-04-10"}
    worker = {"age": 35, "employment_income": 99_000}
    amounts = _amounts(system, [worker], [baby, eighteen])
    assert amounts == _close(0, 7_670 * 51 / 52 - 6_956.5 * 356 / 365, 0)


def test_credits_before_abatement_need_no_best_start_rule():
    path = "best_start.eligibility.max_age_months"
    system = _reformed(path, "2026-04-01", None)
    worker = {"age": 35, "employment_income": 90_000}
    names = [
        "family_tax_credit_before_abatement",
        "in_work_tax_credit_before_abatement",
        "family_credit_abatement",
    ]
    amounts = _amounts(system, [worker], [CHILD], names=names)
    assert amounts == _close(7_921, 7_670, 12_402.5)


@pytest.mark.parametrize(
    "amount_b, days", [(0, 365), (0.01, 364), (780, 364), (10**15, 364)]
)
def test_a_fourth_care_payment_child_starts_a_period_with_any_supplement(
    amount_b, days
):
    # With amount B at zero, the fourth child's 18th birthday on 2 April
    # changes no credit's amount, and with any amount B it does. No week ends
    # on 1 April, so amount B is never paid.
    path = "in_work_tax_credit.rates.additional_child_rate"
    system = _reformed(path, "2026-04-01", amount_b)
    worker = {"age": 35, "employment_income": 90_000}
    paid = {**CHILD, "wff_care_payment_child": True}
    eighteen = {**paid, "age": 18, "child_birth_date": "2008-04-02"}
    with np.errstate(all="raise"):
        amounts = _amounts(system, [worker], [CHILD, paid, paid, eighteen])
    assert amounts == _close(0, 7_670 - 4_481.5 * days / 365, 0)


PAID = {"wff_care_payment_child": True}


@pytest.mark.parametrize(
    "children",
    [
        # A third birthday on 2 April leaves one Best Start child.
        [{"age": 3, "child_birth_date": "2023-04-02", **PAID}, {**TODDLER, **PAID}],
        # One stops and one is born on 2 April.
        [
            {**TODDLER, **PAID, "wff_child_last_day": "2026-04-01"},
            {"age": 0, "child_birth_date": "2026-04-02", **PAID},
        ],
    ],
)
def test_best_start_children_start_no_period_at_a_zero_amount(children):
    system = _reformed("best_start.rates.annual_rate", "2026-04-01", 0)
    worker = {"age": 35, "employment_income": 90_000}
    amounts = _amounts(system, [worker], [CHILD, *children])
    assert amounts == _close(0, 7_670 - 4_481.5, 0)


def test_best_start_stopping_starts_a_period_at_a_zero_amount():
    # The only Best Start child turns 3 on 2 April.
    system = _reformed("best_start.rates.annual_rate", "2026-04-01", 0)
    worker = {"age": 35, "employment_income": 90_000}
    three = {"age": 3, "child_birth_date": "2023-04-02", **PAID}
    amounts = _amounts(system, [worker], [CHILD, three])
    assert amounts == _close(0, 7_670 - 4_481.5 * 364 / 365, 0)


def test_the_in_work_tax_credit_starting_starts_a_period_at_a_zero_amount():
    # $90,000 abates 12,402.50 for the 183 days before 1 October and 0 after.
    system = _reformed("in_work_tax_credit.rates.base_rate", "2026-04-01", 0)
    credits = system.parameters.gov.ird.working_for_families
    credits.in_work_tax_credit.rates.additional_child_rate.update(
        start="2026-04-01", value=0
    )
    thresholds = credits.family_tax_credit_income_test.thresholds
    thresholds.full_payment_threshold.update(start="2026-10-01", value=90_000)
    worker = {"age": 35, "employment_income": 90_000}
    dates = {"in_work_tax_credit_first_day": "2026-10-01"}
    amounts = _amounts(system, [worker], [CHILD], dates)
    assert amounts == _close(7_921 * 182 / 365, 0, 0)


def test_a_dependent_child_stopping_starts_a_period_at_any_amount():
    # Section MC 8(1)(d): with a zero amount for other children, an 18th birthday
    # on 2 April changes no credit's amount, and still ends the first period.
    path = "family_tax_credit_rates.rates.subsequent_child"
    system = _reformed(path, "2026-04-01", 0)
    worker = {"age": 35, "employment_income": 90_000}
    eighteen = {"age": 18, "child_birth_date": "2008-04-02"}
    amounts = _amounts(system, [worker], [CHILD, eighteen])
    assert amounts == _close(0, 7_670 - 4_481.5 * 364 / 365, 0)


def test_only_a_count_marks_a_change_of_amount():
    counts = np.array([[1, 1, 4, 4, 0, 0, 1], [3, 4, 5, 2, 2, 2, 2]])
    base, additional = np.arange(7) * 10.0, np.array([0, 1, 0, 1, 1, 1, 1])
    marks = changes(counts, lambda count: in_work_amount(count, base, additional))
    assert marks.tolist() == [
        [False, False, False, False, True, False, True],
        [False, True, False, True, False, False, False],
    ]


def test_the_supplement_counts_children_over_three():
    counts = np.array([0, 1, 2, 3, 4, 5])
    expected = [0, 7_670, 7_670, 7_670, 8_450, 9_230]
    assert in_work_amount(counts, 7_670, 780).tolist() == expected
    with np.errstate(all="raise"):
        amounts = in_work_amount(np.array([0, 1, 3]), 7_670, 1e308)
    assert amounts.tolist() == [0, 7_670, 7_670]


def test_net_credits_floor_each_period():
    starts = np.array([[True, False, True, False], [True, True, True, False]])
    ftc = np.array([[0, 0, 5, 5], [1, 9, 2, 2]], dtype=float)
    iwtc = np.array([[7, 0, 4, 0], [9, 1, 1, 0]], dtype=float)
    abatement = np.full((2, 4), 3.0)
    net_ftc, net_iwtc = net_credits(starts, ftc, iwtc, abatement)
    assert net_ftc.tolist() == [4, 6]
    assert net_iwtc.tolist() == [1 + 4, 7 + 1]


def test_the_abatement_runs_on_the_days_a_credit_does(system):
    worker = {"age": 35, "employment_income": 60_000}
    names = ["family_credit_abatement", FTC]
    baby = {"age": 0, "child_birth_date": "2026-10-01"}
    amounts = _amounts(system, [worker], [baby], names=names)
    part = 182 / 365
    assert amounts == _close(15_100 * 0.275 * part, (7_921 - 4_152.5) * part)
    # A child with a care payment brings in no credit without earnings.
    investor = {"age": 35, "investment_income": 60_000}
    child = {**CHILD, "wff_care_payment_child": True}
    assert _amounts(system, [investor], [child], names=names) == _close(0, 0)


def test_families_keep_their_own_periods(system):
    families = [
        ([WORKER], [CHILD], {}),
        ([WORKER], [{"age": 0, "child_birth_date": "2027-03-25"}, CHILD], {}),
        ([WORKER], [], {}),
        ([{"age": 35, "employment_income": 60_000}], [CHILD], {}),
    ]
    simulation = _simulation(system, families)
    assert simulation.calculate(FTC, "2027").tolist() == _close(
        7_921, 7_921 + 6_454 * 7 / 365, 0, 7_921 - 15_100 * 0.275
    )


# Whole weeks (section MD 10(3)(d))


def test_weeks_restart_after_a_gap(system):
    baby = {"age": 0, "child_birth_date": "2027-03-25"}
    eighteen = {"age": 18, "child_birth_date": "2008-04-02"}
    # 25 to 31 March is one whole week; 1 April alone adds none and shifts none.
    assert _amounts(system, [WORKER], [baby])[1] == pytest.approx(7_670 / 52)
    both = _amounts(system, [WORKER], [baby, eighteen])
    assert both == _close(7_921 * 8 / 365, 7_670 / 52, 4_041 * 7 / 365)


def test_weeks_run_on_across_adjoining_periods(system):
    baby = {"age": 0, "child_birth_date": "2026-04-10"}
    eighteen = {"age": 18, "child_birth_date": "2008-04-10"}
    # 9 days with one child, then 356 with the other: 52 whole weeks in all.
    assert _amounts(system, [WORKER], [baby, eighteen])[1] == pytest.approx(7_670)


def test_a_partial_week_and_each_weeks_last_day_count():
    entitled = np.array([[True] * 13 + [False] + [True] * 7])
    counts = np.where(entitled, [[4] * 6 + [5] * 15], 0)
    base, additional = np.arange(21) * 52.0, np.full(21, 520.0)
    expected = np.zeros((1, 21))
    expected[0, 6] = 6 + 10 * 2  # five children on the week's last day
    expected[0, 20] = 20 + 10 * 2
    assert weekly_amounts(counts, base, additional).tolist() == expected.tolist()


def test_weeks_restart_in_each_run():
    # 13 days hold one whole week, and 6 days after a gap hold none.
    entitled = np.array([[True] * 13 + [False] * 2 + [True] * 6])
    counts = np.where(entitled, 1, 0)
    base, additional = np.full(21, 52.0), np.zeros(21)
    weeks = weekly_amounts(counts, base, additional)
    assert np.flatnonzero(weeks[0]).tolist() == [6]


# Days that meet sections MD 8 and MD 9


@pytest.mark.parametrize(
    "first, last, weeks",
    [
        ("2026-10-01", "", 26),
        ("", "2026-09-30", 26),
        ("2026-06-01", "2026-06-28", 4),
        ("2026-06-01", "2026-06-27", 3),
        ("2026-06-01", "2026-06-07", 1),
        ("2026-03-01", "2027-06-30", 52),
        ("2025-04-01", "2026-03-31", 0),
        ("2027-04-01", "", 0),
        ("2026-06-07", "2026-06-07", 0),
    ],
)
@pytest.mark.parametrize(
    "parent",
    [WORKER, {"age": 35}, {**WORKER, "receiving_jobseeker_support": True}],
    ids=["worker", "no_annual_earnings", "jobseeker_for_part_of_the_year"],
)
def test_given_days_set_the_in_work_tax_credit_weeks(
    system, parent, first, last, weeks
):
    inputs = {
        "in_work_tax_credit_first_day": first,
        "in_work_tax_credit_last_day": last,
    }
    amounts = _amounts(system, [parent], [CHILD], inputs)
    assert amounts == _close(7_921, 7_670 * weeks / 52, 0)


@pytest.mark.parametrize(
    "parent, earner",
    [
        ({"age": 35}, False),
        ({"age": 35, "employment_income": 1}, True),
        ({"age": 35, "self_employment_income": -1}, True),
        ({"age": 35, "self_employment_activity_losses": 10_000}, True),
        ({"age": 35, "investment_income": 1_000}, False),
        ({"age": 35, "in_work_tax_credit_earner_status": "YES"}, True),
        # Two businesses with the same loss. Only a status can say that the
        # second had no income (section MD 9(2)(c)).
        ({"age": 35, "self_employment_income": -500}, True),
        (
            {
                "age": 35,
                "self_employment_income": -500,
                "in_work_tax_credit_earner_status": "NO",
            },
            False,
        ),
        (
            {
                "age": 35,
                "self_employment_activity_losses": 500,
                "in_work_tax_credit_earner_status": "NO",
            },
            False,
        ),
        ({"age": 35, "self_employment_income": 0}, False),
        ({**WORKER, "in_work_tax_credit_earner_status": "NO"}, False),
        ({**WORKER, "in_work_tax_credit_earner_status": "AUTOMATIC"}, True),
    ],
)
def test_the_earner_test(system, parent, earner):
    assert _amounts(system, [parent], [CHILD])[1] == (7_670 if earner else 0)


def test_one_familys_statuses_leave_another_familys_defaults(system):
    stated = {
        **WORKER,
        "in_work_tax_credit_earner_status": "NO",
        "in_work_tax_credit_excluded_payment": True,
    }
    dated = {"in_work_tax_credit_first_day": "2026-10-01"}
    jobseeker = {**WORKER, "receiving_jobseeker_support": True}
    families = [
        ([stated], [CHILD], {}),
        ([WORKER], [CHILD], {}),
        ([jobseeker], [CHILD], {}),
        ([WORKER], [CHILD], dated),
    ]
    simulation = _simulation(system, families)
    assert simulation.calculate(IWTC, "2027").tolist() == [0, 7_670, 0, 3_835]


@pytest.mark.parametrize(
    "status", ["receiving_jobseeker_support", "in_work_tax_credit_excluded_payment"]
)
def test_an_excluded_payment_bars_the_couple_from_one_credit(system, status):
    partner = {**PARTNER, status: True}
    worker = {**WORKER, "has_partner": True}
    assert _amounts(system, [worker, partner], [CHILD]) == _close(7_921, 0, 0)
    # A child's own payment does not.
    child = {**CHILD, status: True}
    assert _amounts(system, [worker, PARTNER], [child]) == _close(7_921, 7_670, 0)


def test_only_caregivers_meet_the_earner_test(system):
    child = {"age": 17, "employment_income": 20_000}
    assert _amounts(system, [{"age": 35}], [child]) == _close(7_921, 0, 0)


# Caregivers (sections MC 3, MC 6(a) and MD 8(c))


@pytest.mark.parametrize(
    "birth, days",
    [
        ("2011-04-01", 0),
        ("2011-03-31", 1),
        ("2011-03-25", 7),
        ("2010-10-01", 182),
        ("2010-04-02", 364),
        ("2010-04-01", 365),
    ],
)
def test_a_caregiver_qualifies_from_their_16th_birthday(system, birth, days):
    parent = {**WORKER, "age": 16, "child_birth_date": birth}
    assert _amounts(system, [parent], [TODDLER]) == _close(
        7_921 * days / 365, 7_670 * (days // 7) / 52, 4_041 * days / 365
    )


@pytest.mark.parametrize("age, days", [(15, 0), (16, 182), (17, 365)])
def test_a_caregiver_without_a_birth_date_turns_16_on_1_october(system, age, days):
    parent = {**WORKER, "age": age}
    assert _amounts(system, [parent], [TODDLER]) == _close(
        7_921 * days / 365, 7_670 * (days // 7) / 52, 4_041 * days / 365
    )


def test_the_older_caregiver_qualifies_the_family(system):
    young = {"age": 16, "has_partner": True}
    parents = [young, {**WORKER, "has_partner": True}]
    expected = _close(7_921, 7_670, 4_041)
    assert _amounts(system, parents, [TODDLER]) == expected
    assert _amounts(system, parents[::-1], [TODDLER]) == expected


@pytest.mark.parametrize(
    "worker_receives, partner_receives, expected",
    [
        (False, False, (7_921, 7_670, 4_041)),
        (False, True, (7_921, 0, 4_041)),
        (True, False, (7_921, 0, 4_041)),
        (True, True, (0, 0, 0)),
    ],
)
def test_a_veterans_payment_bars_its_recipient(
    system, worker_receives, partner_receives, expected
):
    parents = [
        {**WORKER, "has_partner": True, "wff_veterans_payment": worker_receives},
        {**PARTNER, "wff_veterans_payment": partner_receives},
    ]
    assert _amounts(system, parents, [TODDLER]) == _close(*expected)
    dates = {"in_work_tax_credit_first_day": "2026-04-01"}
    assert _amounts(system, parents, [TODDLER], dates) == _close(*expected)


def test_a_childs_veterans_payment_bars_no_credit(system):
    child = {**TODDLER, "wff_veterans_payment": True}
    expected = _close(7_921, 7_670, 4_041)
    assert _amounts(system, [WORKER], [child]) == expected


def test_a_child_over_16_is_not_a_caregiver(system):
    parent = {**WORKER, "age": 15}
    children = [{"age": 17}, TODDLER]
    assert _amounts(system, [parent], children) == _close(0, 0, 0)


# Children (sections YA 1 "child" and MC 9)


@pytest.mark.parametrize(
    "child, days",
    [
        # MC 9: an 18th birthday on 30 June 2026, 90 days after 1 April.
        ({"wff_qualifying_18_year_old": True}, 275),
        ({"wff_qualifying_18_year_old": True, "wff_child_last_day": "2026-09-30"}, 183),
        ({"wff_qualifying_18_year_old": True, "wff_child_last_day": "2026-12-31"}, 275),
        ({"wff_qualifying_18_year_old": True, "wff_child_last_day": "2027-02-15"}, 275),
        ({"wff_child_last_day": "2026-09-30"}, 90),
        ({"wff_child_last_day": "2026-05-31"}, 61),
        ({"wff_child_last_day": "2026-04-01"}, 1),
        ({"wff_child_last_day": "2026-03-31"}, 0),
        ({}, 90),
        ({"has_partner": True}, 0),
        ({"has_partner": True, "wff_child_last_day": "2026-05-31"}, 61),
        ({"is_financially_independent": True}, 0),
        ({"is_financially_independent": True, "wff_child_last_day": "2026-05-31"}, 61),
        (
            {"is_financially_independent": True, "wff_qualifying_18_year_old": True},
            0,
        ),
    ],
)
def test_the_last_day_as_a_child(system, child, days):
    child = {"age": 18, "child_birth_date": "2008-06-30", **child}
    assert _amounts(system, [WORKER], [child])[0] == pytest.approx(
        7_921 * days / 365, abs=0.002
    )


@pytest.mark.parametrize(
    "birth, independent, days",
    [
        ("2010-10-01", True, 183),
        ("2010-10-01", False, 365),
        ("2010-04-01", True, 0),
        ("2010-04-02", True, 1),
        ("2011-04-01", True, 365),
    ],
)
def test_an_independent_child_stops_at_16(system, birth, independent, days):
    child = {
        "age": 16,
        "child_birth_date": birth,
        "is_financially_independent": independent,
    }
    assert _amounts(system, [WORKER], [child])[0] == pytest.approx(
        7_921 * days / 365, abs=0.002
    )


def test_a_29_february_birthday_falls_on_28_february(system):
    # Third birthday on 28 February 2027, 333 days after 1 April 2026.
    child = {"age": 3, "child_birth_date": "2024-02-29"}
    best_start = _amounts(system, [WORKER], [child])[2]
    assert best_start == pytest.approx(4_041 * 333 / 365, abs=0.002)
    # 18th birthday on 28 February 2026, 333 days after 1 April 2025.
    child = {"age": 18, "child_birth_date": "2008-02-29"}
    ftc = _amounts(system, [WORKER], [child], period="2026")[0]
    assert ftc == pytest.approx(7_524 * 333 / 365, abs=0.002)


@pytest.mark.parametrize(
    "birth, due, days",
    [
        ("2018-06-30", "", 0),
        ("2018-06-30", "2018-06-30", 0),
        ("2018-06-30", "2018-07-01", 90),
        ("2018-06-29", "2018-07-20", 89),
        ("2018-07-01", "", 91),
        ("2018-07-01", "2018-06-20", 91),
    ],
)
def test_best_start_reads_the_birth_date_or_the_due_date(system, birth, due, days):
    # MG 1(1)(d) in 2021-22, at $3,120.
    child = {"age": 3, "child_birth_date": birth, "child_due_date": due}
    best_start = _amounts(system, [WORKER], [child], period="2022")[2]
    assert best_start == pytest.approx(3_120 * days / 365, abs=0.002)


@pytest.mark.parametrize(
    "birth, exempt_days, abated_days",
    [
        ("2026-03-31", 364, 1),
        ("2026-04-01", 0, 365),
        ("2025-10-01", 183, 182),
    ],
)
def test_the_first_year_exemption_cohort(system, birth, exempt_days, abated_days):
    # $90,000 abates 11,000 x 0.21 = 2,310, only in a year without the exemption.
    worker = {"age": 35, "employment_income": 90_000}
    child = {"age": 0, "child_birth_date": birth}
    best_start = _amounts(system, [worker], [child])[2]
    expected = (4_041 * exempt_days + (4_041 - 2_310) * abated_days) / 365
    assert best_start == pytest.approx(expected, abs=0.002)


def test_best_start_counts_a_child_with_a_care_payment(system):
    child = {**TODDLER, "wff_care_payment_child": True}
    assert _amounts(system, [WORKER], [child]) == _close(0, 7_670, 4_041)


# Family scheme income (sections MB 3, MB 11, MD 13 and MG 3)


@pytest.mark.parametrize(
    "business, losses, income, abatement",
    [
        # The two make $44,901.00, then one cent less and one cent more.
        (-80_000.01, 124_901.01, 44_901, 0.275),
        (-80_000.02, 124_901.01, 44_900.99, 0),
        (-80_000.00, 124_901.01, 44_901.01, 0.275),
        (-131_071.99, 131_071.98, 0, 0),
        (-86_170.98, 131_071.98, 44_901, 0.275),
    ],
)
def test_cancelling_sources_add_up_in_cents(
    system, business, losses, income, abatement
):
    parent = {
        "age": 35,
        "self_employment_income": business,
        "self_employment_activity_losses": losses,
    }
    names = ["family_income", "family_credit_abatement"]
    amounts = _amounts(system, [parent], [CHILD], names=names)
    assert amounts[0] == pytest.approx(income, abs=0.005)
    assert amounts[1] == pytest.approx(abatement, abs=1e-6)


def test_a_larger_source_can_move_one_complete_dollar(system):
    # Exact income is $44,901, but 32 bits hold neither source's cents.
    parent = {
        "age": 35,
        "self_employment_income": -217_243.01,
        "self_employment_activity_losses": 262_144.01,
    }
    names = ["family_income", "family_credit_abatement"]
    income, abatement = _amounts(system, [parent], [CHILD], names=names)
    assert income == pytest.approx(44_901, abs=0.05)
    assert abatement in (0, pytest.approx(0.275, abs=1e-6))


def test_larger_sources_can_move_several_complete_dollars(system):
    # Exact income is $44,901, and 32 bits store the two sources $1 and $2 too
    # high.
    parent = {
        "age": 35,
        "self_employment_income": -33_509_537,
        "self_employment_activity_losses": 33_554_438,
    }
    names = ["family_income", "family_credit_abatement"]
    amounts = _amounts(system, [parent], [CHILD], names=names)
    assert amounts == _close(44_904, 4 * 0.275)


@pytest.mark.parametrize(
    "income, first, second",
    [
        (262_143.99, 262_143.98, 262_145),
        (33_554_430, 33_554_430, 33_554_432),
        (33_554_432, 33_554_432, 33_554_432),
        (33_554_433.99, 33_554_432, 33_554_436),
    ],
)
def test_a_dollar_on_a_larger_income_adds_none_or_several(
    system, income, first, second
):
    families = [
        ([{"age": 35, "employment_income": amount}], [CHILD], {})
        for amount in (income, income + 1)
    ]
    simulation = _simulation(system, families)
    incomes = simulation.calculate("family_income", "2027")
    assert incomes.tolist() == pytest.approx([first, second], abs=0.005)


def test_a_dollar_on_a_larger_income_can_add_two_complete_dollars(system):
    families = [
        ([{"age": 35, "employment_income": income}], [CHILD], {})
        for income in (262_143.99, 262_144.99)
    ]
    simulation = _simulation(system, families)
    low, high = simulation.calculate("family_credit_abatement", "2027")
    assert high - low == pytest.approx(2 * 0.275, abs=0.004)  # one 32-bit step


@pytest.mark.parametrize(
    "name, phrase",
    [
        ("family_income", "between -$131,072 and $131,072"),
        ("family_income", "even where larger inputs cancel to a small total"),
        ("family_income", "the error grows with the amount, to $2 or more"),
        ("family_income", "a $1 rise can change it by none or by several"),
        ("family_income", "their income counts only in best_start_family_income"),
        ("best_start_family_income", "for Best Start only"),
        ("wff_care_payment_child", "Best Start abatement only"),
        ("wff_care_payment_child", "The child's investment income over the"),
        ("wff_child_last_day", "The last day on which the person is a dependent"),
        ("wff_child_last_day", "at the start of 1 April has 31 March here"),
        ("in_work_tax_credit_earner_status", "set NO for a person whose business"),
        ("in_work_tax_credit_earner", "set the status to NO"),
        ("num_children", "setting num_children or is_child changes no credit"),
        ("family_credit_abatement", "for the In-Work Tax Credit or for Best Start"),
        ("family_credit_abatement", "pays amount B from the fourth child"),
        ("family_credit_abatement", "income that comes evenly through it"),
        ("family_credit_abatement", "changes neither a credit's amount nor"),
        ("family_credit_abatement", "counts only for the In-Work Tax Credit and"),
        ("family_credit_abatement", "nearest cent before its complete dollars over"),
        ("best_start", "nearest cent before its complete dollars over"),
        ("family_income", "does not depend on the order of the members"),
        ("family_income", "investment_activity_losses added back"),
        ("investment_activity_losses", "the section MB 11 amount adds it back"),
        ("child_due_date", "makes it matter for a child born before the new date"),
    ],
)
def test_documentation_states_each_limit(system, name, phrase):
    assert phrase in system.variables[name].documentation


# Section MB 11 counts a dependent child's income, and the section YA 1 definition
# includes a child with a care payment for Best Start only.


@pytest.mark.parametrize(
    "care_payment, income, ftc",
    [
        (True, 79_000, 7_921 + 6_454 - 34_100 * 0.275),
        (False, 80_000, 7_921 + 2 * 6_454 - 35_100 * 0.275),
    ],
)
def test_a_care_payment_childs_income_counts_for_best_start_only(
    system, care_payment, income, ftc
):
    child = {
        **TODDLER,
        "investment_income": 1_500,
        "wff_care_payment_child": care_payment,
    }
    names = ["family_income", "best_start_family_income", FTC, IWTC, BEST_START]
    worker = {"age": 35, "employment_income": 79_000}
    amounts = _amounts(system, [worker], [CHILD, CHILD, child], names=names)
    assert amounts == _close(income, 80_000, ftc, 7_670, 4_041 - 210)


@pytest.mark.parametrize(
    "children, added, added_for_best_start",
    [
        ([(900, True), (900, True)], 0, 800),
        ([(900, True), (700, False)], 200, 600),
        ([(500, True), (500, False)], 0, 0),
        ([(501, True)], 0, 1),
        ([], 0, 0),
    ],
)
def test_each_care_payment_child_has_the_exemption(
    system, children, added, added_for_best_start
):
    children = [
        {**CHILD, "investment_income": amount, "wff_care_payment_child": paid}
        for amount, paid in children
    ]
    names = ["family_income", "best_start_family_income"]
    amounts = _amounts(system, [WORKER], children, names=names)
    assert amounts == _close(30_000 + added, 30_000 + added_for_best_start)


def test_best_start_reads_a_given_family_income(system):
    child = {**TODDLER, "investment_income": 1_500, "wff_care_payment_child": True}
    inputs = {"family_income": 79_000}
    names = ["best_start_family_income", BEST_START]
    amounts = _amounts(system, [WORKER], [child], inputs, names=names)
    assert amounts == _close(80_000, 4_041 - 210)


def test_a_care_payment_childs_income_needs_a_caregiver_and_a_child_day(system):
    child = {**CHILD, "investment_income": 1_500, "wff_care_payment_child": True}
    grown = {**child, "age": 19}
    families = [([], [child], {}), ([WORKER], [grown], {}), ([WORKER], [child], {})]
    simulation = _simulation(system, families)
    income = simulation.calculate("best_start_family_income", "2027").tolist()
    assert income == [0, 30_000, 31_000]


@pytest.mark.parametrize(
    "investment, income, abatement",
    [(283.83, 44_901, 0.275), (283.82, 44_900.99, 0), (283.84, 44_901.01, 0.275)],
)
def test_sources_add_up_in_cents(system, investment, income, abatement):
    # In 32 bits the three sources that make $44,901.00 sum to $44,900.996.
    parent = {
        "age": 35,
        "employment_income": 28_744.29,
        "self_employment_income": 15_872.88,
        "investment_income": investment,
    }
    names = ["family_income", "family_credit_abatement"]
    amounts = _amounts(system, [parent], [CHILD], names=names)
    assert amounts[0] == pytest.approx(income, abs=0.005)
    assert amounts[1] == pytest.approx(abatement, abs=1e-6)


@pytest.mark.parametrize(
    "parents, child_incomes, income",
    [
        # Each total is an exact dollar that the 32-bit amounts would fall
        # short of by more than half a cent, through a person's sources, the
        # two parents' incomes or the two children's incomes.
        ([(42_485.4, 29_162.7, 19_759.9)], [], 91_408),
        ([(69_806.55, 0, 0), (39_634.79, 0, 0)], [1_962.66], 110_904),
        ([(37_014.08, 0, 0)], [65_657.91, 6_113.01], 107_785),
    ],
)
def test_members_incomes_add_up_in_cents(system, parents, child_incomes, income):
    sources = ("employment_income", "self_employment_income", "investment_income")
    adults = [{**PARTNER, **dict(zip(sources, amounts))} for amounts in parents]
    children = [{**CHILD, "investment_income": amount} for amount in child_incomes]
    names = ["family_income", "family_credit_abatement"]
    amounts = _amounts(system, adults, children or [CHILD], names=names)
    abatement = (income - 44_900) * 0.275
    assert amounts == pytest.approx([income, abatement], abs=0.01)


@pytest.mark.parametrize("threshold, dollars", [(79_000.04, 1), (79_000.05, 0)])
def test_best_start_adds_a_childs_income_in_cents(threshold, dollars):
    # $79,000.02 and the $1.02 over the exemption make $79,001.04.
    path = "best_start.income_test.threshold"
    system = _reformed(path, "2026-04-01", threshold)
    worker = {"age": 35, "employment_income": 79_000.02}
    child = {**TODDLER, "investment_income": 501.02, "wff_care_payment_child": True}
    names = ["best_start_family_income", BEST_START]
    amounts = _amounts(system, [worker], [child], names=names)
    assert amounts[0] == pytest.approx(79_001.04, abs=0.005)
    assert amounts[1] == pytest.approx(4_041 - 0.21 * dollars, abs=0.001)


@pytest.mark.parametrize("over", [0.01, 0.5, 0.99])
def test_a_threshold_with_cents_completes_dollars_above_it(over):
    path = "family_tax_credit_income_test.thresholds.full_payment_threshold"
    system = _reformed(path, "2026-04-01", 44_900 + over)
    best_start = system.parameters.gov.ird.working_for_families.best_start
    best_start.income_test.threshold.update(start="2026-04-01", value=79_000 + over)
    for income, name, expected in (
        (44_900.99 + over, "family_credit_abatement", 0),
        (44_901 + over, "family_credit_abatement", 0.275),
        (79_000.99 + over, BEST_START, 4_041),
        (79_001 + over, BEST_START, 4_040.79),
    ):
        worker = {"age": 35, "employment_income": income}
        amounts = _amounts(system, [worker], [TODDLER], names=[name])
        assert amounts == pytest.approx([expected], abs=0.001), (income, name)


def test_complete_dollars_are_counted_in_cents():
    income = np.array([44_900, 44_900.99, 44_901, 44_901.99, 44_902, 0, 131_071.99])
    expected = [0, 0, 1, 1, 2, 0, 86_171]
    for values in (income, income.astype(np.float32)):
        assert complete_dollars(values, 44_900).tolist() == expected
    # 44,901.20 is one complete dollar over 44,900.20, although its 32-bit
    # value falls short of it.
    for values in (np.array([44_901.2]), np.array([44_901.2], dtype=np.float32)):
        assert complete_dollars(values, np.float64(44_900.2)).tolist() == [1]
    # The threshold rounds to the nearest cent too: 44,900.004 to 44,900.00,
    # and 44,900.006 to 44,900.01.
    income = np.array([44_900.99, 44_901, 44_901.01])
    assert complete_dollars(income, 44_900.004).tolist() == [0, 1, 1]
    assert complete_dollars(income, 44_900.006).tolist() == [0, 0, 1]
    assert complete_dollars(income, np.inf).tolist() == [0, 0, 0]
    # 1.0050000000000001 rounds to 1.01.
    assert complete_dollars(np.array([2.0, 3.0]), 1.0050000000000001).tolist() == [
        0,
        1,
    ]
    # A 32-bit income is read in 64 bits, 44,901.00 over 44,900.01.
    income = np.array([44_901], dtype=np.float32)
    assert complete_dollars(income, 44_900.0055).tolist() == [0]
    # In 32 bits, an excess of 217,244.99 would round up to the next dollar.
    assert complete_dollars(np.array([262_144.99]), 44_900).tolist() == [217_244]
    # A large excess keeps each whole dollar, and an income below counts none.
    income = np.array([16_777_215, 16_777_216, -1e30], dtype=np.float32)
    assert complete_dollars(income, 16_777_214).tolist() == [1, 2, 0]
    # 10,781,377.54 - 7,471,448.54 falls just short of 3,309,929 in 64 bits.
    income = np.array([10_781_377.54])
    assert complete_dollars(income, 7_471_448.54).tolist() == [3_309_929]
    # No overflow at a finite threshold however large.
    with np.errstate(all="raise"):
        assert complete_dollars(np.array([44_901.0]), 1e307).tolist() == [0]
        assert complete_dollars(np.array([1.0]), -1e307).tolist() == [1e307]
        assert complete_dollars(np.array([-1e308]), 1e308).tolist() == [0]
        # 10**17 dollars has more cents than 64-bit integers hold.
        assert complete_dollars(np.array([1e17]), 0).tolist() == [1e17]
        income = np.array([np.inf, -np.inf, np.inf, np.nan, 1e300])
        threshold = np.array([np.inf, -np.inf, -np.inf, 0, 1e300])
        result = complete_dollars(income, threshold)
    assert result[:3].tolist() == [0, 0, np.inf]
    assert np.isnan(result[3]) and result[4] == 0


def test_whole_cents_rounds_the_stored_value():
    # 0.015 is stored just below 1.5 cents and 0.025 just above 2.5 cents,
    # though each times 100 gives exactly a half in 64 bits.
    assert whole_cents(np.array([0.015, 0.025])).tolist() == [1, 3]


def test_a_zero_rate_abates_nothing_at_any_income():
    with np.errstate(all="raise"):
        assert abated(np.array([np.inf, 5.0]), 0).tolist() == [0, 0]


def test_a_complete_dollar_over_each_whole_cent_counts():
    for cent in range(3_276_800, 3_276_900):
        # Some of these thresholds, such as $32,768.05, times 100 exceed their
        # whole number of cents in binary.
        income = np.array([cent + 99, cent + 100, cent + 101]) / 100
        assert complete_dollars(income, cent / 100).tolist() == [0, 1, 1], cent


@pytest.mark.parametrize(
    "parent, income, ftc",
    [
        # Businesses of +10,000 and -10,000 that net to zero, then to -5,000.
        ({"self_employment_activity_losses": 10_000}, 70_000, 1_018.5),
        (
            {
                "self_employment_income": -5_000,
                "self_employment_activity_losses": 15_000,
            },
            70_000,
            1_018.5,
        ),
        ({"investment_activity_losses": 10_000}, 70_000, 1_018.5),
        (
            {"investment_income": -5_000, "investment_activity_losses": 15_000},
            70_000,
            1_018.5,
        ),
        ({"self_employment_income": -5_000}, 60_000, 3_768.5),
        ({"investment_income": -5_000}, 60_000, 3_768.5),
        (
            {
                "self_employment_income": 10_000,
                "self_employment_activity_losses": -5_000,
            },
            70_000,
            1_018.5,
        ),
        (
            {"investment_income": 10_000, "investment_activity_losses": -5_000},
            70_000,
            1_018.5,
        ),
        (
            {"self_employment_income": 10_000, "investment_income": -10_000},
            70_000,
            1_018.5,
        ),
        (
            {"self_employment_income": -5_000, "investment_income": 10_000},
            70_000,
            1_018.5,
        ),
    ],
)
def test_a_losing_activity_is_ignored(system, parent, income, ftc):
    parent = {"age": 35, "employment_income": 60_000, **parent}
    names = ["family_income", FTC]
    assert _amounts(system, [parent], [CHILD], names=names) == _close(income, ftc)


@pytest.mark.parametrize(
    "child_incomes, added",
    [([400, 400], 0), ([500, 500], 0), ([900, 400], 400), ([900, 700], 600)],
)
def test_each_child_has_the_exemption(system, child_incomes, added):
    children = [{**CHILD, "investment_income": amount} for amount in child_incomes]
    income = _amounts(system, [WORKER], children, names=["family_income"])
    assert income == _close(30_000 + added)


def test_a_childs_income_needs_a_caregiver(system):
    child = {**CHILD, "investment_income": 1_000}
    families = [([], [child], {}), ([{"age": 35}], [child], {})]
    simulation = _simulation(system, families)
    assert simulation.calculate("family_income", "2027").tolist() == [0, 500]
    assert simulation.calculate(FTC, "2027").tolist() == [0, 7_921]


# Periods and reforms


@pytest.mark.parametrize("label", ["year:2026-04", "year:2026-05", "year:2026-07"])
@pytest.mark.parametrize("name", [FTC, IWTC, BEST_START, "family_income"])
def test_only_bare_years_name_a_tax_year(system, name, label):
    simulation = _simulation(system, [([WORKER], [CHILD], {})])
    with pytest.raises(ValueError, match="bare years"):
        simulation.calculate(name, label)


DATE_INPUTS = [
    "child_birth_date",
    "child_due_date",
    "wff_child_last_day",
    "in_work_tax_credit_first_day",
    "in_work_tax_credit_last_day",
]


def _credit_with_date(system, name, value):
    on_family = name.startswith("in_work")
    child = TODDLER if on_family else {**TODDLER, name: value}
    inputs = {name: value} if on_family else {}
    simulation = _simulation(system, [([WORKER], [child], inputs)])
    variable = IWTC if on_family else BEST_START
    return simulation.calculate(variable, "2027")


@pytest.mark.parametrize("name", DATE_INPUTS)
@pytest.mark.parametrize(
    "value",
    [
        "1 May 2026",
        "2026",
        "2026-05",
        "2026-5-1",
        "20260501",
        "2026-W18-5",
        "2026-05-01T00:00",
        "2026-05-01 00:00:00",
        " 2026-05-01",
        "2026-05-01 ",
        " ",
        "+2026-05-01",
        "2026-05-01\n",
        "2026-05-01\0",
        "\0",
        "２０２６-05-01",
        "2026-02-29",
        "2026-13-01",
        "2026-04-31",
        "2026-00-10",
        "0000-01-01",
        "-001-01-01",
        "99999-01-01",
        "NaT",
        "today",
        "None",
        "0",
    ],
)
def test_a_date_that_is_not_iso_raises(system, name, value):
    with pytest.raises(ValueError, match=f"{name} must be empty or an ISO date"):
        _credit_with_date(system, name, value)


@pytest.mark.parametrize("name", DATE_INPUTS)
@pytest.mark.parametrize("value", ["", "2024-02-29", "2026-05-01", "9999-12-31"])
def test_a_whole_date_or_an_empty_one_is_read(system, name, value):
    assert np.isfinite(_credit_with_date(system, name, value)).all()


def test_iso_dates_reads_each_person_in_order():
    given = np.array(["2026-05-01", "", "2024-02-29", "2026-05-01", "0001-01-01"])
    for values in (given, given.astype(object), list(given)):
        dates = iso_dates(values, "child_birth_date")
        expected = ["2026-05-01", "NaT", "2024-02-29", "2026-05-01", "0001-01-01"]
        assert dates.astype(str).tolist() == expected
    assert iso_dates(np.array([], dtype=object), "child_birth_date").size == 0
    grid = np.array([["2026-05-01", ""], ["", "2024-02-29"]], dtype=object)
    expected = [["2026-05-01", "NaT"], ["NaT", "2024-02-29"]]
    assert iso_dates(grid, "child_birth_date").astype(str).tolist() == expected


@pytest.mark.parametrize("value", ["2026-05-01\0", "\0"])
def test_iso_dates_keeps_a_null_character_at_the_end(value):
    for given in (value, [value], ["2026-05-01", value], np.array(value, object)):
        with pytest.raises(ValueError, match="child_birth_date must be empty or"):
            iso_dates(given, "child_birth_date")


@pytest.mark.parametrize("status", [{}, {"wff_veterans_payment": True}])
def test_a_last_day_before_the_first_raises(system, status):
    inputs = {
        "in_work_tax_credit_first_day": "2026-06-28",
        "in_work_tax_credit_last_day": "2026-06-27",
    }
    with pytest.raises(ValueError, match="last_day must not be before in_work"):
        _amounts(system, [{**WORKER, **status}], [CHILD], inputs)


@pytest.mark.parametrize(
    "birth, last, days",
    [
        ("2026-10-01", "2026-10-01", 1),
        ("2026-10-01", "2026-10-02", 2),
        ("2026-10-01", "2026-09-30", None),
        ("2026-10-01", "1999-01-01", None),
        # A last day outside the tax year, and one with no birth date to check.
        ("2020-10-01", "2025-12-31", 0),
        ("2020-10-01", "2028-12-31", 365),
        ("", "1999-01-01", 0),
    ],
)
def test_a_last_day_before_birth_raises(system, birth, last, days):
    child = {"age": 6, "child_birth_date": birth, "wff_child_last_day": last}
    if days is None:
        with pytest.raises(ValueError, match="wff_child_last_day must not be before"):
            _amounts(system, [WORKER], [child])
    else:
        ftc = _amounts(system, [WORKER], [child])[0]
        assert ftc == pytest.approx(7_921 * days / 365, abs=0.002)


# Families without members


OUTPUTS = [
    FTC,
    IWTC,
    BEST_START,
    "family_tax_credit_before_abatement",
    "in_work_tax_credit_before_abatement",
    "family_credit_abatement",
    "family_income",
    "best_start_family_income",
    "num_children",
]


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("empty", [1, 2])
def test_a_family_without_members_changes_nothing(system, position, empty):
    worker = {"age": 35, "employment_income": 60_000}
    toddler = {**TODDLER, "investment_income": 900, "wff_care_payment_child": True}
    populated = [
        ([worker, PARTNER], [CHILD, {**CHILD, "investment_income": 700}], {}),
        ([WORKER], [toddler], {}),
    ]
    families = [*populated]
    families[position:position] = [([], [], {})] * empty
    alone = _simulation(system, populated)
    simulation = _simulation(system, families)
    for name in OUTPUTS:
        expected = alone.calculate(name, "2027").tolist()
        assert any(expected)
        expected[position:position] = [0] * empty
        assert simulation.calculate(name, "2027").tolist() == expected, name


def test_a_family_without_members_after_one_without_a_child_role(system):
    # wff_child_member asks each person's family whether it has a child role.
    families = [([WORKER, {"age": 8}], [], {}), ([], [], {})]
    simulation = _simulation(system, families)
    assert simulation.calculate(FTC, "2027").tolist() == [7_921, 0]


# Inputs that the credits do not read


@pytest.mark.parametrize(
    "parent, child, family",
    [
        ({}, {}, {"num_children": 3}),
        ({}, {}, {"num_children": 0}),
        ({}, {"is_child": False}, {}),
        ({"is_child": True}, {}, {}),
    ],
)
def test_num_children_and_is_child_change_no_credit(system, parent, child, family):
    parents, children = [{**WORKER, **parent}], [{**TODDLER, **child}]
    expected = _close(7_921, 7_670, 4_041)
    assert _amounts(system, parents, children, family) == expected


def test_roles_and_dates_count_the_children(system):
    # Three children, then a child who left before the year, and an adult in
    # the child role.
    three = [TODDLER, CHILD, CHILD]
    ftc = _amounts(system, [WORKER], three)[0]
    assert ftc == pytest.approx(7_921 + 2 * 6_454, abs=0.002)
    left = {**TODDLER, "wff_child_last_day": "2026-03-31"}
    assert _amounts(system, [WORKER], [left]) == _close(0, 0, 0)
    assert _amounts(system, [WORKER], [{"age": 19}]) == _close(0, 0, 0)


def test_a_parent_under_16_beside_declared_children_is_a_caregiver(system):
    # The family declares a child, so the 15-year-old parent is no child: there is
    # one child, and the parent's 1,000 of investment income counts in full.
    young = {"age": 15, "has_partner": True, "investment_income": 1_000}
    names = [FTC, "num_children", "family_income"]
    amounts = _amounts(system, [WORKER, young], [CHILD], names=names)
    assert amounts == _close(7_921, 1, 31_000)


def test_a_family_whose_parents_are_all_under_16_has_no_income(system):
    # With no child role declared, members under 16 are children, and no one is
    # the caregiver whose income would include theirs (section MB 11).
    children = [{"age": 15, "investment_income": 1_000}, {"age": 8}]
    names = [FTC, "num_children", "family_income", "best_start_family_income"]
    assert _amounts(system, children, [], names=names) == _close(0, 2, 0, 0)


def test_period_2021_has_a_child_count_and_no_amounts(system):
    families = [([WORKER], [CHILD], {})]
    count = _simulation(system, families, "2021").calculate("num_children", "2021")
    assert count.tolist() == [1]
    for name in OUTPUTS[:-1]:
        simulation = _simulation(system, families, "2021")
        with pytest.raises(ValueError, match="has no value on 2020-04-01"):
            simulation.calculate(name, "2021")


@pytest.mark.parametrize(
    "path, value, expected",
    [
        # From 1 January 2027, on $60,000: the last 90 days of 365, or the 13
        # whole weeks that end in them.
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            54_900,
            7_921 - (15_100 * 275 + 5_100 * 90) * 0.275 / 365,
        ),
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            0.375,
            7_921 - 15_100 * (0.275 * 275 + 0.375 * 90) / 365,
        ),
        (
            "family_tax_credit_rates.rates.eldest_child",
            8_921,
            7_921 + 1_000 * 90 / 365 - 15_100 * 0.275,
        ),
    ],
)
def test_a_1_january_reform_changes_the_last_90_days(path, value, expected):
    system = NewZealandTaxBenefitSystem()
    parameter = system.parameters.gov.ird.working_for_families
    for part in path.split("."):
        parameter = getattr(parameter, part)
    parameter.update(start="2027-01-01", value=value)
    worker = {"age": 35, "employment_income": 60_000}
    amounts = _amounts(system, [worker], [CHILD], names=[FTC])
    assert amounts == _close(expected)


def test_a_1_january_in_work_tax_credit_reform_changes_13_weeks():
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters.gov.ird.working_for_families.in_work_tax_credit.rates
    rates.base_rate.update(start="2027-01-01", value=8_670)
    amounts = _amounts(system, [WORKER], [CHILD], names=[IWTC])
    assert amounts == _close(7_670 + 1_000 * 13 / 52)


def _reformed(path, start, value):
    system = NewZealandTaxBenefitSystem()
    parameter = system.parameters.gov.ird.working_for_families
    for part in path.split("."):
        parameter = getattr(parameter, part)
    parameter.update(start=start, value=value)
    return system


@pytest.mark.parametrize(
    "path, value, income, children, name, expected",
    [
        (
            "family_tax_credit_rates.rates.subsequent_child",
            7_454,
            30_000,
            [CHILD] * 4,
            FTC,
            7_921 + 3 * 6_454 + 3 * 1_000 * 90 / 365,
        ),
        (
            "in_work_tax_credit.rates.additional_child_rate",
            1_780,
            30_000,
            [CHILD] * 5,
            IWTC,
            7_670 + 2 * 780 + 2 * 1_000 * 13 / 52,
        ),
        (
            "best_start.rates.annual_rate",
            5_041,
            30_000,
            [TODDLER],
            BEST_START,
            4_041 + 1_000 * 90 / 365,
        ),
        (
            "best_start.income_test.threshold",
            80_000,
            90_000,
            [TODDLER],
            BEST_START,
            4_041 - (11_000 * 275 + 10_000 * 90) * 0.21 / 365,
        ),
        (
            "best_start.income_test.abatement_rate",
            0.31,
            90_000,
            [TODDLER],
            BEST_START,
            4_041 - 11_000 * (0.21 * 275 + 0.31 * 90) / 365,
        ),
    ],
)
def test_a_1_january_reform_of_another_amount_changes_its_last_days(
    path, value, income, children, name, expected
):
    system = _reformed(path, "2027-01-01", value)
    worker = {"age": 35, "employment_income": income}
    assert _amounts(system, [worker], children, names=[name]) == _close(expected)


@pytest.mark.parametrize(
    "start, income", [("2026-04-01", 90_250), ("2027-01-01", 90_500)]
)
def test_the_exemption_is_read_on_1_april(start, income):
    path = "family_scheme_income.child_passive_income_exemption"
    worker = {"age": 35, "employment_income": 90_000}
    child = {**CHILD, "investment_income": 1_000}
    system = _reformed(path, start, 750)
    names = ["family_income"]
    assert _amounts(system, [worker], [child], names=names) == _close(income)


@pytest.mark.parametrize("start, days", [("2026-04-01", 183), ("2027-01-01", 365)])
def test_the_age_limit_is_read_on_1_april(start, days):
    # At 24 months, the child born on 1 October 2024 stops on 1 October 2026.
    system = _reformed("best_start.eligibility.max_age_months", start, 24)
    best_start = _amounts(system, [WORKER], [TODDLER])[2]
    assert best_start == pytest.approx(4_041 * days / 365, abs=0.002)


def test_a_reformed_cohort_is_read_at_each_birth_date():
    path = "best_start.eligibility.eligible_by_birth_date"
    system = _reformed(path, "2027-01-01", False)
    children = [
        {"age": 0, "child_birth_date": "2026-12-31"},
        {"age": 0, "child_birth_date": "2027-01-01"},
    ]
    best_start = _amounts(system, [WORKER], children)[2]
    assert best_start == pytest.approx(4_041 * 91 / 365, abs=0.002)


@pytest.mark.parametrize(
    "start, amount",
    [(None, 1_731), ("2027-01-01", 4_041), ("2027-02-02", 1_731)],
)
def test_a_reformed_first_year_exemption_is_read_at_the_birth_date(start, amount):
    path = "best_start.income_test.first_year_exempt_by_birth_date"
    system = _reformed(path, start, True) if start else NewZealandTaxBenefitSystem()
    worker = {"age": 35, "employment_income": 90_000}
    newborn = {"age": 0, "child_birth_date": "2027-02-01"}
    best_start = _amounts(system, [worker], [newborn])[2]
    assert best_start == pytest.approx(amount * 59 / 365, abs=0.002)


# Each amount, threshold and exemption must be a whole number of cents from 0
# to 10**15, each rate from 0 to 1, and the age limit whole months to 1,200.


@pytest.mark.parametrize(
    "path, value",
    [
        ("family_tax_credit_rates.rates.eldest_child", -1),
        ("family_tax_credit_rates.rates.subsequent_child", 6_454.001),
        ("family_tax_credit_income_test.thresholds.full_payment_threshold", 44_900.005),
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            1.0050000000000001,
        ),
        ("family_tax_credit_income_test.thresholds.abatement_rate", -0.275),
        ("family_tax_credit_income_test.thresholds.abatement_rate", 1.01),
        ("in_work_tax_credit.rates.base_rate", 2 * 10**15),
        ("in_work_tax_credit.rates.additional_child_rate", 1e-14),
        ("in_work_tax_credit.rates.additional_child_rate", 1e308),
        ("best_start.rates.annual_rate", -1),
        ("best_start.income_test.threshold", float("inf")),
        ("best_start.income_test.abatement_rate", 1e308),
        ("best_start.income_test.abatement_rate", 1.01),
        ("family_scheme_income.child_passive_income_exemption", 500.99609375),
        ("best_start.eligibility.max_age_months", 36.5),
        ("best_start.eligibility.max_age_months", -1),
        ("best_start.eligibility.max_age_months", 1_201),
    ],
)
def test_a_reform_outside_the_ranges_raises(path, value):
    system = _reformed(path, "2026-04-01", value)
    with pytest.raises(ValueError, match=path.split(".")[-1]):
        _amounts(system, [WORKER], [CHILD, TODDLER])


@pytest.mark.parametrize(
    "path, value, income, expected",
    [
        (
            "family_tax_credit_income_test.thresholds.full_payment_threshold",
            10**15,
            1_000_000,
            [7_921 + 6_454, 7_670, 0],
        ),
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            1,
            44_910,
            [7_921 + 6_454 - 10, 7_670, 4_041],
        ),
        (
            "family_tax_credit_income_test.thresholds.abatement_rate",
            0,
            1_000_000,
            [7_921 + 6_454, 7_670, 0],
        ),
        (
            "best_start.income_test.abatement_rate",
            1,
            79_010,
            [7_921 + 6_454 - 34_110 * 0.275, 7_670, 4_031],
        ),
        ("best_start.eligibility.max_age_months", 1_200, 30_000, None),
    ],
)
def test_a_reform_at_the_ends_of_the_ranges_computes(path, value, income, expected):
    system = _reformed(path, "2026-04-01", value)
    worker = {"age": 35, "employment_income": income}
    with np.errstate(all="raise"):
        amounts = _amounts(system, [worker], [CHILD, TODDLER])
    if expected is None:
        # The age limit reaches the 8-year-old too: two children's Best Start.
        expected = [7_921 + 6_454, 7_670, 2 * 4_041]
    assert amounts == pytest.approx(expected, abs=0.01)


def test_the_largest_amounts_stay_finite():
    system = _reformed("in_work_tax_credit.rates.base_rate", "2026-04-01", 10**15)
    credits = system.parameters.gov.ird.working_for_families
    credits.in_work_tax_credit.rates.additional_child_rate.update(
        start="2026-04-01", value=10**15
    )
    thresholds = credits.family_tax_credit_income_test.thresholds
    thresholds.full_payment_threshold.update(start="2026-04-01", value=0)
    thresholds.abatement_rate.update(start="2026-04-01", value=1)
    # One week ends from 1 to 13 April, and $1e30 abates every credit to zero.
    rich = {"age": 35, "employment_income": 1e30}
    dates = {
        "in_work_tax_credit_first_day": "2026-04-01",
        "in_work_tax_credit_last_day": "2026-04-13",
    }
    # Five children, with the In-Work Tax Credit from 28 March: no week ends.
    worker = {"age": 35, "employment_income": 30_000}
    late = {"in_work_tax_credit_first_day": "2027-03-28"}
    families = [([rich], [CHILD] * 4, dates), ([worker], [CHILD] * 5, late)]
    simulation = _simulation(system, families)
    with np.errstate(all="raise"):
        iwtc = simulation.calculate(IWTC, "2027").tolist()
        ftc = simulation.calculate(FTC, "2027").tolist()
    # The second family's 33,737 of Family Tax Credit less 30,000 of abatement.
    assert iwtc == [0, 0] and ftc == [0, 3_737]


def test_a_large_best_start_leaves_a_neighbour_at_zero():
    system = _reformed("best_start.rates.annual_rate", "2026-04-01", 10**15)
    best_start = system.parameters.gov.ird.working_for_families.best_start
    best_start.income_test.abatement_rate.update(start="2026-04-01", value=1)
    best_start.income_test.threshold.update(start="2026-04-01", value=0)
    school = ([WORKER], [CHILD], {})
    toddlers = ([{"age": 35, "employment_income": 2}], [TODDLER, TODDLER], {})
    with np.errstate(all="raise"):
        alone = _simulation(system, [school]).calculate(BEST_START, "2027")
        both = _simulation(system, [school, toddlers]).calculate(BEST_START, "2027")
    assert alone.tolist() == [0]
    assert both.tolist() == [0, pytest.approx(2 * 10**15 - 2, rel=1e-7)]


@pytest.mark.parametrize(
    "incomes",
    [
        # 4,194,304.25 lies halfway between two 32-bit amounts.
        [4_194_804, 500.03, 500.03, 500.19],
        [131_570.01, 500.01, 500.02, 512.97],
        [99_999.99, 0.01, 777.77, 1_234.56],
    ],
)
def test_family_income_does_not_depend_on_the_childrens_order(incomes):
    system = _reformed(
        "family_tax_credit_income_test.thresholds.full_payment_threshold",
        "2026-04-01",
        4_194_303.5,
    )
    adult = {"age": 35}
    families = [
        ([adult], [{**CHILD, "investment_income": amount} for amount in order], {})
        for order in (incomes, incomes[::-1], incomes[1:] + incomes[:1])
    ]
    simulation = _simulation(system, families)
    names = ["family_income", "family_credit_abatement", FTC]
    for name in names:
        values = simulation.calculate(name, "2027").tolist()
        assert values[0] == values[1] == values[2], name
    exact = sum(max(round(amount * 100) - 50_000, 0) for amount in incomes) / 100
    stored = float(np.float32(exact))
    assert simulation.calculate("family_income", "2027")[0] == stored


@pytest.mark.parametrize("care_payment", [False, True])
@pytest.mark.parametrize(
    "child",
    [
        # Investments that make $1,100 and $600 of losses that net to $500.
        {"investment_income": 500, "investment_activity_losses": 600},
        # A business loss does not reduce the child's investment income.
        {"investment_income": 1_100, "self_employment_income": -600},
    ],
)
def test_a_childs_passive_income_counts_the_investments_that_make_money(
    system, care_payment, child
):
    child = {**CHILD, **child, "wff_care_payment_child": care_payment}
    worker = {"age": 35, "employment_income": 44_900}
    names = ["family_income", "best_start_family_income"]
    amounts = _amounts(system, [worker], [child], names=names)
    assert amounts == _close(44_900 if care_payment else 45_500, 45_500)


def test_a_childs_passive_income_lowers_the_family_tax_credit(system):
    child = {**CHILD, "investment_income": 500, "investment_activity_losses": 600}
    worker = {"age": 35, "employment_income": 44_900}
    amounts = _amounts(system, [worker], [child], names=[FTC])
    assert amounts == _close(7_921 - 600 * 0.275)


def test_a_whole_cent_exemption_counts_to_the_cent():
    path = "family_scheme_income.child_passive_income_exemption"
    system = _reformed(path, "2026-04-01", 500.13)
    child = {**CHILD, "investment_income": 501.12}
    worker = {"age": 35, "employment_income": 44_900}
    # The child's 99 cents over $500.13 leave family income short of a
    # complete dollar over $44,900.
    amounts = _amounts(system, [worker], [child], names=[FTC])
    assert amounts == _close(7_921)


@pytest.mark.parametrize(
    "value", [[b"2026-05-01"], np.array([b"2026-05-01"], dtype=object)]
)
def test_iso_dates_rejects_bytes(value):
    with pytest.raises(ValueError, match="child_birth_date"):
        iso_dates(value, "child_birth_date")
