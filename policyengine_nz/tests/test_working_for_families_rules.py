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
    complete_dollars,
    net_credits,
    weekly_amounts,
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
    assert weekly_amounts(entitled, counts, base, additional).tolist() == (
        expected.tolist()
    )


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
        ("2026-06-28", "2026-06-01", 0),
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


# Family scheme income (sections MB 3, MB 11, MD 13 and MG 3)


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


def test_complete_dollars_are_counted_in_cents():
    income = np.array([44_900, 44_900.99, 44_901, 44_901.99, 44_902, 0, 131_071.99])
    expected = [0, 0, 1, 1, 2, 0, 86_171]
    for values in (income, income.astype(np.float32)):
        assert complete_dollars(values, 44_900).tolist() == expected
    # 44,901.20 is one complete dollar over 44,900.20, although its 32-bit
    # value falls short of it.
    for values in (np.array([44_901.2]), np.array([44_901.2], dtype=np.float32)):
        assert complete_dollars(values, np.float64(44_900.2)).tolist() == [1]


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


@pytest.mark.parametrize(
    "name",
    [
        "child_birth_date",
        "child_due_date",
        "wff_child_last_day",
        "in_work_tax_credit_first_day",
        "in_work_tax_credit_last_day",
    ],
)
def test_a_date_that_is_not_iso_raises(system, name):
    on_family = name.startswith("in_work")
    child = TODDLER if on_family else {**TODDLER, name: "1 May 2026"}
    inputs = {name: "1 May 2026"} if on_family else {}
    simulation = _simulation(system, [([WORKER], [child], inputs)])
    variable = IWTC if on_family else BEST_START
    with pytest.raises(ValueError, match=f"{name} must be empty or an ISO date"):
        simulation.calculate(variable, "2027")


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
