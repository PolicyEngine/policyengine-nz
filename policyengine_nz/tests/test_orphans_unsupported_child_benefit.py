"""Tests for Orphan's Benefit and Unsupported Child's Benefit (SSA 2018 ss 43-48)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_ocb_all_four_age_bands_and_mutual_exclusivity():
    # Effective 1 April 2026 (SL 2026/36):
    # - Under 5: $301.53/wk
    # - 5-9:     $303.62/wk
    # - 10-13:   $327.16/wk
    # - 14+:     $350.58/wk
    sim = _sim(
        {
            "people": {
                "c3": {"age": {"2027": 3}, "receiving_orphans_benefit": {"2027": True}},
                "c5": {"age": {"2027": 5}, "receiving_orphans_benefit": {"2027": True}},
                "c10": {
                    "age": {"2027": 10},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                },
                "c14": {
                    "age": {"2027": 14},
                    "receiving_orphans_benefit": {"2027": True},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                },
                "c18": {
                    "age": {"2027": 18},
                    "receiving_orphans_benefit": {"2027": True},
                },
                "indep": {
                    "age": {"2027": 16},
                    "is_financially_independent": {"2027": True},
                    "receiving_orphans_benefit": {"2027": True},
                },
            }
        }
    )
    ob = sim.calculate("orphans_benefit", 2027)
    ucb = sim.calculate("unsupported_childs_benefit", 2027)
    assert list(ob) == pytest.approx(
        [301.53 * 52.0, 303.62 * 52.0, 0.0, 350.58 * 52.0, 9_115.08, 0.0], abs=0.02
    )
    # c14 has both flags set -> Orphan's Benefit takes priority, UCB is $0.
    assert list(ucb) == pytest.approx(
        [0.0, 0.0, 327.16 * 52.0, 0.0, 0.0, 0.0], abs=0.02
    )
    # Non-taxable under ITA 2007 s CW 33.
    assert list(sim.calculate("taxable_income", 2027)) == pytest.approx([0.0] * 6)
    # Pre-2026 period returns 0.
    assert sim.calculate("orphans_benefit", 2025)[0] == 0.0
    assert sim.calculate("unsupported_childs_benefit", 2025)[2] == 0.0


def test_ocb_child_income_diminution_exact_dollars_earnings_exemption_and_caregiver_age():
    # Child aged 14+: annual rate = $350.58 * 52 = $18,230.16; 50% threshold = $9,115.08.
    # - Personal employment earnings ($20,000) are EXEMPT -> full $18,230.16.
    # - Non-earned income = $9,116.07 (excess $0.99 -> 0 complete dollars) -> full $18,230.16.
    # - Non-earned income = $9,116.08 (excess $1.00 -> 1 complete dollar) -> $18,229.16.
    # - Non-earned income = $30,000 (exceeds annual rate) -> $0.
    # - Caregiver aged 17 in explicit benefit_unit fails s 44(a) -> $0.
    sim = _sim(
        {
            "people": {
                "cg_ok": {"age": {"2027": 40}},
                "earner": {
                    "age": {"2027": 15},
                    "employment_income": {"2027": 20_000.0},
                    "receiving_orphans_benefit": {"2027": True},
                },
                "sub_dollar": {
                    "age": {"2027": 15},
                    "orphans_unsupported_child_non_earned_annual_income": {
                        "2027": 9_116.07
                    },
                    "receiving_orphans_benefit": {"2027": True},
                },
                "one_dollar": {
                    "age": {"2027": 15},
                    "orphans_unsupported_child_non_earned_annual_income": {
                        "2027": 9_116.08
                    },
                    "receiving_orphans_benefit": {"2027": True},
                },
                "high_inv": {
                    "age": {"2027": 15},
                    "investment_income": {"2027": 30_000.0},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                },
                "cg_minor": {"age": {"2027": 17}},
                "child_minor_cg": {
                    "age": {"2027": 10},
                    "receiving_orphans_benefit": {"2027": True},
                },
            },
            "benefit_units": {
                "b1": {
                    "adults": ["cg_ok"],
                    "children": ["earner", "sub_dollar", "one_dollar", "high_inv"],
                },
                "b2": {"adults": ["cg_minor"], "children": ["child_minor_cg"]},
            },
            "households": {
                "h1": {
                    "members": [
                        "cg_ok",
                        "earner",
                        "sub_dollar",
                        "one_dollar",
                        "high_inv",
                    ]
                },
                "h2": {"members": ["cg_minor", "child_minor_cg"]},
            },
        }
    )
    ob = sim.calculate("orphans_benefit", 2027)
    ucb = sim.calculate("unsupported_childs_benefit", 2027)
    assert ob[1] == pytest.approx(18_230.16, abs=0.02)
    assert ob[2] == pytest.approx(18_230.16, abs=0.02)
    assert ob[3] == pytest.approx(18_229.16, abs=0.02)
    assert ucb[4] == 0.0
    assert ob[6] == 0.0

    # Negative non-earned income raises ValueError; +inf investment income yields $0.
    sim_neg = _sim(
        {
            "people": {
                "c": {
                    "age": {"2027": 10},
                    "orphans_unsupported_child_non_earned_annual_income": {
                        "2027": -10.0
                    },
                    "receiving_orphans_benefit": {"2027": True},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="non-negative"):
        sim_neg.calculate("orphans_benefit", 2027)

    sim_inf = _sim(
        {
            "people": {
                "c_pos": {
                    "age": {"2027": 10},
                    "investment_income": {"2027": np.inf},
                    "receiving_orphans_benefit": {"2027": True},
                },
                "c_neg": {
                    "age": {"2027": 15},
                    "investment_income": {"2027": -np.inf},
                    "receiving_orphans_benefit": {"2027": True},
                },
            }
        }
    )
    assert list(sim_inf.calculate("orphans_benefit", 2027)) == [0.0, 0.0]


def test_ocb_caregiver_required_in_explicit_units_and_annual_grants():
    # Explicit benefit units without an 18+ adult fail s 44(a)/s 47(a) whether
    # the minor is listed under children or adults.
    sim_no_adult = _sim(
        {
            "people": {
                "c_child_only": {
                    "age": {"2027": 15},
                    "receiving_orphans_benefit": {"2027": True},
                },
                "c_minor_adult": {
                    "age": {"2027": 15},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                },
            },
            "benefit_units": {
                "b1": {"children": ["c_child_only"]},
                "b2": {"adults": ["c_minor_adult"]},
            },
            "households": {
                "h1": {"members": ["c_child_only"]},
                "h2": {"members": ["c_minor_adult"]},
            },
        }
    )
    assert list(sim_no_adult.calculate("orphans_benefit", 2027)) == [0.0, 0.0]
    assert list(sim_no_adult.calculate("unsupported_childs_benefit", 2027)) == [
        0.0,
        0.0,
    ]

    # Only the 2028 UCB grant applies in 2028,
    # and an unflagged adult's negative non-earned income override does not fail.
    sim_switch = _sim(
        {
            "people": {
                "cg": {
                    "age": {"2027": 40, "2028": 41},
                    "orphans_unsupported_child_non_earned_annual_income": {
                        "2027": -10.0,
                        "2028": -10.0,
                    },
                },
                "c": {
                    "age": {"2027": 14, "2028": 15},
                    "receiving_orphans_benefit": {"2027": True},
                    "receiving_unsupported_childs_benefit": {"2028": True},
                },
            },
            "benefit_units": {"b1": {"adults": ["cg"], "children": ["c"]}},
            "households": {"h1": {"members": ["cg", "c"]}},
        }
    )
    assert sim_switch.calculate("orphans_benefit", 2027)[1] == pytest.approx(
        18_230.16, abs=0.02
    )
    assert sim_switch.calculate("unsupported_childs_benefit", 2027)[1] == 0.0
    assert sim_switch.calculate("orphans_benefit", 2028)[1] == 0.0
    assert sim_switch.calculate("unsupported_childs_benefit", 2028)[1] == pytest.approx(
        18_230.16, abs=0.02
    )


def test_ocb_per_child_grants_ftc_jobseeker_exclusions_and_approved_18():
    # 1. Only Child B has a grant in 2028.
    sim_carry = _sim(
        {
            "people": {
                "child_a": {
                    "age": {"2027": 10, "2028": 11},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                },
                "child_b": {
                    "age": {"2027": 14, "2028": 15},
                    "receiving_unsupported_childs_benefit": {"2028": True},
                },
            }
        }
    )
    assert list(
        sim_carry.calculate("unsupported_childs_benefit", 2028)
    ) == pytest.approx([0.0, 350.58 * 52.0], abs=0.02)

    # 2. A child paid OB/UCB is automatically excluded from Family Tax Credit
    #    (ITA s YA 1) and from Jobseeker Support sole-parent child rates (Sch 4 Pt 1 cl 7).
    sim_excl = _sim(
        {
            "people": {
                "cg": {
                    "age": {"2027": 40},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child_ob": {
                    "age": {"2027": 14},
                    "receiving_orphans_benefit": {"2027": True},
                },
            },
            "benefit_units": {"b1": {"adults": ["cg"], "children": ["child_ob"]}},
            "families": {"f1": {"parents": ["cg"], "children": ["child_ob"]}},
            "households": {"h1": {"members": ["cg", "child_ob"]}},
        }
    )
    assert sim_excl.calculate("orphans_benefit", 2027)[1] == pytest.approx(
        18_230.16, abs=0.02
    )
    assert sim_excl.calculate("family_tax_credit", 2027)[0] == 0.0
    # Caregiver gets single 25+ Jobseeker rate (not sole-parent rate).
    assert sim_excl.calculate("jobseeker_support", 2027)[0] == pytest.approx(
        372.55 * 52.0, abs=0.50
    )

    # 3. Approval extends payment from the birthday week to December.
    sim_18 = _sim(
        {
            "people": {
                "approved": {
                    "age": {"2027": 18},
                    "receiving_orphans_benefit": {"2027": True},
                    "orphans_unsupported_child_approved_18_year_old": {"2027": True},
                },
                "unapproved": {
                    "age": {"2027": 18},
                    "receiving_orphans_benefit": {"2027": True},
                },
            }
        }
    )
    assert list(sim_18.calculate("orphans_benefit", 2027)) == pytest.approx(
        [13_672.62, 9_115.08], abs=0.02
    )


def _person(age, **inputs):
    eternal = {"child_birth_date", "wff_child_last_day"}
    return {
        key: {"ETERNITY" if key in eternal else "2027": value}
        for key, value in dict(age=age, **inputs).items()
    }


def _family(children, adults=None):
    adults = (
        adults
        if adults is not None
        else {"a": {"age": {str(year): year - 1987 for year in range(2027, 2031)}}}
    )
    return _sim(
        {
            "people": adults | children,
            "families": {"f": {"parents": list(adults), "children": list(children)}},
            "benefit_units": {
                "u": {"adults": list(adults), "children": list(children)}
            },
            "households": {"h": {"members": list(adults) + list(children)}},
        }
    )


def test_full_year_basic_rates_and_no_grant_outside_calendar_periods():
    children = {
        f"c{age}": _person(age, receiving_unsupported_childs_benefit=True)
        for age in range(3, 18)
    }
    weekly = [301.53] * 2 + [303.62] * 5 + [327.16] * 4 + [350.58] * 4
    sim = _family(children)
    assert sim.calculate("unsupported_childs_benefit", 2027)[1:] == pytest.approx(
        [rate * 52 for rate in weekly]
    )
    assert not sim.calculate("orphans_benefit", "year:2027-04-01").any()


def test_year_with_53_mondays_pays_52_weeks():
    # 1 April 2030 and 31 March 2031 are both Mondays.
    child = {"age": {"2031": 14}, "receiving_orphans_benefit": {"2031": True}}
    sim = _family({"c": child}, {"a": {"age": {"2031": 40}}})
    assert sim.calculate("orphans_benefit", 2031)[1] == pytest.approx(18230.16)


def test_annual_grants_expire_and_switch():
    child = {
        "age": {"2027": 13, "2028": 14, "2029": 15, "2030": 16},
        "receiving_orphans_benefit": {"2027": True},
        "receiving_unsupported_childs_benefit": {"2028": True, "2029": True},
    }
    sim = _family({"c": child})
    for year, ob, ucb in [
        (2027, 17012.32, 0),
        (2028, 0, 18230.16),
        (2029, 0, 18230.16),
        (2030, 0, 0),
    ]:
        assert sim.calculate("orphans_benefit", year)[1] == pytest.approx(ob)
        assert sim.calculate("unsupported_childs_benefit", year)[1] == pytest.approx(
            ucb
        )


def test_branch_replaces_grants_and_invalidates_absent_inputs():
    name = "receiving_orphans_benefit"
    child = _person(14, receiving_orphans_benefit=True)
    child["age"].update({"2028": 15, "2029": 16})
    sim = _family({"c": child, "d": _person(14)})
    assert sim.calculate("orphans_benefit", 2027) == pytest.approx([0, 18230.16, 0])
    switch = sim.get_branch("switch")
    switch.set_input(name, 2027, np.array([False, False, True]))
    assert switch.calculate("orphans_benefit", 2027) == pytest.approx([0, 0, 18230.16])
    assert sim.calculate("orphans_benefit", 2028)[1] == 0
    assert sim.calculate("orphans_benefit", 2029)[1] == 0
    add = sim.get_branch("add")
    add.set_input(name, 2029, np.array([False, True, False]))
    assert add.calculate("orphans_benefit", 2029)[1] == pytest.approx(18230.16)
    remove = add.get_branch("remove")
    remove.set_input(name, 2029, np.zeros(3, dtype=bool))
    assert remove.calculate("orphans_benefit", 2029)[1] == 0
    assert sim.calculate("orphans_benefit", 2029)[1] == 0


def test_mondays_through_birthday_or_approved_december():
    def child(date, **inputs):
        return _person(
            18, receiving_orphans_benefit=True, child_birth_date=date, **inputs
        )

    approved = child("2009-02-01", orphans_unsupported_child_approved_18_year_old=True)
    for key, value in approved.items():
        if key == "child_birth_date":
            continue
        value["2028"] = 19 if key == "age" else value["2027"]
    sim = _family(
        {
            "oct": child("2008-10-01"),
            "monday": child("2008-10-05"),
            "income": child("2008-10-01", investment_income=10115.08),
            "feb": child("2009-02-01"),
            "approved": approved,
        }
    )
    assert sim.calculate("orphans_benefit", 2027) == pytest.approx(
        [0, 9115.08, 9465.66, 8615.08, 15425.52, 18230.16]
    )
    assert sim.calculate("family_tax_credit", 2027)[0] == 0
    assert sim.calculate("orphans_benefit", 2028)[-1] == pytest.approx(13672.62)


def test_recipient_cannot_be_own_carer():
    adults = {
        "student": _person(
            18,
            receiving_orphans_benefit=True,
            orphans_unsupported_child_approved_18_year_old=True,
        )
    }
    assert _family({}, adults).calculate("orphans_benefit", 2027)[0] == 0
    adults["a"] = _person(40)
    assert _family({}, adults).calculate("orphans_benefit", 2027)[0] == pytest.approx(
        13672.62
    )


@pytest.mark.parametrize(
    "grant", ["receiving_orphans_benefit", "receiving_unsupported_childs_benefit"]
)
def test_credit_children_and_income(grant):
    adults = {"a": _person(40, employment_income=30000, work_hours_per_week=40)}
    niece = _person(14, wff_care_payment_child=False, **{grant: True})
    sim = _family({"n": niece}, adults)
    assert sim.calculate("minimum_family_tax_credit", 2027)[0] == 0
    assert sim.calculate("family_tax_credit", 2027)[0] == 0
    assert sim.calculate("in_work_tax_credit", 2027)[0] == 7670
    children = {"n": niece, "c": _person(8)}
    sim = _family(children, adults)
    assert sim.calculate("minimum_family_tax_credit", 2027)[0] == 10762
    assert sim.calculate("family_tax_credit", 2027)[0] == 7921
    niece["investment_income"] = {"2027": 1000}
    sim = _family(children, {"a": _person(40, employment_income=44900)})
    assert sim.calculate("family_income", 2027)[0] == 44900
    assert sim.calculate("best_start_family_income", 2027)[0] == 45400
    assert sim.calculate("family_tax_credit", 2027)[0] == 7921


def test_paid_children_do_not_split_family_credit_periods():
    sim = _family(
        {
            "own": _person(8),
            "first": _person(
                2,
                receiving_unsupported_childs_benefit=True,
                wff_child_last_day="2026-04-01",
            ),
            "next": _person(
                0,
                receiving_unsupported_childs_benefit=True,
                child_birth_date="2026-04-02",
            ),
        },
        {"a": _person(40, employment_income=90000, work_hours_per_week=40)},
    )
    assert sim.calculate("in_work_tax_credit", 2027)[0] == 3188.50
    assert sim.calculate("family_tax_credit", 2027)[0] == 0
    assert sim.calculate("best_start", 2027)[0] == 1731


def test_zero_payment_and_manual_exclusion():
    for manual, expected in [(False, 7921), (True, 0)]:
        sim = _family(
            {
                "n": _person(
                    14,
                    receiving_unsupported_childs_benefit=True,
                    investment_income=30000,
                    wff_care_payment_child=manual,
                )
            }
        )
        assert sim.calculate("unsupported_childs_benefit", 2027)[1] == 0
        assert sim.calculate("family_tax_credit", 2027)[0] == expected
    sim = _family({"n": _person(2, receiving_orphans_benefit=True)})
    assert sim.calculate("best_start", 2027)[0] == 4041


def test_zero_payment_exclusions_for_jobseeker_and_supplement():
    excluded = {
        "jobseeker_dependent_child_status": "NONE",
        "accommodation_supplement_excluded_children": 1,
    }
    for inputs, weekly, supplement in [({}, 521.52, 12220), (excluded, 372.55, 8580)]:
        adult = _person(
            40,
            receiving_jobseeker_support=True,
            accommodation_supplement_weekly_costs=900,
            accommodation_supplement_area=1,
            **inputs,
        )
        niece = _person(
            14,
            receiving_unsupported_childs_benefit=True,
            investment_income=30000,
            wff_care_payment_child=True,
        )
        sim = _family({"n": niece}, {"a": adult})
        assert sim.calculate("unsupported_childs_benefit", 2027)[1] == 0
        assert sim.calculate("jobseeker_support", 2027)[0] == pytest.approx(weekly * 52)
        assert (
            sim.calculate("accommodation_supplement_before_abatement", 2027)[0]
            == supplement
        )


def test_supplement_caps_jobseeker_and_winter_payment():
    adult = _person(
        40, accommodation_supplement_weekly_costs=900, accommodation_supplement_area=1
    )
    children = {"n": _person(14, receiving_unsupported_childs_benefit=True)}
    sim = _family(children, {"a": adult})
    assert sim.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(372.55)
    assert sim.calculate("accommodation_supplement_before_abatement", 2027)[0] == 8580
    adult["receiving_jobseeker_support"] = {"2027": True}
    sim = _family(children, {"a": adult})
    assert sim.calculate("jobseeker_support", 2027)[0] == pytest.approx(372.55 * 52)
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(700.04)
    children["own"] = _person(8)
    for age in (14, 18):
        children["n"] = _person(age, receiving_unsupported_childs_benefit=True)
        sim = _family(children, {"a": adult})
        assert sim.calculate("jobseeker_support", 2027)[0] == pytest.approx(521.52 * 52)
        assert (
            sim.calculate("accommodation_supplement_before_abatement", 2027)[0] == 12220
        )


def test_supplement_excludes_older_child_for_both_adults():
    adults = {
        k: _person(40, has_partner=True, receiving_jobseeker_support=True)
        for k in ("a", "b")
    }
    children = {
        "own": _person(8),
        "n": _person(16, receiving_unsupported_childs_benefit=True),
    }
    sim = _family(children, adults)
    assert list(sim.calculate("accommodation_supplement_excluded_children", 2027)) == [
        1,
        1,
        0,
        1,
    ]
    assert sim.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(821.73, abs=0.01)


def test_exclusion_override_is_run_wide_and_annual():
    count = "accommodation_supplement_excluded_children"
    child = _person(14, receiving_orphans_benefit=True)
    child["age"]["2028"] = 15
    child["receiving_orphans_benefit"]["2028"] = True
    sim = _family(
        {"n": child}, {"a": {"age": {"2027": 40, "2028": 41}, count: {"2027": 2}}}
    )
    assert list(sim.calculate(count, 2027)) == [2, 0]
    assert list(sim.calculate(count, 2028)) == [1, 1]
    unassisted = _family({"c": _person(8)}, {"a": _person(40, **{count: 1})})
    assert list(unassisted.calculate(count, 2028)) == [0, 0]


@pytest.mark.parametrize("reverse", [False, True])
def test_grant_stays_in_its_unit(reverse):
    people = {
        "a": _person(40, accommodation_supplement_cash_assets=10000),
        "c": _person(14, receiving_orphans_benefit=True),
        "b": _person(40),
        "d": _person(14),
    }
    if reverse:
        people = dict(reversed(people.items()))
    sim = _sim(
        {
            "people": people,
            "families": {
                a + "f": {"parents": [a], "children": [c]} for a, c in ("ac", "bd")
            },
            "benefit_units": {
                a + "u": {"adults": [a], "children": [c]} for a, c in ("ac", "bd")
            },
            "households": {a + "h": {"members": [a, c]} for a, c in ("ac", "bd")},
        }
    )
    assert list(sim.calculate("family_tax_credit", 2027)) == [0, 7921]
    excluded = sim.calculate("accommodation_supplement_excluded_children", 2027)
    assert dict(zip(people, excluded)) == {"a": 1, "c": 1, "b": 0, "d": 0}
    assert sim.calculate("accommodation_supplement_meets_cash_assets_test", 2027)[
        list(people).index("a")
    ]
