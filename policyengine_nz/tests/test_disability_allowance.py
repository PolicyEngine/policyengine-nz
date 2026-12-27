"""Tests for Disability Allowance and Child Disability Allowance (SSA 2018 ss 78-88)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem

HOURS = "work_hours_per_week"


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_disability_allowance_income_limits_strict_cutoff_and_cap():
    # Verify all 5 Schedule 5 Part 3 weekly income limits (effective 1 April 2026):
    # - Single 16-17 no children: $696.60
    # - Single 18+ no children:   $870.00
    # - Partnered (combined):     $1,295.11
    # - Sole parent 1 child:      $971.51
    # - Sole parent 2+ children:  $1,023.59
    # Strict `<` test: at exact limit -> $0; $0.01 below limit -> min(unmet, $82.85) * 52.
    sim = _sim(
        {
            "people": {
                "young_ok": {
                    "age": {"2027": 17},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 696.59},
                },
                "young_at_limit": {
                    "age": {"2027": 17},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 696.60},
                },
                "adult_ok": {
                    "age": {"2027": 35},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 869.99},
                },
                "sp1_ok": {
                    "age": {"2027": 32},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 1},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 90.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 971.50},
                },
                "sp2_ok": {
                    "age": {"2027": 32},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 2},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 90.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 1023.58},
                },
            },
            "households": {
                "h1": {"members": ["young_ok"]},
                "h2": {"members": ["young_at_limit"]},
                "h3": {"members": ["adult_ok"]},
                "h4": {"members": ["sp1_ok"]},
                "h5": {"members": ["sp2_ok"]},
            },
            "benefit_units": {
                "b1": {"adults": ["young_ok"]},
                "b2": {"adults": ["young_at_limit"]},
                "b3": {"adults": ["adult_ok"]},
                "b4": {"adults": ["sp1_ok"]},
                "b5": {"adults": ["sp2_ok"]},
            },
        }
    )
    da = sim.calculate("disability_allowance", 2027)
    assert list(da) == pytest.approx(
        [82.85 * 52.0, 0.0, 50.0 * 52.0, 82.85 * 52.0, 82.85 * 52.0], abs=0.02
    )
    # Non-taxable under ITA 2007 s CW 33 (taxable_income remains $0).
    assert list(sim.calculate("taxable_income", 2027)) == pytest.approx([0.0] * 5)


def test_disability_allowance_main_benefit_exemption_deductions_partner_and_validation():
    # 1. Partnered Jobseeker recipient is exempt from income test (s 85(2)(c)(i))
    #    even with high income; linked partner also inherits exemption.
    # 2. Insurance reduction (Sch 3 cl 19), other assistance (s 85(2)(d)), and
    #    s 87 reduction subtract cleanly: max(0, min(max(0, 120-20)-10, 82.85) - 15) = $67.85/wk.
    # 3. Section 86 exclusion zeroes payment.
    sim = _sim(
        {
            "people": {
                "js_a": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 120.0},
                    "disability_allowance_weekly_insurance_reduction": {"2027": 20.0},
                    "disability_allowance_weekly_other_assistance": {"2027": 10.0},
                    "disability_allowance_section_87_weekly_reduction": {"2027": 15.0},
                },
                "partner_b": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 40.0},
                },
                "excluded_s86": {
                    "age": {"2027": 50},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 80.0},
                    "disability_allowance_expenses_excluded_s86": {"2027": True},
                },
                "couple_over_1": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 35_000.0},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 60.0},
                },
                "couple_over_2": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 35_000.0},
                },
            },
            "households": {
                "h1": {"members": ["js_a", "partner_b"]},
                "h2": {"members": ["excluded_s86"]},
                "h3": {"members": ["couple_over_1", "couple_over_2"]},
            },
            "benefit_units": {
                "b1": {"adults": ["js_a", "partner_b"]},
                "b2": {"adults": ["excluded_s86"]},
                "b3": {"adults": ["couple_over_1", "couple_over_2"]},
            },
        }
    )
    da = sim.calculate("disability_allowance", 2027)
    # couple_over combined weekly = 70,000 / 52 = $1,346.15 > $1,295.11 -> $0.
    assert list(da) == pytest.approx(
        [67.85 * 52.0, 40.0 * 52.0, 0.0, 0.0, 0.0], abs=0.02
    )

    # Unlinked partnered applicant without main benefit or explicit income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="disability_allowance_weekly_assessable_income"
    ):
        sim_unlinked.calculate("disability_allowance", 2027)

    # Non-finite income (+inf and -inf) returns $0 rather than passing the income test.
    sim_inf = _sim(
        {
            "people": {
                "p_pos": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": np.inf},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
                "p_neg": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": -np.inf},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
            }
        }
    )
    assert list(sim_inf.calculate("disability_allowance", 2027)) == [0.0, 0.0]


def test_disability_allowance_dependent_child_exact_cutoffs_partner_links_and_vp():
    # Equality pays zero. Weekly cases cover age 17, both sole-parent limits and
    # couples. Annual earnings cover age 17, other singles and both sole-parent limits.
    sim_eq = _sim(
        {
            "people": {
                "young_wk": {
                    "age": {"2027": 17},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 696.60},
                },
                "young_ann": {
                    "age": {"2027": 17},
                    "is_financially_independent": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "employment_income": {"2027": 696.60 * 52.0},
                },
                "adult_ann": {
                    "age": {"2027": 35},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "employment_income": {"2027": 870.00 * 52.0},
                },
                "sp1_wk": {
                    "age": {"2027": 35},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 1},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 971.51},
                },
                "sp1_ann": {
                    "age": {"2027": 35},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 1},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "employment_income": {"2027": 971.51 * 52.0},
                },
                "sp2_wk": {
                    "age": {"2027": 35},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 2},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 1023.59},
                },
                "sp2_ann": {
                    "age": {"2027": 35},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_dependent_children": {"2027": 2},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "employment_income": {"2027": 1023.59 * 52.0},
                },
                "partnered_wk": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 1295.11},
                },
            }
        }
    )
    assert list(sim_eq.calculate("disability_allowance", 2027)) == [0.0] * 8

    # 2. Dependent child is income-tested against parent/guardian (high-earning
    #    parent fails; main-benefit parent exempts child with own separate cap).
    sim_child = _sim(
        {
            "people": {
                "rich_parent": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 80_000.0},
                },
                "rich_child": {
                    "age": {"2027": 12},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                },
                "ben_parent": {
                    "age": {"2027": 38},
                    "receiving_sole_parent_support": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 90.0},
                },
                "ben_child": {
                    "age": {"2027": 10},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                },
                # Separate households prevent sep_b from sharing sep_a’s waiver.
                "sep_a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "disability_allowance_receiving_main_benefit": {"2027": True},
                },
                "sep_b": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 90_000.0},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
            },
            "benefit_units": {
                "b_rich": {"adults": ["rich_parent"], "children": ["rich_child"]},
                "b_ben": {"adults": ["ben_parent"], "children": ["ben_child"]},
                "b_sep": {"adults": ["sep_a", "sep_b"]},
            },
            "households": {
                "h_rich": {"members": ["rich_parent", "rich_child"]},
                "h_ben": {"members": ["ben_parent", "ben_child"]},
                "h_sep_a": {"members": ["sep_a"]},
                "h_sep_b": {"members": ["sep_b"]},
            },
        }
    )
    da_child = sim_child.calculate("disability_allowance", 2027)
    assert da_child[1] == 0.0
    assert da_child[2] == pytest.approx(82.85 * 52.0, abs=0.02)
    assert da_child[3] == pytest.approx(82.85 * 52.0, abs=0.02)
    assert da_child[5] == 0.0

    # 3. Unrelated adults without explicit benefit_units must NOT share waiver;
    #    expired 2027 costs in 2028 must NOT raise missing-income error.
    sim_unrelated = _sim(
        {
            "people": {
                "main_ben": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_receiving_main_benefit": {"2027": True},
                },
                "over_limit": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 1500.0},
                },
            }
        }
    )
    assert sim_unrelated.calculate("disability_allowance", 2027)[1] == 0.0
    assert list(sim_unrelated.calculate("disability_allowance", 2028)) == [0.0, 0.0]

    # 4. Veteran's Pension recipient without explicit weekly income raises ValueError.
    sim_vp = _sim(
        {
            "people": {
                "vp": {
                    "age": {"2027": 70},
                    "receiving_veterans_pension": {"2027": True},
                    "employment_income": {"2027": 44_000.0},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 100.0},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="disability_allowance_weekly_assessable_income"
    ):
        sim_vp.calculate("disability_allowance", 2027)

    # 5. Period-specific CDA receipt flag is independent of unrelated people's input years.
    sim_cda_iso = _sim(
        {
            "people": {
                "cg1": {
                    "age": {"2027": 35},
                    "receiving_child_disability_allowance": {"2027": True},
                },
            }
        }
    )
    sim_cda_two = _sim(
        {
            "people": {
                "cg1": {
                    "age": {"2027": 35},
                    "receiving_child_disability_allowance": {"2027": True},
                },
                "cg2": {
                    "age": {"2028": 35},
                    "receiving_child_disability_allowance": {"2028": True},
                },
            }
        }
    )
    assert sim_cda_iso.calculate("child_disability_allowance", 2028)[0] == 0.0
    assert sim_cda_two.calculate("child_disability_allowance", 2028)[0] == 0.0
    assert sim_cda_two.calculate("child_disability_allowance", 2028)[
        1
    ] == pytest.approx(62.43 * 52.0, abs=0.02)


def test_child_disability_allowance_single_multi_child_and_s83_exclusion():
    sim = _sim(
        {
            "people": {
                "one_child": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 250_000.0},
                    "receiving_child_disability_allowance": {"2027": True},
                },
                "two_children": {
                    "age": {"2027": 35},
                    "child_disability_allowance_qualifying_children": {"2027": 2},
                },
                "excluded": {
                    "age": {"2027": 35},
                    "receiving_child_disability_allowance": {"2027": True},
                    "child_disability_allowance_excluded_s83": {"2027": True},
                },
            }
        }
    )
    cda = sim.calculate("child_disability_allowance", 2027)
    assert list(cda) == pytest.approx([62.43 * 52.0, 2.0 * 62.43 * 52.0, 0.0], abs=0.02)
    # Pre-2026 period returns 0.
    assert sim.calculate("child_disability_allowance", 2025)[0] == 0.0
    assert sim.calculate("disability_allowance", 2025)[0] == 0.0


def test_disability_allowance_sol_r2_regressions():
    # 1. Linked dependent child inherits parent's weekly income override (both
    #    over-limit rejection AND unlinked partnered parent's valid override).
    sim_parent_ov = _sim(
        {
            "people": {
                "parent_over": {
                    "age": {"2027": 40},
                    "disability_allowance_weekly_assessable_income": {"2027": 1_500.0},
                },
                "child_over": {
                    "age": {"2027": 12},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
                "unlinked_p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_weekly_assessable_income": {"2027": 900.0},
                },
                "unlinked_child": {
                    "age": {"2027": 10},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["parent_over"], "children": ["child_over"]},
                "b2": {"adults": ["unlinked_p"], "children": ["unlinked_child"]},
            },
            "households": {
                "h1": {"members": ["parent_over", "child_over"]},
                "h2": {"members": ["unlinked_p", "unlinked_child"]},
            },
        }
    )
    da_ov = sim_parent_ov.calculate("disability_allowance", 2027)
    assert da_ov[1] == 0.0
    assert da_ov[3] == pytest.approx(50.0 * 52.0, abs=0.02)

    # 2. Financially independent 17-year-old does NOT inherit parent's main-benefit
    #    waiver; dependent 18-year-old in education counts toward parent's limit.
    sim_dep = _sim(
        {
            "people": {
                "ben_p": {
                    "age": {"2027": 40},
                    "disability_allowance_receiving_main_benefit": {"2027": True},
                },
                "indep_17": {
                    "age": {"2027": 17},
                    "is_financially_independent": {"2027": True},
                    "employment_income": {"2027": 50_000.0},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
                "sp_with_18": {
                    "age": {"2027": 45},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                    "disability_allowance_weekly_assessable_income": {"2027": 950.0},
                },
                "dep_18": {
                    "age": {"2027": 18},
                    "disability_allowance_dependent_18_year_old": {"2027": True},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["ben_p"], "children": ["indep_17"]},
                "b2": {"adults": ["sp_with_18"], "children": ["dep_18"]},
            },
            "households": {
                "h1": {"members": ["ben_p", "indep_17"]},
                "h2": {"members": ["sp_with_18", "dep_18"]},
            },
        }
    )
    da_dep = sim_dep.calculate("disability_allowance", 2027)
    assert da_dep[1] == 0.0
    assert da_dep[2] == pytest.approx(50.0 * 52.0, abs=0.02)

    # 3. Exact Decimal multi-source income sum ($24,308.31 + $20,865.42 + $66.27 = $45,240.00)
    #    equals the $870*52 single cutoff -> $0; fully covered costs ($10.01 - $8.02 - $1.99 = $0)
    #    for an unlinked partnered claimant return $0 without raising.
    sim_dec = _sim(
        {
            "people": {
                "exact_sum": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 24_308.31},
                    "self_employment_income": {"2027": 20_865.42},
                    "investment_income": {"2027": 66.27},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 50.0},
                },
                "fully_covered": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2027": 10.01},
                    "disability_allowance_weekly_insurance_reduction": {"2027": 8.02},
                    "disability_allowance_weekly_other_assistance": {"2027": 1.99},
                },
            }
        }
    )
    assert list(sim_dec.calculate("disability_allowance", 2027)) == [0.0, 0.0]

    # 4. Period-specific medical eligibility is independent of
    #    unrelated people's input years.
    sim_iso = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 40, "2028": 41},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2028": 50.0},
                }
            }
        }
    )
    sim_pair = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 40, "2028": 41},
                    "disability_allowance_eligible_disability": {"2027": True},
                    "disability_allowance_weekly_expenses": {"2028": 50.0},
                },
                "p2": {
                    "age": {"2028": 40},
                    "disability_allowance_eligible_disability": {"2028": True},
                    "disability_allowance_weekly_expenses": {"2028": 50.0},
                },
            }
        }
    )
    assert sim_iso.calculate("disability_allowance", 2028)[0] == 0.0
    assert sim_pair.calculate("disability_allowance", 2028)[0] == 0.0
    assert sim_pair.calculate("disability_allowance", 2028)[1] == pytest.approx(
        50.0 * 52.0, abs=0.02
    )


def _claim(age, costs=50, **inputs):
    return {
        "age": {"2027": age},
        "disability_allowance_eligible_disability": {"2027": True},
        "disability_allowance_weekly_expenses": {"2027": costs},
        **{key: {"2027": value} for key, value in inputs.items()},
    }


@pytest.mark.parametrize("case", ["implicit", "adult", "teen", "continuing", "unset"])
def test_unlinked_child(case):
    child = _claim(10, 100)
    situation = {
        "people": {"child": child, "parent": {"employment_income": {"2027": 80000}}}
    }
    if case == "adult":
        situation["benefit_units"] = {
            "a": {"adults": ["child"]},
            "b": {"adults": ["parent"]},
        }
    elif case == "teen":
        situation["people"]["child"] = _claim(17)
    elif case == "continuing":
        child.update(
            age={"2027": 18}, disability_allowance_dependent_18_year_old={"2027": True}
        )
    elif case == "unset":
        del child["age"]
    with pytest.raises(
        ValueError,
        match="benefit_units.*is_financially_independent.*weekly_assessable_income",
    ):
        _sim(situation).calculate("disability_allowance", 2027)


def test_unlinked_exceptions():
    sim = _sim(
        {
            "people": {
                "own": _claim(10, 100, disability_allowance_weekly_assessable_income=0),
                "teen": _claim(17, is_financially_independent=True),
                "waived": _claim(17, disability_allowance_receiving_main_benefit=True),
                "inactive": _claim(10, 0),
            }
        }
    )
    assert list(sim.calculate("disability_allowance", 2027)) == pytest.approx(
        [4308.20, 2600, 2600, 0]
    )


def test_partnered_17_year_old_needs_no_parent():
    sim = _sim(
        {
            "people": {
                "young": _claim(17, has_partner=True),
                "partner": {"age": {"2027": 19}, "has_partner": {"2027": True}},
            },
            "benefit_units": {"u": {"adults": ["young", "partner"]}},
        }
    )
    assert sim.calculate("disability_allowance", 2027)[0] == pytest.approx(2600)


@pytest.mark.parametrize(
    "age,benefit,continuing,child_payment,limit,parent_payment",
    [
        # Schedule 2: a recipient of 16 or over is financially independent.
        (17, True, False, 2600, 870, 0),
        (16, True, False, 2600, 870, 0),
        (18, True, True, 2600, 870, 0),
        # Under 16 the recipient stays a dependent child, but s 85(2)(c)(i) holds.
        (15, True, False, 2600, 971.51, 4308.20),
        (17, False, False, 0, 971.51, 4308.20),
    ],
)
def test_child_with_own_main_benefit(
    age, benefit, continuing, child_payment, limit, parent_payment
):
    def family(parent):
        return _sim(
            {
                "people": {
                    "parent": parent,
                    "child": _claim(
                        age,
                        disability_allowance_receiving_main_benefit=benefit,
                        disability_allowance_dependent_18_year_old=continuing,
                    ),
                },
                "benefit_units": {"u": {"adults": ["parent"], "children": ["child"]}},
            }
        )

    sim = family({"age": {"2027": 40}, "employment_income": {"2027": 80000}})
    assert sim.calculate("disability_allowance", 2027)[1] == pytest.approx(
        child_payment
    )
    sim = family(_claim(40, 100, disability_allowance_weekly_assessable_income=900))
    assert sim.calculate("disability_allowance_weekly_income_limit", 2027)[
        0
    ] == pytest.approx(limit)
    assert sim.calculate("disability_allowance", 2027)[0] == pytest.approx(
        parent_payment
    )


@pytest.mark.parametrize(
    "hours,income,expected",
    [(29, 60000, 2600), (30, 60000, 0), (30, 40000, 2600)],
)
def test_full_time_work_ends_jobseeker_waiver(hours, income, expected):
    sim = _sim(
        {
            "people": {
                "a": _claim(
                    40,
                    employment_income=income,
                    receiving_jobseeker_support=True,
                    jobseeker_weekly_work_hours=hours,
                )
            }
        }
    )
    assert sim.calculate("disability_allowance", 2027)[0] == expected


@pytest.mark.parametrize(
    "age,hours,limit", [(17, 29, 870), (17, 30, 870), (15, 30, 971.51)]
)
def test_child_whose_jobseeker_grant_full_time_work_ended(age, hours, limit):
    # Full-time work also makes a person of 16 or over financially independent.
    child = _claim(
        age, 0, receiving_jobseeker_support=True, jobseeker_weekly_work_hours=hours
    )
    sim = _sim(
        {
            "people": {"parent": {"age": {"2027": 40}}, "child": child},
            "benefit_units": {"u": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    assert sim.calculate("disability_allowance_weekly_income_limit", 2027)[
        0
    ] == pytest.approx(limit)


@pytest.mark.parametrize("waived", [False, True])
def test_linked_child_entry(waived):
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 80000},
                    "disability_allowance_receiving_main_benefit": {"2027": waived},
                },
                "child": _claim(
                    12, 100, disability_allowance_weekly_assessable_income=0
                ),
            },
            "benefit_units": {"u": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    if waived:
        assert sim.calculate("disability_allowance", 2027)[1] == pytest.approx(4308.20)
    else:
        with pytest.raises(ValueError, match="parent"):
            sim.calculate("disability_allowance", 2027)


@pytest.mark.parametrize(
    "income,weekly,expected", [(45000, 865.38, 0), (40000, 769.23, 2600)]
)
def test_super_partner(income, weekly, expected):
    sim = _sim(
        {
            "people": {
                "worker": _claim(
                    60, 0, has_partner=True, receiving_jobseeker_support=True
                ),
                "retired": _claim(
                    67,
                    has_partner=True,
                    receiving_nz_super=True,
                    investment_income=income,
                ),
            },
            "benefit_units": {
                "u": {
                    "adults": ["worker", "retired"],
                    "jobseeker_weekly_assessable_income": {"2027": weekly},
                }
            },
        }
    )
    js = sim.calculate("jobseeker_support", 2027)[0]
    assert js > 0
    if income == 45000:
        assert js == pytest.approx(3651.44)
    assert sim.calculate("nz_superannuation", 2027)[1] == pytest.approx(25591.28)
    assert sim.calculate("disability_allowance", 2027)[1] == expected


@pytest.mark.parametrize("vp,own", [(False, False), (True, False), (True, True)])
def test_partner_waiver(vp, own):
    sim = _sim(
        {
            "people": {
                "a": _claim(
                    40,
                    0,
                    has_partner=True,
                    disability_allowance_receiving_main_benefit=True,
                ),
                "b": _claim(
                    40,
                    has_partner=True,
                    employment_income=70000,
                    receiving_veterans_pension=vp,
                    disability_allowance_receiving_main_benefit=own,
                ),
            },
            "benefit_units": {"u": {"adults": ["a", "b"]}},
        }
    )
    if vp and not own:
        with pytest.raises(ValueError, match="Veteran"):
            sim.calculate("disability_allowance", 2027)
    else:
        assert sim.calculate("disability_allowance", 2027)[1] == 2600


@pytest.mark.parametrize(
    "case,mother,father,expected",
    [
        ("apart", 52000, 0, 0),
        ("cent", 50518.51, 0, 4308.20),
        ("combined", 44200, 16000, 0),
        ("single", 44200, 16000, 4308.20),
        ("together", 52000, 0, 4308.20),
        ("waiver", 52000, 0, 0),
        ("override", 52000, 0, 0),
        ("parent_entry", 52000, 0, 4308.20),
    ],
)
def test_married_parent(case, mother, father, expected):
    linked = case != "single"
    people = {
        "m": _claim(
            40, 82.85, employment_income=mother, has_partner=linked, is_sole_parent=True
        ),
        "f": _claim(
            42,
            0,
            employment_income=father,
            has_partner=linked,
            disability_allowance_receiving_main_benefit=case == "waiver",
        ),
        "c": _claim(10, 100),
        "other": _claim(35, disability_allowance_receiving_main_benefit=True),
    }
    if case == "override":
        people["f"]["disability_allowance_weekly_assessable_income"] = {"2027": 0}
    if case == "parent_entry":
        people["m"]["disability_allowance_weekly_assessable_income"] = {"2027": 900}
        people["f"]["disability_allowance_weekly_assessable_income"] = {"2027": 1500}
    units = {
        "family": {"adults": ["f", "m"] if linked else ["m"], "children": ["c"]},
        "other": {"adults": ["other"]},
    }
    if not linked:
        units["father"] = {"adults": ["f"]}
    homes = {"home": {"members": ["m", "c"]}, "other": {"members": ["other"]}}
    if case == "together":
        homes["home"]["members"].append("f")
    else:
        homes["father"] = {"members": ["f"]}
    for members in (people, dict(reversed(people.items()))):
        sim = _sim({"people": members, "households": homes, "benefit_units": units})
        payments = dict(zip(members, sim.calculate("disability_allowance", 2027)))
        assert payments == pytest.approx(
            {"m": expected, "c": expected, "f": 0, "other": 2600}
        )
        limits = dict(
            zip(
                members, sim.calculate("disability_allowance_weekly_income_limit", 2027)
            )
        )
        for member in ("m", "c"):
            assert limits[member] == pytest.approx(
                1295.11 if case == "together" else 971.51
            )


@pytest.mark.parametrize(
    "case,limit,payment",
    [
        ("default", 971.51, 2600),
        ("other", 0, 0),
        ("waived", 0, 2600),
        ("sole", 971.51, 2600),
        ("partner", 1295.11, 2600),
        ("none", 870, 0),
        ("previous", 971.51, 2600),
        ("niece", 1023.59, 4308.20),
        ("s363", 971.51, 0),
    ],
)
def test_caregiver_limit(case, limit, payment):
    two = case in ("niece", "s363")
    adult = _claim(
        40,
        100 if two else 50,
        disability_allowance_weekly_assessable_income=1000 if two else 900,
        is_sole_parent=two or case == "sole",
        has_partner=case == "partner",
        disability_allowance_receiving_main_benefit=case == "waived",
    )
    if not two and case != "default":
        adult["disability_allowance_not_principal_caregiver"] = {
            "2026" if case == "previous" else "2027": True
        }
    if case == "s363":
        adult["disability_allowance_dependent_children"] = {"2027": 1}
    children = [] if case == "none" else ["child", "niece"] if two else ["child"]
    sim = _sim(
        {
            "people": {"adult": adult, **{c: {"age": {"2027": 8}} for c in children}},
            "benefit_units": {"u": {"adults": ["adult"], "children": children}},
        }
    )
    assert sim.calculate("disability_allowance_weekly_income_limit", 2027)[
        0
    ] == pytest.approx(limit)
    assert sim.calculate("disability_allowance", 2027)[0] == pytest.approx(payment)


@pytest.mark.parametrize("count,flag", [(2, True), (1, False)])
def test_net_child_count(count, flag):
    sim = _sim(
        {
            "people": {
                "adult": {
                    "child_disability_allowance_qualifying_children": {"2027": count},
                    "child_disability_allowance_excluded_s83": {"2027": flag},
                }
            }
        }
    )
    if flag:
        with pytest.raises(ValueError, match="excluded_s83"):
            sim.calculate("child_disability_allowance", 2027)
    else:
        assert sim.calculate("child_disability_allowance", 2027)[0] == pytest.approx(
            3246.36
        )


def test_insurance_and_total_income():
    sim = _sim(
        {
            "people": {
                "insured": _claim(
                    35, 80, disability_allowance_weekly_insurance_reduction=10
                ),
                "earned": _claim(35, employment_income=44000),
                "total": _claim(
                    35,
                    employment_income=44000,
                    disability_allowance_weekly_assessable_income=46000 / 52,
                ),
            }
        }
    )
    assert list(sim.calculate("disability_allowance", 2027)) == pytest.approx(
        [3640, 2600, 0]
    )


@pytest.mark.parametrize(
    "teen,income,limit,parent,own",
    [
        # Section 85(2)(c)(i): the Youth Payment is a main benefit. The parent has
        # no dependent child, and 1,000 a week is over 870.
        ({"age": 17, "receiving_youth_payment": True}, 52000, 870, 0, 2600),
        # 14 weeks are less than half of the days at 17, so still a child.
        (
            {
                "age": 17,
                "receiving_youth_payment": True,
                "youth_payment_weeks_payable": 14,
            },
            46800,
            971.51,
            2600,
            2600,
        ),
        # Over 971.51 the parent gets nothing, and the payment still waives the
        # child's own test.
        (
            {
                "age": 17,
                "receiving_youth_payment": True,
                "youth_payment_weeks_payable": 14,
            },
            52000,
            971.51,
            0,
            2600,
        ),
        # Income stops the payment, so the parent's 1,000 a week counts.
        (
            {"age": 17, "receiving_youth_payment": True, "employment_income": 17500},
            52000,
            971.51,
            0,
            0,
        ),
        # The mark ends a child's place at 16 only.
        ({"age": 16, "is_financially_independent": True}, 46800, 870, 0, 2600),
        ({"age": 15, "is_financially_independent": True}, 46800, 971.51, 2600, 2600),
        # So does work of 30 hours a week, with no grant of any benefit. The
        # teenager's 720 a week is over 696.60, and the parent's 900 over 870. At 29
        # hours the parent's 800 counts for both.
        ({"age": 17, "employment_income": 37440, HOURS: 30}, 46800, 870, 0, 0),
        ({"age": 17, "employment_income": 37440, HOURS: 29}, 41600, 971.51, 2600, 2600),
        ({"age": 15, HOURS: 30}, 46800, 971.51, 2600, 2600),
    ],
)
def test_a_teenagers_own_benefit_or_work(teen, income, limit, parent, own):
    sim = _sim(
        {
            "people": {
                "parent": _claim(45, employment_income=income),
                "teen": _claim(**teen),
            },
            "benefit_units": {"u": {"adults": ["parent"], "children": ["teen"]}},
        }
    )
    limits = sim.calculate("disability_allowance_weekly_income_limit", 2027)
    assert limits[0] == pytest.approx(limit)
    assert sim.calculate("disability_allowance", 2027) == pytest.approx([parent, own])


@pytest.mark.parametrize("hours,limits", [(30, [870, 870]), (29, [971.51, 971.51])])
def test_an_18_year_old_in_education_who_works(hours, limits):
    # 720 and 800 a week are under every limit here.
    dependent = {"disability_allowance_dependent_18_year_old": True, HOURS: hours}
    people = {
        "parent": _claim(45, employment_income=41600),
        "teen": _claim(18, employment_income=37440, **dependent),
    }
    units = {"u": {"adults": ["parent"], "children": ["teen"]}}
    sim = _sim({"people": people, "benefit_units": units})
    results = sim.calculate("disability_allowance_weekly_income_limit", 2027)
    assert results == pytest.approx(limits)
    assert sim.calculate("disability_allowance", 2027).tolist() == [2600, 2600]


def _pair(**teenager):
    """A worker of 20 with 1,350 a week, over the couple's 1,295.11, and a partner of 17."""
    return {
        "worker": _claim(20, employment_income=70200),
        "teen": _claim(17, 0, has_partner=True, **teenager),
    }


def test_a_youth_couple_that_only_the_teenager_reports():
    # The other benefits take a couple with a youth grant from either partner.
    grant = {
        "receiving_youth_payment": True,
        "youth_payment_weeks_payable": 4,
        "youth_payment_weekly_income_excluding_child_support": 0,
    }
    for given, limit, expected in ((grant, 1295.11, 2600), ({}, 870, 0)):
        units = {"u": {"adults": ["worker", "teen"]}}
        homes = {"h": {"members": ["worker", "teen"]}}
        sim = _sim(
            {"people": _pair(**given), "benefit_units": units, "households": homes}
        )
        limits = sim.calculate("disability_allowance_weekly_income_limit", 2027)
        assert limits[0] == pytest.approx(limit)
        assert sim.calculate("disability_allowance", 2027)[0] == expected


def test_a_child_count_holds_for_its_own_year_whoever_else_enters_one():
    # 900 a week is over 870. A count of 2027 would give 971.51 in 2028.
    count = "disability_allowance_dependent_children"
    claim = {
        "disability_allowance_eligible_disability": True,
        "disability_allowance_weekly_expenses": 100,
        "disability_allowance_weekly_assessable_income": 900,
    }
    a = {"age": {"2028": 35}, count: {"2027": 1}}
    a |= {name: {"2028": value} for name, value in claim.items()}
    b = {"age": {"2028": 35}, count: {"2028": 1}}
    for people in ({"a": a}, {"a": a, "b": b}):
        assert _sim({"people": people}).calculate("disability_allowance", 2028)[0] == 0


@pytest.mark.parametrize("entered", [0, 1000])
@pytest.mark.parametrize(
    "name,claim,paid",
    [
        ("disability_allowance", _claim(35), 2600),
        (
            "child_disability_allowance",
            {"age": {"2027": 35}, "receiving_child_disability_allowance": {"2027": 1}},
            3246.36,
        ),
    ],
)
def test_an_allowance_entered_for_one_person(name, claim, paid, entered):
    people = {"a": {**claim, name: {"2027": entered}}, "b": claim, "c": _claim(35, 0)}
    results = _sim({"people": people}).calculate(name, 2027)
    assert results == pytest.approx([entered, paid, 0])
    # The person's own costs, count and place in a family aren't checked.
    count = {"child_disability_allowance_qualifying_children": {"2027": 1}}
    excluded = {"child_disability_allowance_excluded_s83": {"2027": True}}
    unlinked_child = {**_claim(8), **count, **excluded}
    negative = {
        **_claim(35, -1),
        "child_disability_allowance_qualifying_children": {"2027": -1},
    }
    sim = _sim({"people": {"a": {**negative, name: {"2027": entered}}, "b": claim}})
    assert sim.calculate(name, 2027) == pytest.approx([entered, paid])
    for given in (unlinked_child, {**unlinked_child, name: {"2027": entered}}):
        sim = _sim({"people": {"a": given, "b": claim}})
        if name not in given:
            with pytest.raises(ValueError):
                sim.calculate(name, 2027)
    results = sim.calculate(name, 2027)
    assert results == pytest.approx([entered, paid])


def test_a_young_parent_payment_waives_the_income_test():
    young = {"disability_allowance_weekly_assessable_income": 2000}
    sim = _sim(
        {
            "people": {
                "with": _claim(19, receiving_young_parent_payment=True, **young),
                "baby": _claim(1, 0),
                "without": _claim(19, **young),
            },
            "benefit_units": {
                "u": {"adults": ["with"], "children": ["baby"]},
                "v": {"adults": ["without"]},
            },
        }
    )
    assert sim.calculate("disability_allowance", 2027).tolist() == [2600, 0, 0]
