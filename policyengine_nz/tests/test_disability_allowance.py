"""Tests for Disability Allowance and Child Disability Allowance (SSA 2018 ss 78-88)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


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
    # 1. Exact strict-`<` equality across all 5 categories (both weekly override
    #    and equivalent annual earnings = limit * 52) must return $0.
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
                # Linked partners in separate households keep the main-benefit waiver,
                # even if one partner carries is_sole_parent=True.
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
    assert da_child[5] == pytest.approx(50.0 * 52.0, abs=0.02)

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
