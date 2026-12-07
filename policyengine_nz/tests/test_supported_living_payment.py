"""Tests for Supported Living Payment (SSA 2018 ss 34-42, Sch 4 Pt 3)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation):
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_slp_single_rates_and_age_thresholds_2026_04_01():
    # Pre-2026-04-01 returns 0; 2027 (2026-27) pays SL 2026/36 cl 5 rates.
    sim_pre = _sim(
        {
            "people": {
                "p": {
                    "age": {"2026": 30},
                    "receiving_supported_living_payment": {"2026": True},
                }
            }
        }
    )
    assert sim_pre.calculate("supported_living_payment", 2026)[0] == pytest.approx(0.0)

    sim = _sim(
        {
            "people": {
                "too_young_15": {
                    "age": {"2027": 15},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "single_17": {
                    "age": {"2027": 17},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "single_30": {
                    "age": {"2027": 30},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "sole_parent": {
                    "age": {"2027": 30},
                    "is_sole_parent": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "carer_17_ineligible": {
                    "age": {"2027": 17},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                },
                "carer_19_with_child_ineligible": {
                    "age": {"2027": 19},
                    "is_sole_parent": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                },
                "carer_20_with_child": {
                    "age": {"2027": 20},
                    "is_sole_parent": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                },
            },
            "benefit_units": {
                f"bu{i}": {"adults": [k]}
                for i, k in enumerate(
                    [
                        "too_young_15",
                        "single_17",
                        "single_30",
                        "sole_parent",
                        "carer_17_ineligible",
                        "carer_19_with_child_ineligible",
                        "carer_20_with_child",
                    ]
                )
            },
        }
    )
    slp = sim.calculate("supported_living_payment", 2027)
    assert slp[0] == pytest.approx(0.0)
    assert slp[1] == pytest.approx(355.87 * 52.0, abs=0.01)
    assert slp[2] == pytest.approx(424.60 * 52.0, abs=0.01)
    assert slp[3] == pytest.approx(581.96 * 52.0, abs=0.01)
    assert slp[4] == pytest.approx(0.0)
    assert slp[5] == pytest.approx(0.0)
    assert slp[6] == pytest.approx(581.96 * 52.0, abs=0.01)


def test_slp_partnered_clauses_income_tests_disregards_and_residential_care():
    sim = _sim(
        {
            "people": {
                # 1. Clause 1(g)(i) restricted/blind, partner no own benefit: $721.44 split 50/50 ($360.72 each)
                "rb_g1": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "p_g1": {"age": {"2027": 40}, "has_partner": {"2027": True}},
                # 2. Clause 1(h)(ii) caring, partner no own benefit, with child: $392.94 wholly to carer
                "carer_h2": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                    "supported_living_payment_has_dependent_child": {"2027": True},
                },
                "p_h2": {"age": {"2027": 40}, "has_partner": {"2027": True}},
                # 3. Clause 1(d)(ii) both on main benefits (SLP + JS) with child, Income Test 2 on $300/wk:
                #    $300/wk - $20 disregard = $280 -> Test 2 = ($250-$160)*0.15 + ($280-$250)*0.35 = $13.50 + $10.50 = $24.00
                #    Net weekly = $378.47 - $24.00 = $354.47
                "slp_d2": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "employment_income": {"2027": 300 * 52},
                },
                "js_d2": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child_d2": {"age": {"2027": 8}},
                # 4. Clause 1(e)(ii) partner on NZ Super with child: $392.94/wk
                "slp_e2": {
                    "age": {"2027": 62},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_has_dependent_child": {"2027": True},
                },
                "super_e2": {
                    "age": {"2027": 67},
                    "has_partner": {"2027": True},
                    "receiving_nz_super": {"2027": True},
                },
                # 5. Clause 5 residential care halving (partnered cl 1(g)(i) with $200/wk non-earned income):
                #    Gross = $721.44 / 2 = $360.72; Test 1 on $200 = $40 * 0.30 = $12 -> halved = $6.00 -> net = $354.72
                "res_care": {
                    "age": {"2027": 55},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_partner_in_residential_care": {
                        "2027": True
                    },
                    "investment_income": {"2027": 200 * 52},
                },
                "res_partner": {"age": {"2027": 56}, "has_partner": {"2027": True}},
            },
            "benefit_units": {
                "bu1": {"adults": ["rb_g1", "p_g1"]},
                "bu2": {"adults": ["carer_h2", "p_h2"]},
                "bu3": {"adults": ["slp_d2", "js_d2"], "children": ["child_d2"]},
                "bu4": {"adults": ["slp_e2", "super_e2"]},
                "bu5": {"adults": ["res_care", "res_partner"]},
            },
            "households": {
                "h1": {"members": ["rb_g1", "p_g1"]},
                "h2": {"members": ["carer_h2", "p_h2"]},
                "h3": {"members": ["slp_d2", "js_d2", "child_d2"]},
                "h4": {"members": ["slp_e2", "super_e2"]},
                "h5": {"members": ["res_care", "res_partner"]},
            },
        }
    )
    slp = sim.calculate("supported_living_payment", 2027)
    assert slp[0] == pytest.approx(360.72 * 52.0, abs=0.01)
    assert slp[1] == pytest.approx(360.72 * 52.0, abs=0.01)
    assert slp[2] == pytest.approx(392.94 * 52.0, abs=0.01)
    assert slp[3] == pytest.approx(0.0)
    assert slp[4] == pytest.approx(354.47 * 52.0, abs=0.01)
    assert slp[7] == pytest.approx(392.94 * 52.0, abs=0.01)
    assert slp[9] == pytest.approx(354.72 * 52.0, abs=0.01)
    assert slp[10] == pytest.approx(0.0)


def test_slp_totally_blind_disregard_blind_subsidy_tax_grossup_and_validation():
    # Single totally blind worker earning $200/wk ($10,400/yr):
    # - 100% personal earnings disregarded -> full single 18+ SLP ($424.60/wk)
    # - Blind subsidy: unconstrained = 25% * $200 = $50/wk;
    #   max total single = $581.89 + $75.32 = $657.21;
    #   other weekly = $424.60 + $200 = $624.60 -> headroom = $32.61 -> subsidy = $32.61/wk!
    sim = _sim(
        {
            "people": {
                "blind_worker": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200 * 52},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_totally_blind": {"2027": True},
                }
            }
        }
    )
    assert sim.calculate("supported_living_payment", 2027)[0] == pytest.approx(
        424.60 * 52.0, abs=0.01
    )
    assert sim.calculate("supported_living_payment_blind_subsidy", 2027)[
        0
    ] == pytest.approx(32.61 * 52.0, abs=0.01)
    assert sim.calculate("supported_living_payment_tax", 2027)[0] > 0.0

    # Unlinked partnered beneficiary without explicit assessable income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="supported_living_payment_weekly_assessable_income"
    ):
        sim_unlinked.calculate("supported_living_payment", 2027)


def test_slp_cross_program_integration():
    # 1. Single SLP beneficiary (age 35): taxable_income & family_scheme_income include
    #    net SLP + supported_living_payment_tax; IETC excluded; WEP paid ($450 single);
    #    Student Loan s 4 salary/wages includes gross SLP; AS marks beneficiary with SLP base rate.
    sim_single = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "receiving_supported_living_payment": {"2027": True},
                    "has_student_loan": {"2027": True},
                    "accommodation_supplement_weekly_costs": {"2027": 400.0},
                    "accommodation_supplement_area": {"2027": 2},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                }
            }
        }
    )
    slp = float(sim_single.calculate("supported_living_payment", 2027)[0])
    slp_tax = float(sim_single.calculate("supported_living_payment_tax", 2027)[0])
    gross_slp = slp + slp_tax
    assert slp == pytest.approx(424.60 * 52.0, abs=0.01)
    assert sim_single.calculate("taxable_income", 2027)[0] == pytest.approx(
        gross_slp, abs=0.05
    )
    assert sim_single.calculate("family_scheme_income", 2027)[0] == pytest.approx(
        gross_slp, abs=0.05
    )
    assert sim_single.calculate("independent_earner_tax_credit", 2027)[0] == 0.0
    assert sim_single.calculate("winter_energy_payment", 2027)[0] == pytest.approx(
        450.0, abs=0.01
    )
    assert bool(
        sim_single.calculate("accommodation_supplement_is_beneficiary", 2027)[0]
    )
    assert sim_single.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(424.60, abs=0.01)
    assert sim_single.calculate("accommodation_supplement", 2027)[0] > 0.0
    # Gross SLP (~$25.4k) counts in SLSA s 4 salary or wages (not PAYE-deducted):
    # with $0 other income, repayment is $0; with $1,000 investment income, s 78 charges 12% ($120).
    assert sim_single.calculate("student_loan_repayment", 2027)[0] == 0.0
    sim_slp_sl = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "receiving_supported_living_payment": {"2027": True},
                    "investment_income": {"2027": 1_000.0},
                    "has_student_loan": {"2027": True},
                }
            }
        }
    )
    assert sim_slp_sl.calculate("student_loan_repayment", 2027)[0] == pytest.approx(
        120.0, abs=0.01
    )

    # 2. Sole Parent Support also qualifies automatically for Winter Energy Payment ($700)
    #    and counts in Student Loan s 4 salary or wages (triggering s 78 on $1,000 investment income).
    sim_sps = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "is_sole_parent": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                    "investment_income": {"2027": 1_000.0},
                    "has_student_loan": {"2027": True},
                },
                "child": {"age": {"2027": 5}},
            },
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
            "households": {"hh": {"members": ["parent", "child"]}},
        }
    )
    assert sim_sps.calculate("winter_energy_payment", 2027)[0] == pytest.approx(
        700.0, abs=0.01
    )
    assert sim_sps.calculate("student_loan_repayment", 2027)[0] == pytest.approx(
        120.0, abs=0.01
    )

    # 3. SLP bars In-Work Tax Credit and Minimum Family Tax Credit.
    sim_wff = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 35},
                    "is_sole_parent": {"2027": True},
                    "employment_income": {"2027": 25_000},
                    "work_hours_per_week": {"2027": 20},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
            "households": {"hh": {"members": ["parent", "child"]}},
        }
    )
    assert sim_wff.calculate("in_work_tax_credit", 2027)[0] == 0.0
    assert sim_wff.calculate("minimum_family_tax_credit", 2027)[0] == 0.0

    # 4. Linked Jobseeker + SLP couple: Jobseeker partner detects SLP partner as main
    #    benefit (takes cl 1(g) individual couple rate instead of full cl 1(j) couple rate).
    sim_couple = _sim(
        {
            "people": {
                "slp_p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "js_p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["slp_p", "js_p"]}},
            "households": {"hh": {"members": ["slp_p", "js_p"]}},
        }
    )
    assert sim_couple.calculate("supported_living_payment", 2027)[0] == pytest.approx(
        360.72 * 52.0, abs=0.01
    )
    assert sim_couple.calculate("jobseeker_support", 2027)[1] == pytest.approx(
        316.97 * 52.0, abs=0.05
    )

    # 5. Pre-2026 period with receiving_supported_living_payment raises ValueError on
    #    taxable_income and family_scheme_income rather than silently returning 0.
    sim_pre = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 35},
                    "receiving_supported_living_payment": {"2025": True},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="1 April 2026"):
        sim_pre.calculate("taxable_income", 2025)
    with pytest.raises(ValueError, match="1 April 2026"):
        sim_pre.calculate("family_scheme_income", 2025)

    # 6. Non-finite personal earnings on restricted SLP propagates NaN -> $0 payment
    #    (never silently grants full un-abated rate); blind subsidy includes investment income.
    sim_inf = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": np.inf},
                    "receiving_supported_living_payment": {"2027": True},
                }
            }
        }
    )
    assert sim_inf.calculate("supported_living_payment", 2027)[0] == 0.0

    sim_blind_inv = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200 * 52},
                    "investment_income": {"2027": 100 * 52},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_totally_blind": {"2027": True},
                }
            }
        }
    )
    # $100/wk investment income <= $160 Income Test 1 threshold -> full $424.60 SLP,
    # total other weekly = 424.60 + 200 + 100 = 724.60 > 657.21 cap -> $0 blind subsidy.
    assert sim_blind_inv.calculate("supported_living_payment_blind_subsidy", 2027)[
        0
    ] == pytest.approx(0.0)
