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
                # 5. Clauses 5-6 long-term residential care (two linked SLP recipients,
                #    res_partner in qualifying care):
                #    - res_community (cl 6) receives single 18+ rate = $424.60/wk
                #    - res_in_care (cl 5) receives half of cl 1(d) = $360.72 / 2 = $180.36/wk
                "res_community": {
                    "age": {"2027": 55},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_partner_in_residential_care": {
                        "2027": True
                    },
                },
                "res_in_care": {
                    "age": {"2027": 56},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["rb_g1", "p_g1"]},
                "bu2": {"adults": ["carer_h2", "p_h2"]},
                "bu3": {"adults": ["slp_d2", "js_d2"], "children": ["child_d2"]},
                "bu4": {"adults": ["slp_e2", "super_e2"]},
                "bu5": {"adults": ["res_community", "res_in_care"]},
            },
            "households": {
                "h1": {"members": ["rb_g1", "p_g1"]},
                "h2": {"members": ["carer_h2", "p_h2"]},
                "h3": {"members": ["slp_d2", "js_d2", "child_d2"]},
                "h4": {"members": ["slp_e2", "super_e2"]},
                "h5": {"members": ["res_community", "res_in_care"]},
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
    assert slp[9] == pytest.approx(424.60 * 52.0, abs=0.01)
    assert slp[10] == pytest.approx(180.36 * 52.0, abs=0.01)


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
    assert sim.calculate("supported_living_payment_tax", 2027)[0] == pytest.approx(
        3359.83, abs=0.02
    )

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
    #    net SLP + supported_living_payment_tax; IETC excluded; WEP paid ($450.12 single);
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
        450.12, abs=0.01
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

    # 2. Sole Parent Support brings the Winter Energy Payment ($700.04)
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
        700.04, abs=0.01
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
    # Here only the bar stops the credit: without it, $10,278.06.
    sim_mftc = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 45},
                    "is_sole_parent": {"2027": True},
                    "employment_income": {"2027": 25_000},
                    "work_hours_per_week": {"2027": 20},
                    "supported_living_payment": {"2027": 5_000},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
            "households": {"hh": {"members": ["parent", "child"]}},
        }
    )
    assert sim_mftc.calculate("minimum_family_tax_credit", 2027)[0] == 0.0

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


def test_slp_sol_r1_regressions():
    # 1. MSD April 2026 worked example: partnered carer without children whose
    #    partner earns $848/wk -> 2 * max(0, 360.72 - 222.80) = $275.84/wk.
    sim_carer = _sim(
        {
            "people": {
                "carer": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                },
                "partner": {
                    "age": {"2027": 42},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 848.0 * 52.0},
                },
            },
            "benefit_units": {"b": {"adults": ["carer", "partner"]}},
            "households": {"h": {"members": ["carer", "partner"]}},
        }
    )
    assert sim_carer.calculate("supported_living_payment", 2027)[0] == pytest.approx(
        275.84 * 52.0, abs=0.02
    )

    # 2. Partial direct SLP override preserves modelled SLP for other people.
    sim_partial = _sim(
        {
            "people": {
                "direct_p": {
                    "age": {"2027": 40},
                    "supported_living_payment": {"2027": 15_000.0},
                },
                "modelled_p": {
                    "age": {"2027": 35},
                    "receiving_supported_living_payment": {"2027": True},
                },
            }
        }
    )
    assert list(
        sim_partial.calculate("supported_living_payment", 2027)
    ) == pytest.approx([15_000.0, 424.60 * 52.0], abs=0.02)

    # 3. Unlinked cl 1(g) claimant receives only their 50% share ($360.72/wk, reg 191).
    sim_unlinked_g = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 40},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_weekly_assessable_income": {"2027": 0.0},
                }
            }
        }
    )
    assert sim_unlinked_g.calculate("supported_living_payment", 2027)[
        0
    ] == pytest.approx(360.72 * 52.0, abs=0.02)

    # 4. Direct NZ Super on linked partner selects cl 1(e) ($360.72 to SLP, $0 partner share);
    #    linked 17-year-old flagged CARING gets $0 SLP and does not drop partner's JS share.
    sim_partner_edge = _sim(
        {
            "people": {
                "slp_e": {
                    "age": {"2027": 62},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "nzs_direct": {
                    "age": {"2027": 67},
                    "has_partner": {"2027": True},
                    "nz_superannuation": {"2027": 20_000.0},
                },
                "js_a": {
                    "age": {"2027": 25},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "caring_17": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_category": {"2027": "CARING"},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["slp_e", "nzs_direct"]},
                "b2": {"adults": ["js_a", "caring_17"]},
            },
            "households": {
                "h1": {"members": ["slp_e", "nzs_direct"]},
                "h2": {"members": ["js_a", "caring_17"]},
            },
        }
    )
    slp_pe = sim_partner_edge.calculate("supported_living_payment", 2027)
    js_pe = sim_partner_edge.calculate("jobseeker_support", 2027)
    assert slp_pe[0] == pytest.approx(360.72 * 52.0, abs=0.02)
    assert slp_pe[1] == 0.0
    assert slp_pe[3] == 0.0
    assert js_pe[2] == pytest.approx(316.97 * 52.0, abs=0.05)
    assert js_pe[3] == pytest.approx(316.97 * 52.0, abs=0.05)

    # 5. Blind subsidy counts Accommodation Supplement, zeroes when direct SLP=0,
    #    and pays when direct SLP>0 without grant flag.
    sim_bs_as = _sim(
        {
            "people": {
                "with_as": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200.0 * 52.0},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment_totally_blind": {"2027": True},
                    "accommodation_supplement": {"2027": 50.0 * 52.0},
                },
                "zero_direct": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200.0 * 52.0},
                    "receiving_supported_living_payment": {"2027": True},
                    "supported_living_payment": {"2027": 0.0},
                    "supported_living_payment_totally_blind": {"2027": True},
                },
                "pos_direct": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200.0 * 52.0},
                    "supported_living_payment": {"2027": 20_000.0},
                    "supported_living_payment_totally_blind": {"2027": True},
                },
            }
        }
    )
    bs = sim_bs_as.calculate("supported_living_payment_blind_subsidy", 2027)
    assert bs[0] == 0.0
    assert bs[1] == 0.0
    assert bs[2] == pytest.approx(50.0 * 52.0, abs=0.05)

    # 6. AS Reg 17: single 17-year-old SLP uses adult 18+ base ($424.60);
    #    direct-only SLP gets statutory base rate rather than -1.
    sim_as = _sim(
        {
            "people": {
                "teen_slp": {
                    "age": {"2027": 17},
                    "receiving_supported_living_payment": {"2027": True},
                    "accommodation_supplement_weekly_costs": {"2027": 160.0},
                    "accommodation_supplement_area": {"2027": 2},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "direct_slp": {
                    "age": {"2027": 35},
                    "supported_living_payment": {"2027": 20_000.0},
                    "accommodation_supplement_weekly_costs": {"2027": 300.0},
                    "accommodation_supplement_area": {"2027": 2},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["teen_slp"]},
                "b2": {"adults": ["direct_slp"]},
            },
            "households": {
                "h1": {"members": ["teen_slp"]},
                "h2": {"members": ["direct_slp"]},
            },
        }
    )
    bases = sim_as.calculate("accommodation_supplement_weekly_base_rate", 2027)
    assert bases[0] == pytest.approx(424.60, abs=0.01)
    assert bases[1] == pytest.approx(424.60, abs=0.01)
    assert sim_as.calculate("accommodation_supplement", 2027)[1] > 0.0

    # 7. Pre-2026: explicit net+PAYE pair works even with grant flag; carried 2024
    #    payment gets grossed up in 2025; explicit $0 SLP pays $0 WEP.
    sim_pre_pair = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 35},
                    "receiving_supported_living_payment": {"2025": True},
                    "supported_living_payment": {"2025": 15_000.0},
                    "supported_living_payment_tax": {"2025": 2_000.0},
                }
            }
        }
    )
    assert sim_pre_pair.calculate("taxable_income", 2025)[0] == pytest.approx(17_000.0)
    assert sim_pre_pair.calculate("family_scheme_income", 2025)[0] == pytest.approx(
        17_000.0
    )

    sim_pre_carry = _sim(
        {
            "people": {
                "p": {
                    "age": {"2024": 35, "2025": 36},
                    "supported_living_payment": {"2024": 10_000.0},
                }
            }
        }
    )
    assert sim_pre_carry.calculate("supported_living_payment_tax", 2025)[0] > 0.0

    sim_pre_wep = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 35},
                    "receiving_supported_living_payment": {"2025": True},
                    "supported_living_payment": {"2025": 0.0},
                }
            }
        }
    )
    assert sim_pre_wep.calculate("winter_energy_payment", 2025)[0] == 0.0

    # 8. Schedule 4 Part 3 clause 8 excludes OB/UCB child (wff_care_payment_child)
    #    and negative infinity employment income returns $0 SLP.
    sim_cl8_inf = _sim(
        {
            "people": {
                "cg": {
                    "age": {"2027": 40},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "ob_child": {
                    "age": {"2027": 10},
                    "wff_care_payment_child": {"2027": True},
                },
                "neg_inf": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": -np.inf},
                    "receiving_supported_living_payment": {"2027": True},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["cg"], "children": ["ob_child"]},
                "b2": {"adults": ["neg_inf"]},
            },
            "households": {
                "h1": {"members": ["cg", "ob_child"]},
                "h2": {"members": ["neg_inf"]},
            },
        }
    )
    res_cl8 = sim_cl8_inf.calculate("supported_living_payment", 2027)
    assert res_cl8[0] == pytest.approx(424.60 * 52.0, abs=0.02)
    assert res_cl8[2] == 0.0


GRANT = {"receiving_supported_living_payment": True}
CARE = {"supported_living_payment_in_residential_care": True}
PARTNER_CARE = {"supported_living_payment_partner_in_residential_care": True}
SUPER = {"age": 67, "receiving_nz_super": True}
SOLE = {"is_sole_parent": True}
EXCLUDED = {"accommodation_supplement_excluded_children": 1}


def _household(p, s=None, children=(), reverse=False, year=2027, apart=False):
    adults = {"p": p} if s is None else {"p": p, "s": s}
    if reverse:
        adults = dict(reversed(list(adults.items())))
    people = {
        k: {"age": 45, "has_partner": s is not None, **v} for k, v in adults.items()
    }
    kids = {
        f"child{i}": {"age": 10, "wff_care_payment_child": marked}
        for i, marked in enumerate(children)
    }
    people.update(kids)
    members = list(people)
    people["other"] = {"age": 45, "investment_income": 5200}
    return _sim(
        {
            "people": {
                k: {name: {str(year): value} for name, value in v.items()}
                for k, v in people.items()
            },
            "benefit_units": {
                "unit": {"adults": list(adults), "children": list(kids)},
                "other": {"adults": ["other"]},
            },
            "households": {
                "home": {"members": [m for m in members if not apart or m != "p"]},
                **({"care": {"members": ["p"]}} if apart else {}),
                "other": {"members": ["other"]},
            },
        }
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "p,s,children,weekly",
    [
        (CARE, {}, (), (360.72, 424.60)),
        (CARE, {}, (False,), (378.47, 581.96)),
        (CARE, SUPER, (False,), (196.47, 0)),
        (CARE, {"investment_income": 15600}, (), (329.72, 362.60)),
        (CARE, SUPER | {"investment_income": 15600}, (False,), (180.97, 0)),
        (CARE, GRANT, (), (180.36, 424.60)),
        (CARE, GRANT | {"age": 17}, (), (180.36, 424.60)),
        # Both partners are in care, and all the inputs sit on one of them.
        (CARE | PARTNER_CARE, {}, (), (360.72, 0)),
        (CARE | PARTNER_CARE, {}, (False,), (378.47, 0)),
        # $15,652.75 a year counts as $15,652: $301 a week, not $301.0144.
        (CARE, {"investment_income": 15652.75}, (), (329.37, 361.90)),
        # The two incomes come to $162 a week, but add up to 161.99999999999997.
        (
            {"investment_income": 129.19},
            {"investment_income": 8294.81},
            (),
            (360.42, 360.42),
        ),
        # A claimant marked as a sole parent keeps the single rate, less the
        # couple's income: 581.96 - 27 - 0.7 x 750.
        (SOLE, {"employment_income": 1000 * 52}, (), (29.96, 0)),
        (
            CARE
            | {
                "supported_living_payment_weekly_assessable_income": 301,
                "supported_living_payment_weekly_personal_earnings": 100,
            },
            SOLE,
            (),
            (354.12, 519.26),
        ),
        (EXCLUDED, GRANT, (False,), (360.72, 360.72)),
        ({}, SOLE | {"receiving_jobseeker_support": True}, (False,), (378.47, 0)),
        ({}, SOLE, (False,), (378.47, 378.47)),
        (CARE, {"receiving_veterans_pension": True}, (False,), (196.47, 0)),
    ],
)
def test_linked_rates(p, s, children, weekly, reverse):
    sim = _household(GRANT | p, s, children, reverse)
    amounts = sim.calculate("supported_living_payment", 2027)
    assert amounts[-1] == 0
    assert amounts[:2][:: -1 if reverse else 1] == pytest.approx(
        np.array(weekly) * 52, abs=0.02
    )
    if s.get("receiving_jobseeker_support"):
        assert sim.calculate("jobseeker_support", 2027)[
            int(not reverse)
        ] == pytest.approx(27119.04, abs=0.02)
        assert sum(sim.calculate("winter_energy_payment", 2027)) == pytest.approx(
            700.04, abs=0.005
        )
        # Both rates and the under-16 child amount: 378.47 + 521.52 + 7,921 / 52.
        assert sim.calculate("accommodation_supplement_weekly_base_rate", 2027)[
            :2
        ] == pytest.approx([1052.32] * 2, abs=0.02)


@pytest.mark.parametrize("apart", [False, True])
def test_care_payments_and_base_rate(apart):
    # A supplied benefit unit links partners who live apart, as care makes them.
    sim = _household(GRANT | CARE, {}, apart=apart)
    assert sim.calculate("supported_living_payment", 2027) == pytest.approx(
        [18757.44, 22079.20, 0], abs=0.02
    )
    assert sim.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        :2
    ] == pytest.approx([785.32] * 2, abs=0.02)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "hours,weekly",
    [
        # Full-time work ends the partner's Jobseeker Support, so clause 1(g)
        # applies: (721.44 - 272) / 2 each, $23,370.88 a year together.
        (30, (224.72, 224.72)),
        # Below 30 hours the partner's grant stands: 360.72 - 136.
        (20, (224.72, 0)),
    ],
)
def test_partner_jobseeker_grant_and_hours(hours, weekly, reverse):
    partner = {
        "receiving_jobseeker_support": True,
        "jobseeker_weekly_work_hours": hours,
        "employment_income": 600 * 52,
    }
    sim = _household(GRANT, partner, reverse=reverse)
    order = -1 if reverse else 1
    assert sim.calculate("supported_living_payment", 2027)[:2][
        ::order
    ] == pytest.approx(np.array(weekly) * 52, abs=0.02)
    jobseeker = sim.calculate("jobseeker_support", 2027)[:2][::order]
    assert jobseeker[0] == 0
    assert (jobseeker[1] == 0) == (hours == 30)


@pytest.mark.parametrize(
    "child_income,year,weekly",
    [
        (0, 2027, 424.60),
        # The child's income takes the whole benefit, so the child counts.
        (30000, 2027, 581.96),
        # The grant holds for its own year only.
        (0, 2028, 581.96),
    ],
)
def test_child_with_unsupported_childs_benefit(child_income, year, weekly):
    # Clause 8 leaves out a child for whom the benefit "is being paid".
    sim = _sim(
        {
            "people": {
                "carer": {
                    "age": {"2027": 45},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "niece": {
                    "age": {"2027": 14},
                    "receiving_unsupported_childs_benefit": {"2027": True},
                    "investment_income": {"2027": child_income},
                },
            },
            "benefit_units": {"unit": {"adults": ["carer"], "children": ["niece"]}},
            "households": {"home": {"members": ["carer", "niece"]}},
        }
    )
    assert sim.calculate("supported_living_payment", year)[0] == pytest.approx(
        weekly * 52, abs=0.02
    )
    child_amount = 0 if weekly == 424.60 else 7921 / 52
    assert sim.calculate("accommodation_supplement_weekly_base_rate", year)[
        0
    ] == pytest.approx(weekly + child_amount, abs=0.02)


# Income counts in whole dollars of the year. $251.99 a week is $13,103.48 a
# year, so $13,103 counts: 22,079.20 - 0.3 x 4,680 - 0.7 x 103.
@pytest.mark.parametrize(
    "inputs,children,annual",
    [
        (EXCLUDED, (True, False), 30261.92),
        (SOLE, (True,), 22079.20),
        (SOLE, (), 30261.92),
        (SOLE | EXCLUDED, (), 22079.20),
        # Children counted for the Accommodation Supplement but not in the unit.
        ({"accommodation_supplement_dependent_children": 1}, (), 30261.92),
        (
            EXCLUDED | {"accommodation_supplement_dependent_children": 1},
            (),
            22079.20,
        ),
        ({"investment_income": 251.99 * 52}, (), 20603.10),
        ({"investment_income": 160.99 * 52}, (), 22063.90),
        ({"employment_income": 450.99 * 52}, (), 14087.50),
        ({"employment_income": 450 * 52}, (), 14123.20),
        ({"investment_income": 520 * 52}, (), 10847.20),
        # $33,000 a year entered by the week: 22,079.20 - 1,404 - 0.7 x 20,000.
        # Stored in 32 bits, 33,000 / 52 comes back a little below $33,000.
        (
            {"supported_living_payment_weekly_assessable_income": 33000 / 52},
            (),
            6675.20,
        ),
    ],
)
def test_single_income_and_children(inputs, children, annual):
    sim = _household(GRANT | inputs, children=children)
    assert sim.calculate("supported_living_payment", 2027)[0] == pytest.approx(
        annual, abs=0.02
    )


@pytest.mark.parametrize(
    "wages,annual", [(848, 14343.68), (848.99, 14307.98), (370, 18757.44)]
)
def test_carer_income(wages, annual):
    sim = _household(
        GRANT | {"supported_living_payment_category": "CARING"},
        {"employment_income": wages * 52},
    )
    assert sim.calculate("supported_living_payment", 2027)[:2] == pytest.approx(
        [annual, 0], abs=0.02
    )


@pytest.mark.parametrize("income,annual", [(-1, 2250), (360.72 + 10300 / 52, 1200.84)])
def test_blind_complete_income(income, annual):
    sim = _household(
        GRANT
        | {
            "supported_living_payment_totally_blind": True,
            "employment_income": 9000,
            "supported_living_payment_blind_other_weekly_income": income,
        },
        {},
    )
    assert sim.calculate("supported_living_payment_blind_subsidy", 2027)[
        0
    ] == pytest.approx(annual, abs=0.02)


@pytest.mark.parametrize("p", [GRANT, GRANT | CARE])
def test_blind_partner_without_a_grant(p):
    # Clause 3 needs a payment for the person's own blindness, and this
    # partner is paid because of the claimant.
    sim = _household(
        p,
        {
            "supported_living_payment_totally_blind": True,
            "employment_income": 100 * 52,
        },
    )
    assert sim.calculate("supported_living_payment", 2027)[1] > 0
    assert sim.calculate("supported_living_payment_blind_subsidy", 2027)[1] == 0


@pytest.mark.parametrize("tax", [0, 2000])
def test_tax_override_by_person(tax):
    sim = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 45},
                    "receiving_supported_living_payment": {"2027": True},
                },
                "b": {
                    "age": {"2027": 45},
                    "supported_living_payment": {"2027": 15000},
                    "supported_living_payment_tax": {"2027": tax},
                },
            },
            "households": {i: {"members": [i]} for i in "ab"},
            "benefit_units": {i: {"adults": [i]} for i in "ab"},
        }
    )
    assert sim.calculate("supported_living_payment_tax", 2027) == pytest.approx(
        [3359.83, tax], abs=0.02
    )
    for name in ("taxable_income", "family_scheme_income"):
        assert sim.calculate(name, 2027) == pytest.approx(
            [25439.03, 15000 + tax], abs=0.02
        )


@pytest.mark.parametrize("name", ["taxable_income", "family_scheme_income"])
def test_earlier_payment(name):
    sim = _household(GRANT | {"supported_living_payment": 10000}, year=2025)
    assert sim.calculate("supported_living_payment_tax", 2025)[0] == pytest.approx(
        1173.18, abs=0.02
    )
    assert sim.calculate(name, 2025)[0] == pytest.approx(11173.18, abs=0.02)
    zero = {"supported_living_payment": 0, "supported_living_payment_tax": 0}
    assert _household(zero, year=2025).calculate(name, 2025)[0] == 0
    assert (
        _household(GRANT, year=2025).calculate("supported_living_payment", 2025)[0] == 0
    )
    for inputs in (GRANT, GRANT | zero):
        with pytest.raises(ValueError, match="1 April 2026"):
            _household(inputs, year=2025).calculate(name, 2025)


@pytest.mark.parametrize("name", ["taxable_income", "family_scheme_income"])
def test_missing_earlier_payment_by_person(name):
    paid = GRANT | {
        "supported_living_payment": 15000,
        "supported_living_payment_tax": 2000,
    }
    with pytest.raises(ValueError, match="1 April 2026"):
        _household(paid, GRANT, year=2025).calculate(name, 2025)
    sim = _household(paid, GRANT | {"taxable_income": 123}, year=2025)
    assert sim.calculate("taxable_income", 2025)[1] == 123
