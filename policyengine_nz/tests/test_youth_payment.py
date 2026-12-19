"""Tests for Youth Payment and Young Parent Payment (SSA 2018 ss 49-62, Sch 4 Pt 6)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_yp_ypp_all_five_schedule_4_part_6_rates_and_age_bounds():
    # Effective 1 April 2026 (SL 2026/36):
    # - Item 1: single, no children -> $324.50/wk
    # - Item 2: single 16-17 living with/supported by parent with child -> $300.86/wk
    # - Item 3: any other single with child -> $521.52/wk
    # - Item 4: partnered, no children -> $316.97/wk
    # - Item 5: partnered, with child -> $334.70/wk
    sim = _sim(
        {
            "people": {
                "yp_single": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                },
                "yp_aged_out": {
                    "age": {"2027": 18},
                    "receiving_youth_payment": {"2027": True},
                },
                "ypp_item2": {
                    "age": {"2027": 17},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_living_with_or_supported_by_parent": {"2027": True},
                },
                "ypp_item3_18": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_living_with_or_supported_by_parent": {"2027": True},
                },
                "ypp_aged_out": {
                    "age": {"2027": 20},
                    "receiving_young_parent_payment": {"2027": True},
                },
                "yp_partnered": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                    "receiving_youth_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 0.0
                    },
                },
                "ypp_partnered": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 0.0
                    },
                },
            }
        }
    )
    yp = sim.calculate("youth_payment", 2027)
    ypp = sim.calculate("young_parent_payment", 2027)
    assert list(yp) == pytest.approx(
        [324.50 * 52.0, 0.0, 0.0, 0.0, 0.0, 316.97 * 52.0, 0.0], abs=0.02
    )
    assert list(ypp) == pytest.approx(
        [0.0, 0.0, 300.86 * 52.0, 521.52 * 52.0, 0.0, 0.0, 334.70 * 52.0], abs=0.02
    )
    # Pre-2026 returns 0.
    assert sim.calculate("youth_payment", 2025)[0] == 0.0
    assert sim.calculate("young_parent_payment", 2025)[2] == 0.0


def test_yp_ypp_subpart_4_income_test_cutouts_child_support_and_cl13_disregard():
    # Single (cls 11, 11A, 11B): threshold $284.70, cutout > $334.70, $1/$1 abatement.
    # - At exact cutout $334.70: reduction = $50 -> $324.50 - $50 = $274.50/wk.
    # - At $334.71 (above cutout): $0.
    # - Single YPP ($521.52) with $354.70 earnings + $20 cl 13 childcare disregard ->
    #   counted = $334.70 (at cutout, payable!) -> reduction = $50 -> $471.52/wk.
    # - Single YPP with $200 non-CS + $150 CS -> unused threshold = $84.70 ->
    #   CS excess = $150 - $84.70 = $65.30 -> $521.52 - $65.30 = $456.22/wk.
    # Partnered (cls 12, 12A, 12B): threshold $284.70, cutout > $384.70, 50c/$1.
    # - Partnered YPP ($334.70) at exact cutout $384.70 -> red = 0.5 * $100 = $50 -> $284.70/wk.
    # - Partnered YPP at $384.71 -> $0.
    # - Partnered YPP with $284.70 non-CS + $350 CS -> relevant CS = $350,
    #   exceeds further $284.70 by $65.30 -> red = 0.5 * $65.30 = $32.65 -> $302.05/wk.
    sim = _sim(
        {
            "people": {
                "s_at_cut": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "employment_income": {"2027": 334.70 * 52.0},
                },
                "s_over_cut": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 334.71
                    },
                },
                "ypp_disregard": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 354.70
                    },
                    "young_parent_payment_childcare_disregard_allowed": {"2027": 25.0},
                },
                "ypp_single_cs": {
                    "age": {"2027": 19},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 200.0
                    },
                    "youth_payment_weekly_child_support_payments": {"2027": 150.0},
                },
                "p_at_cut": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 384.70
                    },
                },
                "p_over_cut": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 384.71
                    },
                },
                "p_cs": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "youth_payment_weekly_income_excluding_child_support": {
                        "2027": 284.70
                    },
                    "youth_payment_weekly_child_support_payments": {"2027": 350.0},
                },
            }
        }
    )
    yp = sim.calculate("youth_payment", 2027)
    ypp = sim.calculate("young_parent_payment", 2027)
    assert yp[0] == pytest.approx(274.50 * 52.0, abs=0.02)
    assert yp[1] == 0.0
    assert ypp[2] == pytest.approx(471.52 * 52.0, abs=0.02)
    assert ypp[3] == pytest.approx(456.22 * 52.0, abs=0.02)
    assert ypp[4] == pytest.approx(284.70 * 52.0, abs=0.02)
    assert ypp[5] == 0.0
    assert ypp[6] == pytest.approx(302.05 * 52.0, abs=0.02)


def test_yp_ypp_linked_partner_cl6_exclusion_validation_and_nonfinite():
    # Linked partnered couple combining earnings ($200 + $150 = $350/wk -> red = 0.5 * $65.30 = $32.65 -> $302.05/wk).
    # OB/UCB child excluded under cl 6 -> rated as childless ($324.50/wk).
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 19},
                    "has_partner": {"2027": True},
                    "receiving_young_parent_payment": {"2027": True},
                    "employment_income": {"2027": 200.0 * 52.0},
                },
                "p2": {
                    "age": {"2027": 20},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 150.0 * 52.0},
                },
                "child_ok": {"age": {"2027": 1}},
                "ypp_ob_only": {
                    "age": {"2027": 18},
                    "receiving_young_parent_payment": {"2027": True},
                },
                "child_ob": {
                    "age": {"2027": 1},
                    "wff_care_payment_child": {"2027": True},
                },
                "neg_inf": {
                    "age": {"2027": 17},
                    "receiving_youth_payment": {"2027": True},
                    "employment_income": {"2027": -np.inf},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["p1", "p2"], "children": ["child_ok"]},
                "b2": {"adults": ["ypp_ob_only"], "children": ["child_ob"]},
                "b3": {"adults": ["neg_inf"]},
            },
            "households": {
                "h1": {"members": ["p1", "p2", "child_ok"]},
                "h2": {"members": ["ypp_ob_only", "child_ob"]},
                "h3": {"members": ["neg_inf"]},
            },
        }
    )
    assert sim.calculate("young_parent_payment", 2027)[0] == pytest.approx(
        302.05 * 52.0, abs=0.02
    )
    assert sim.calculate("young_parent_payment", 2027)[3] == pytest.approx(
        324.50 * 52.0, abs=0.02
    )
    assert sim.calculate("youth_payment", 2027)[5] == 0.0

    # Unlinked partnered recipient without explicit income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                    "receiving_youth_payment": {"2027": True},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="youth_payment_weekly_income_excluding_child_support"
    ):
        sim_unlinked.calculate("youth_payment", 2027)
