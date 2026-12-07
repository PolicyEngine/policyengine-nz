"""Tests for Orphan's Benefit and Unsupported Child's Benefit (SSA 2018 ss 43-46)."""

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
        [301.53 * 52.0, 303.62 * 52.0, 0.0, 350.58 * 52.0, 0.0, 0.0], abs=0.02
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
                "c": {
                    "age": {"2027": 10},
                    "investment_income": {"2027": np.inf},
                    "receiving_orphans_benefit": {"2027": True},
                }
            }
        }
    )
    assert sim_inf.calculate("orphans_benefit", 2027)[0] == 0.0
