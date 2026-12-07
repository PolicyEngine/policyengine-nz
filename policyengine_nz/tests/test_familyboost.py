"""Tests for FamilyBoost tax credit (Income Tax Act 2007, Subpart MH)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation):
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_familyboost_regime_transitions_across_tax_years():
    # High fees ($20,000/yr = $5,000/qtr) hitting the statutory quarterly cap:
    # - 2024 (2023-24): pre-FamilyBoost -> $0
    # - 2025 (2024-25): Q1=$0, Q2-Q4=$975 each -> $2,925
    # - 2026 (2025-26): Q1=$975, Q2-Q4=$1,560 each -> $5,655
    # - 2027 (2026-27): Q1-Q4=$1,560 each -> $6,240
    for period, expected in [
        (2024, 0.0),
        (2025, 3 * 975.0),
        ("year:2024-04", 3 * 975.0),
        (2026, 975.0 + 3 * 1_560.0),
        ("year:2025-04", 975.0 + 3 * 1_560.0),
        (2027, 4 * 1_560.0),
        ("year:2026-04", 4 * 1_560.0),
    ]:
        sim = _sim(
            {
                "people": {
                    "parent": {
                        "age": {period: 34},
                        "employment_income": {period: 80_000},
                        "familyboost_annual_ece_fees": {period: 20_000},
                    }
                }
            }
        )
        assert sim.calculate("familyboost_tax_credit", period)[0] == pytest.approx(
            expected, abs=0.01
        )


def test_familyboost_lesser_of_abatement_complete_dollar_floor_and_cutout():
    # 2026-27 (bare 2027): 40% up to $1,560/qtr, $35,000/qtr threshold, 7c per complete dollar, $57,286 cutout.
    sim = _sim(
        {
            "people": {
                # Low fees ($1,000/qtr -> pre-abate $400) + income $40,000/qtr
                # Abatement = 0.07 * 5,000 = $350 -> cap_after_abate = $1,210
                # Lesser-of: min($400, $1,210) = $400/qtr -> $1,600/yr!
                "lesser_of_keeps_low_fee": {
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 4_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 40_000},
                },
                # High fees ($4,000/qtr -> pre-abate $1,560) + income $35,010.99/qtr
                # Complete-dollar floor: floor(10.99) = 10 -> abatement = $0.70/qtr -> $1,559.30/qtr = $6,237.20/yr!
                "complete_dollar_floor": {
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 35_010.99},
                },
                # Explicit MH 5(3) cut-out at $57,286/qtr -> $0.
                "at_cutout": {
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 57_286},
                },
                # Just below cut-out ($57,285/qtr): abatement = 0.07 * 22,285 = $1,559.95 -> $0.05/qtr = $0.20/yr.
                "just_below_cutout": {
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 57_285},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["lesser_of_keeps_low_fee"]},
                "bu2": {"adults": ["complete_dollar_floor"]},
                "bu3": {"adults": ["at_cutout"]},
                "bu4": {"adults": ["just_below_cutout"]},
            },
            "households": {
                "h1": {"members": ["lesser_of_keeps_low_fee"]},
                "h2": {"members": ["complete_dollar_floor"]},
                "h3": {"members": ["at_cutout"]},
                "h4": {"members": ["just_below_cutout"]},
            },
        }
    )
    credits = sim.calculate("familyboost_tax_credit", 2027)
    assert credits[0] == pytest.approx(1_600.0, abs=0.01)
    assert credits[1] == pytest.approx(4 * 1_559.30, abs=0.01)
    assert credits[2] == pytest.approx(0.0)
    assert credits[3] == pytest.approx(0.20, abs=0.01)


def test_familyboost_couple_income_aggregation_deduplication_and_separation():
    # Linked couple: $100k + $80k = $180k/yr -> $45,000/qtr -> abatement = 0.07 * $10,000 = $700/qtr
    # Cap after abate = $1,560 - $700 = $860/qtr -> $3,440/yr paid ONCE (both incur $8k/yr fees -> $16k combined).
    # Separated with no partner at quarter end (MH 3(7), MH 4(8)): ignores partner income & bar.
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 8_000},
                },
                "p2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 80_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 8_000},
                },
                "sep_claimant": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_separated_no_partner_at_quarter_end": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "sep_ex": {
                    "age": {"2027": 36},
                    "employment_income": {"2027": 200_000},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {
                "bu_couple": {"adults": ["p1", "p2"]},
                "bu_sep": {"adults": ["sep_claimant", "sep_ex"]},
            },
            "households": {
                "h_couple": {"members": ["p1", "p2"]},
                "h_sep": {"members": ["sep_claimant", "sep_ex"]},
            },
        }
    )
    credits = sim.calculate("familyboost_tax_credit", 2027)
    assert credits[0] == pytest.approx(4 * 860.0, abs=0.01)
    assert credits[1] == pytest.approx(0.0)
    # Separated claimant assessed on own $100k/yr ($25k/qtr <= $35k) -> full $6,240/yr.
    assert credits[2] == pytest.approx(6_240.0, abs=0.01)


def test_familyboost_validation_and_unlinked_partner_error():
    # Unlinked active partner without explicit quarterly income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 10_000},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="familyboost_quarterly_tax_credit_income"):
        sim_unlinked.calculate("familyboost_tax_credit", 2027)

    # Negative fees or negative non-sentinel income raise ValueError.
    for field, val in [
        ("familyboost_annual_ece_fees", -100.0),
        ("familyboost_quarterly_tax_credit_income", -50.0),
    ]:
        sim_bad = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 35},
                        field: {"2027": val},
                    }
                }
            }
        )
        with pytest.raises(ValueError, match=field):
            sim_bad.calculate("familyboost_tax_credit", 2027)

    # Non-resident gets $0.
    sim_nr = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "familyboost_is_nz_resident": {"2027": False},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    assert sim_nr.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(0.0)
