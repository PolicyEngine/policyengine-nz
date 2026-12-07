"""Tests for Rates Rebate scheme (Rates Rebate Act 1973 ss 3-5)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_rates_rebate_standard_supergold_dependants_and_caps_across_years():
    # Rating year 2026-27 (period 2027, effective 2026-07-01):
    # - Standard threshold $33,210; SuperGold threshold $46,400; max rebate $830.
    # - Base excess $160; formula: min(830, max(0, (rates - 160) * 2/3 - floor(max(0, inc - thr) / 8))).
    sim = _sim(
        {
            "people": {
                # Rates $3,160 -> (3160-160)*2/3 = $2,000; inc $33,210 -> $0 red -> capped $830.
                "std_cap": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 3_160.0},
                    "employment_income": {"2027": 33_210.0},
                },
                # Rates $1,360 -> (1360-160)*2/3 = $800; inc $34,010 -> excess $800 / 8 = $100 -> $700.
                "std_abated": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "employment_income": {"2027": 34_010.0},
                },
                # SuperGold (age 68), inc $46,400 (at threshold -> $0 red), rates $3,160 -> $830.
                "supergold": {
                    "age": {"2027": 68},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 3_160.0},
                    "rates_rebate_household_income_override": {"2027": 46_400.0},
                },
                # 2 dependants add $1,000 -> thr $34,210; inc $34,217.99 (excess $7.99 -> floor/8 = $0) -> $800.
                "with_deps": {
                    "age": {"2027": 40},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_dependants": {"2027": 2},
                    "rates_rebate_household_income_override": {"2027": 34_217.99},
                },
                # Exact $8 excess ($34,218.00) -> $1 reduction -> $799.
                "exact_8": {
                    "age": {"2027": 40},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_dependants": {"2027": 2},
                    "rates_rebate_household_income_override": {"2027": 34_218.00},
                },
            }
        }
    )
    reb = sim.calculate("rates_rebate", 2027)
    assert list(reb) == pytest.approx([830.0, 700.0, 830.0, 800.0, 799.0], abs=0.01)

    # Check 2024-25 (period 2025: max $790, no separate SuperGold threshold -> $31,510)
    # and 2025-26 (period 2026: max $805, SuperGold threshold $45,000).
    sim_hist = _sim(
        {
            "people": {
                "sg": {
                    "age": {"2025": 68, "2026": 69},
                    "rates_rebate_is_residential_ratepayer": {
                        "2025": True,
                        "2026": True,
                    },
                    "rates_payable_before_rebate": {"2025": 3_160.0, "2026": 3_160.0},
                    "rates_rebate_household_income_override": {
                        "2025": 45_000.0,
                        "2026": 45_000.0,
                    },
                }
            }
        }
    )
    # 2025: (3160-160)*2/3 = 2000; excess = 45000-31510 = 13490; floor(13490/8) = 1686 -> 314.
    assert sim_hist.calculate("rates_rebate", 2025)[0] == pytest.approx(314.0, abs=0.01)
    # 2026: SuperGold threshold $45,000 -> $0 red -> capped $805.
    assert sim_hist.calculate("rates_rebate", 2026)[0] == pytest.approx(805.0, abs=0.01)


def test_rates_rebate_partner_income_and_validation():
    # Linked couple combining taxable_income: $20k + $20k = $40k; thr $33,210 -> excess $6,790;
    # floor(6790/8) = 848; rates $2,560 -> (2560-160)*2/3 = 1600 -> 1600 - 848 = $752.
    sim = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 20_000.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                },
                "b": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 20_000.0},
                },
            },
            "benefit_units": {"bu": {"adults": ["a", "b"]}},
            "households": {"hh": {"members": ["a", "b"]}},
        }
    )
    assert sim.calculate("rates_rebate", 2027)[0] == pytest.approx(752.0, abs=0.01)

    # Unlinked partnered ratepayer without explicit household income raises ValueError.
    sim_unlinked = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="rates_rebate_household_income_override"):
        sim_unlinked.calculate("rates_rebate", 2027)

    # Non-finite income returns $0; pre-2024-07 period returns $0.
    sim_inf = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 45},
                    "employment_income": {"2027": np.inf},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                }
            }
        }
    )
    assert sim_inf.calculate("rates_rebate", 2027)[0] == 0.0
    assert sim_inf.calculate("rates_rebate", 2024)[0] == 0.0
