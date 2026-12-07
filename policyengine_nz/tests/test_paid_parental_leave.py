"""Tests for Paid Parental Leave (Parental Leave and Employment Protection Act 1987 Part 7A)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


def _sim(situation: dict) -> Simulation:
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_ppl_rates_across_years_cap_and_july_alias():
    # Maximum weekly rates (1 July indexation):
    # - 2024-25 (period 2025): $754.87/wk * 26 = $19,626.62
    # - 2025-26 (period 2026): $788.66/wk * 26 = $20,505.16
    # - 2026-27 (period 2027): $811.05/wk * 26 = $21,087.30
    sim = _sim(
        {
            "people": {
                "capped": {
                    "paid_parental_leave_eligible": {
                        "2025": True,
                        "2026": True,
                        "2027": True,
                    },
                    "employment_income": {
                        "2025": 80_000.0,
                        "2026": 80_000.0,
                        "2027": 80_000.0,
                    },
                },
                "part_time": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "paid_parental_leave_average_weekly_earnings": {"2027": 500.0},
                },
                "short_leave": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "paid_parental_leave_average_weekly_earnings": {"2027": 900.0},
                    "paid_parental_leave_weeks_taken": {"2027": 12.0},
                },
                "ineligible": {
                    "employment_income": {"2027": 60_000.0},
                },
            }
        }
    )
    assert sim.calculate("paid_parental_leave", 2025)[0] == pytest.approx(
        754.87 * 26.0, abs=0.05
    )
    assert sim.calculate("paid_parental_leave", 2026)[0] == pytest.approx(
        788.66 * 26.0, abs=0.05
    )
    assert list(sim.calculate("paid_parental_leave", 2027)) == pytest.approx(
        [811.05 * 26.0, 500.0 * 26.0, 811.05 * 12.0, 0.0], abs=0.05
    )
    # Equivalent July-start period key matches bare 2027.
    assert list(sim.calculate("paid_parental_leave", "year:2026-07")) == pytest.approx(
        [811.05 * 26.0, 500.0 * 26.0, 811.05 * 12.0, 0.0], abs=0.05
    )
    # Pre-2024-07 period returns 0.
    assert sim.calculate("paid_parental_leave", 2024)[0] == 0.0


def test_ppl_partner_transfer_validation_and_nonfinite():
    # Primary carer transfers 10 of 26 weeks to eligible partner earning $600/wk:
    # - Primary carer retains 16 weeks at $811.05/wk = $12,976.80
    # - Transferred total = 10 weeks at $600.00/wk = $6,000.00
    # Transfer capped at 26 weeks even if 40 requested -> primary gets $0, partner gets 26 * $811.05.
    sim = _sim(
        {
            "people": {
                "split": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "paid_parental_leave_average_weekly_earnings": {"2027": 1_000.0},
                    "paid_parental_leave_transfer_requested": {"2027": True},
                    "paid_parental_leave_transfer_recipient_eligible": {"2027": True},
                    "paid_parental_leave_transfer_requested_weeks": {"2027": 10.0},
                    "paid_parental_leave_transfer_recipient_average_weekly_earnings": {
                        "2027": 600.0
                    },
                },
                "full_transfer": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "paid_parental_leave_average_weekly_earnings": {"2027": 900.0},
                    "paid_parental_leave_transfer_requested": {"2027": True},
                    "paid_parental_leave_transfer_recipient_eligible": {"2027": True},
                    "paid_parental_leave_transfer_requested_weeks": {"2027": 40.0},
                    "paid_parental_leave_transfer_recipient_average_weekly_earnings": {
                        "2027": 1_200.0
                    },
                },
                "neg_inf": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "employment_income": {"2027": -np.inf},
                },
            }
        }
    )
    assert list(sim.calculate("paid_parental_leave", 2027)) == pytest.approx(
        [811.05 * 16.0, 0.0, 0.0], abs=0.05
    )
    assert list(
        sim.calculate("paid_parental_leave_transferred_weeks", 2027)
    ) == pytest.approx([10.0, 26.0, 0.0], abs=0.01)
    assert list(
        sim.calculate("paid_parental_leave_transferred_total", 2027)
    ) == pytest.approx([600.0 * 10.0, 811.05 * 26.0, 0.0], abs=0.05)

    # Negative weekly earnings override raises ValueError.
    sim_neg = _sim(
        {
            "people": {
                "p": {
                    "paid_parental_leave_eligible": {"2027": True},
                    "paid_parental_leave_average_weekly_earnings": {"2027": -10.0},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="non-negative"):
        sim_neg.calculate("paid_parental_leave", 2027)
