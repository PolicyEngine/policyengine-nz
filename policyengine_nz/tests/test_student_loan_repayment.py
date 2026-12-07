"""Tests for New Zealand-based student loan borrower repayments (SLSA 2011 ss 4, 37, 77)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation):
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


@pytest.mark.parametrize(
    ("period", "expected_threshold"),
    [
        (2023, 21_268),
        ("year:2022-04", 21_268),
        (2024, 22_828),
        ("year:2023-04", 22_828),
        (2025, 24_128),
        ("year:2024-04", 24_128),
        (2026, 24_128),
        (2027, 24_128),
    ],
)
def test_student_loan_statutory_thresholds_and_repayment(period, expected_threshold):
    income = 50_000.0
    sim = _sim(
        {
            "people": {
                "borrower": {
                    "age": {period: 25},
                    "employment_income": {period: income},
                    "has_student_loan": {period: True},
                }
            }
        }
    )
    expected = (income - expected_threshold) * 0.12
    assert sim.calculate("student_loan_repayment", period)[0] == pytest.approx(
        expected, abs=0.01
    )
    assert sim.calculate("student_loan_weekly_repayment_threshold", period)[
        0
    ] == pytest.approx(expected_threshold / 52.0, abs=0.01)


def test_student_loan_below_threshold_balance_cap_override_and_non_borrower():
    sim = _sim(
        {
            "people": {
                "below_threshold": {
                    "age": {"2027": 24},
                    "employment_income": {"2027": 24_128},
                    "has_student_loan": {"2027": True},
                },
                "capped_by_balance": {
                    "age": {"2027": 28},
                    "employment_income": {"2027": 80_000},
                    "has_student_loan": {"2027": True},
                    "student_loan_balance": {"2027": 1_500},
                },
                "override_income": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 20_000},
                    "has_student_loan": {"2027": True},
                    "student_loan_repayment_income": {"2027": 34_128},
                },
                "non_borrower": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 80_000},
                },
            }
        }
    )
    repayments = sim.calculate("student_loan_repayment", 2027)
    assert repayments[0] == pytest.approx(0.0)
    assert repayments[1] == pytest.approx(1_500.0, abs=0.01)
    assert repayments[2] == pytest.approx(1_200.0, abs=0.01)
    assert repayments[3] == pytest.approx(0.0)


def test_student_loan_invalid_negative_inputs_and_pre_2022():
    for field in ("student_loan_balance", "student_loan_repayment_income"):
        sim_bad = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 25},
                        "has_student_loan": {"2027": True},
                        field: {"2027": -100.0},
                    }
                }
            }
        )
        with pytest.raises(ValueError, match=field):
            sim_bad.calculate("student_loan_repayment", 2027)

    # Pre-2022 returns 0.
    sim_2022 = _sim(
        {
            "people": {
                "p": {
                    "age": {"2022": 25},
                    "employment_income": {"2022": 50_000},
                    "has_student_loan": {"2022": True},
                }
            }
        }
    )
    assert sim_2022.calculate("student_loan_repayment", 2022)[0] == pytest.approx(0.0)

    # +inf income with finite balance returns the finite balance.
    sim_inf = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 25},
                    "has_student_loan": {"2027": True},
                    "student_loan_repayment_income": {"2027": np.inf},
                    "student_loan_balance": {"2027": 2_000.0},
                }
            }
        }
    )
    assert sim_inf.calculate("student_loan_repayment", 2027)[0] == pytest.approx(
        2_000.0, abs=0.01
    )
