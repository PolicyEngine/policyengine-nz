"""Tests for New Zealand-based student loan repayments (SLSA 2011 ss 4, 37, 72-78, 191)."""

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
def test_student_loan_statutory_thresholds_and_wage_only_payroll(
    period, expected_threshold
):
    # Wage-only borrower: payroll deductions handle repayment; s 72 end-of-year is $0.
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
    assert sim.calculate("student_loan_payroll_deduction", period)[0] == pytest.approx(
        expected, abs=0.01
    )
    assert sim.calculate("student_loan_end_of_year_repayment_obligation", period)[
        0
    ] == pytest.approx(0.0)
    assert sim.calculate("student_loan_repayment", period)[0] == pytest.approx(
        expected, abs=0.01
    )


def test_student_loan_weekly_threshold_resolves_at_requested_month():
    sim = _sim({"people": {"p": {"age": {"2024-03": 25, "2024-04": 25}}}})
    assert sim.calculate("student_loan_weekly_repayment_threshold", "2024-03")[
        0
    ] == pytest.approx(439.0, abs=0.01)
    assert sim.calculate("student_loan_weekly_repayment_threshold", "2024-04")[
        0
    ] == pytest.approx(464.0, abs=0.01)


def test_student_loan_s72_s77_s78_branches_500_thresholds_and_sch3_losses():
    sim = _sim(
        {
            "people": {
                # s 78: $50,000 wages (>= $24,128) + $1,000 ANI -> EOY = $120, total = $3,224.64
                "s78_case": {
                    "age": {"2027": 28},
                    "employment_income": {"2027": 50_000},
                    "investment_income": {"2027": 1_000},
                    "has_student_loan": {"2027": True},
                },
                # s 77: $15,000 wages (< $24,128) + $15,000 ANI -> payroll=$0, EOY=($30,000-$24,128)*0.12=$704.64
                "s77_case": {
                    "age": {"2027": 28},
                    "employment_income": {"2027": 15_000},
                    "investment_income": {"2027": 15_000},
                    "has_student_loan": {"2027": True},
                },
                # Schedule 3 loss ring-fencing: $30,000 investment + -$5,000 business loss -> ANI = $30,000 -> EOY = $704.64!
                "sch3_loss_case": {
                    "age": {"2027": 30},
                    "investment_income": {"2027": 30_000},
                    "self_employment_income": {"2027": -5_000},
                    "has_student_loan": {"2027": True},
                },
                # s 72(a)(i): ANI = $499.99 (< $500) -> EOY = $0
                "below_500_ani": {
                    "age": {"2027": 28},
                    "employment_income": {"2027": 50_000},
                    "investment_income": {"2027": 499.99},
                    "has_student_loan": {"2027": True},
                },
                # s 72(a)(ii): combined = $24,627.99 (< $24,128 + $500 = $24,628) -> EOY = $0
                "below_500_excess": {
                    "age": {"2027": 28},
                    "investment_income": {"2027": 24_627.99},
                    "has_student_loan": {"2027": True},
                },
                # s 72(a)(ii): combined = $24,628 exact -> EOY = $60.00
                "at_500_excess": {
                    "age": {"2027": 28},
                    "investment_income": {"2027": 24_628.00},
                    "has_student_loan": {"2027": True},
                },
                # s 72(b): new borrower exempt from EOY
                "new_borrower": {
                    "age": {"2027": 20},
                    "investment_income": {"2027": 35_000},
                    "has_student_loan": {"2027": True},
                    "student_loan_is_new_borrower": {"2027": True},
                },
            }
        }
    )
    eoy = sim.calculate("student_loan_end_of_year_repayment_obligation", 2027)
    total = sim.calculate("student_loan_repayment", 2027)
    assert eoy[0] == pytest.approx(120.0, abs=0.01)
    assert total[0] == pytest.approx(3_104.64 + 120.0, abs=0.01)
    assert eoy[1] == pytest.approx(704.64, abs=0.01)
    assert total[1] == pytest.approx(704.64, abs=0.01)
    assert eoy[2] == pytest.approx(704.64, abs=0.01)
    assert eoy[3] == pytest.approx(0.0)
    assert eoy[4] == pytest.approx(0.0)
    assert eoy[5] == pytest.approx(60.0, abs=0.01)
    assert eoy[6] == pytest.approx(0.0)


def test_student_loan_sparse_inputs_period_isolation_cent_consistency_and_validation():
    # 1. Sparse inputs are strictly period-specific and independent of other simulated people!
    sim_alone = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2026": 26, "2027": 27},
                    "employment_income": {"2026": 50_000, "2027": 50_000},
                    "has_student_loan": {"2026": True, "2027": True},
                    "student_loan_balance": {"2026": 1_500},
                }
            }
        }
    )
    sim_pair = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2026": 26, "2027": 27},
                    "employment_income": {"2026": 50_000, "2027": 50_000},
                    "has_student_loan": {"2026": True, "2027": True},
                    "student_loan_balance": {"2026": 1_500},
                },
                "p2": {
                    "age": {"2026": 26, "2027": 27},
                    "employment_income": {"2026": 50_000, "2027": 50_000},
                    "has_student_loan": {"2026": True, "2027": True},
                    "student_loan_balance": {"2027": 500},
                },
            }
        }
    )
    assert sim_alone.calculate("student_loan_repayment", 2026)[0] == pytest.approx(
        1_500.0
    )
    assert sim_alone.calculate("student_loan_repayment", 2027)[0] == pytest.approx(
        sim_pair.calculate("student_loan_repayment", 2027)[0], abs=0.01
    )
    assert sim_pair.calculate("student_loan_repayment", 2027)[1] == pytest.approx(500.0)

    # 2. Cent consistency between fallback and override ($58,262.21 -> $4,096.1052 -> exact match).
    sim_cents = _sim(
        {
            "people": {
                "via_fallback": {
                    "age": {"2027": 30},
                    "investment_income": {"2027": 58_262.21},
                    "has_student_loan": {"2027": True},
                },
                "via_override": {
                    "age": {"2027": 30},
                    "student_loan_adjusted_net_income": {"2027": 58_262.21},
                    "has_student_loan": {"2027": True},
                },
            }
        }
    )
    res_cents = sim_cents.calculate("student_loan_repayment", 2027)
    assert res_cents[0] == pytest.approx(res_cents[1], abs=1e-4)
    assert res_cents[0] == pytest.approx((58_262.21 - 24_128.0) * 0.12, abs=0.01)

    # 3. Negative non-sentinel overrides raise ValueError unconditionally.
    for field in ("student_loan_balance", "student_loan_adjusted_net_income"):
        sim_bad = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 25},
                        "has_student_loan": {"2027": False},
                        field: {"2027": -100.0},
                    }
                }
            }
        )
        with pytest.raises(ValueError, match=field):
            sim_bad.calculate("student_loan_repayment", 2027)

    # 4. +inf income with finite balance returns cap; +inf without cap returns 0.
    sim_inf = _sim(
        {
            "people": {
                "capped": {
                    "age": {"2027": 25},
                    "has_student_loan": {"2027": True},
                    "student_loan_adjusted_net_income": {"2027": np.inf},
                    "student_loan_balance": {"2027": 2_000.0},
                },
                "uncapped": {
                    "age": {"2027": 25},
                    "has_student_loan": {"2027": True},
                    "student_loan_adjusted_net_income": {"2027": np.inf},
                },
            }
        }
    )
    inf_res = sim_inf.calculate("student_loan_repayment", 2027)
    assert inf_res[0] == pytest.approx(2_000.0, abs=0.01)
    assert inf_res[1] == pytest.approx(0.0)
