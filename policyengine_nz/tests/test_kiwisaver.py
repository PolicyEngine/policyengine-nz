"""Tests for KiwiSaver employee, employer, and government contributions."""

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
    ("period", "expected_rate"),
    [
        (2025, 0.03),
        ("year:2024-04", 0.03),
        (2026, 0.03),
        ("year:2025-04", 0.03),
        (2027, 0.035),
        ("year:2026-04", 0.035),
        (2029, 0.04),
        ("year:2028-04", 0.04),
    ],
)
def test_kiwisaver_default_employee_and_employer_rate_step_ups(period, expected_rate):
    sim = _sim(
        {
            "people": {
                "worker": {
                    "age": {period: 30},
                    "employment_income": {period: 100_000},
                    "kiwisaver_member": {period: True},
                }
            }
        }
    )
    expected = 100_000.0 * expected_rate
    assert sim.calculate("kiwisaver_employee_contribution", period)[0] == pytest.approx(
        expected, abs=0.01
    )
    assert sim.calculate("kiwisaver_employer_contribution", period)[0] == pytest.approx(
        expected, abs=0.01
    )


def test_kiwisaver_elective_rate_reduction_consistency_pre_2009_and_offsets():
    sim = _sim(
        {
            "people": {
                "elective_8pct": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.08},
                },
                "elective_8pct_revokes_reduction": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.08},
                    "kiwisaver_has_rate_reduction": {"2027": True},
                    "kiwisaver_employer_uses_rate_reduction": {"2027": True},
                },
                "reduced_employee_only": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_has_rate_reduction": {"2027": True},
                },
                "reduced_both": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_has_rate_reduction": {"2027": True},
                    "kiwisaver_employer_uses_rate_reduction": {"2027": True},
                },
                "employer_offset_1000": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employer_qualifying_offset": {"2027": 1_000},
                },
                "pre_2009_default": {
                    "age": {"2027": 45},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_pre_2009_member": {"2027": True},
                },
                "employer_exempt": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employer_exempt": {"2027": True},
                },
            }
        }
    )
    emp = sim.calculate("kiwisaver_employee_contribution", 2027)
    er = sim.calculate("kiwisaver_employer_contribution", 2027)
    assert emp[0] == pytest.approx(6_400.0, abs=0.01)
    assert er[0] == pytest.approx(2_800.0, abs=0.01)
    # Elective 8% revokes subpart 3B reduction -> employer stays at 3.5% ($2,800)
    assert emp[1] == pytest.approx(6_400.0, abs=0.01)
    assert er[1] == pytest.approx(2_800.0, abs=0.01)
    # Employee reduction only: 3% ($2,400), employer 3.5% ($2,800)
    assert emp[2] == pytest.approx(2_400.0, abs=0.01)
    assert er[2] == pytest.approx(2_800.0, abs=0.01)
    # Both reduced: 3% ($2,400) / 3% ($2,400)
    assert emp[3] == pytest.approx(2_400.0, abs=0.01)
    assert er[3] == pytest.approx(2_400.0, abs=0.01)
    # $1,000 qualifying offset under s 101D(3): $2,800 - $1,000 = $1,800
    assert er[4] == pytest.approx(1_800.0, abs=0.01)
    # Pre-April 2009 starter gets 4% employee default ($3,200) through March 2028
    assert emp[5] == pytest.approx(3_200.0, abs=0.01)
    assert er[5] == pytest.approx(2_800.0, abs=0.01)
    # Exempt employer pays $0
    assert er[6] == pytest.approx(0.0)


def test_kiwisaver_period_specific_inputs_do_not_carry_forward():
    # Rate reduction and voluntary payment entered for 2027 must NOT carry into 2029!
    sim = _sim(
        {
            "people": {
                "worker": {
                    "age": {"2027": 35, "2029": 37},
                    "employment_income": {"2027": 80_000, "2029": 80_000},
                    "kiwisaver_member": {"2027": True, "2029": True},
                    "kiwisaver_has_rate_reduction": {"2027": True},
                    "kiwisaver_employer_uses_rate_reduction": {"2027": True},
                },
                "vol_saver": {
                    "age": {"2027": 35, "2029": 37},
                    "kiwisaver_member": {"2027": True, "2029": True},
                    "kiwisaver_voluntary_contribution": {"2027": 800},
                },
            }
        }
    )
    assert sim.calculate("kiwisaver_employee_contribution", 2027)[0] == pytest.approx(
        2_400.0, abs=0.01
    )
    assert sim.calculate("kiwisaver_employer_contribution", 2027)[0] == pytest.approx(
        2_400.0, abs=0.01
    )
    # In 2029, both revert to 4% statutory minimum ($3,200).
    assert sim.calculate("kiwisaver_employee_contribution", 2029)[0] == pytest.approx(
        3_200.0, abs=0.01
    )
    assert sim.calculate("kiwisaver_employer_contribution", 2029)[0] == pytest.approx(
        3_200.0, abs=0.01
    )
    # One-off $800 voluntary payment in 2027 yields $200 in 2027 and $0 in 2029.
    assert sim.calculate("kiwisaver_government_contribution", 2027)[1] == pytest.approx(
        200.0, abs=0.01
    )
    assert sim.calculate("kiwisaver_government_contribution", 2029)[1] == pytest.approx(
        0.0
    )


def test_kiwisaver_july_june_payroll_crossing_proration_and_savings_suspension():
    # 1. Worker earning $28,000 evenly across 2025-26 & 2026-27:
    #    July 2025-June 2026 credit year has 9 months at 3% ($630) + 3 months at 3.5% ($245) = $875
    #    25% match = $218.75 (for both bare 2026 and year:2025-04).
    for period in (2026, "year:2025-04"):
        sim_cross = _sim(
            {
                "people": {
                    "worker": {
                        "age": {period: 30},
                        "employment_income": {period: 28_000},
                        "kiwisaver_member": {period: True},
                    }
                }
            }
        )
        assert sim_cross.calculate("kiwisaver_government_contribution", period)[
            0
        ] == pytest.approx(218.75, abs=0.01)

    # 2. Turns 16 on 1 Jan 2026 -> 181 eligible days out of 365 -> cap = $260.72 * 181/365 = $129.29.
    # 3. Member on savings suspension: $0 employee/employer payroll deductions, STILL gets match on voluntary payment!
    sim_mixed = _sim(
        {
            "people": {
                "turns_16_jan1": {
                    "age": {"2026": 16},
                    "kiwisaver_member": {"2026": True},
                    "kiwisaver_voluntary_contribution": {"2026": 1_100},
                    "kiwisaver_mtc_eligible_days": {"2026": 181},
                },
                "suspended_with_vol": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 60_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_on_savings_suspension": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 800},
                },
            }
        }
    )
    assert sim_mixed.calculate("kiwisaver_government_contribution", 2026)[
        0
    ] == pytest.approx(129.29, abs=0.005)
    assert sim_mixed.calculate("kiwisaver_employee_contribution", 2027)[
        1
    ] == pytest.approx(0.0)
    assert sim_mixed.calculate("kiwisaver_employer_contribution", 2027)[
        1
    ] == pytest.approx(0.0)
    assert sim_mixed.calculate("kiwisaver_government_contribution", 2027)[
        1
    ] == pytest.approx(200.0, abs=0.01)


def test_kiwisaver_mk2b_prior_year_rule_pre_2025_bypass_and_exact_cent_boundaries():
    # 1. Pre-July 2025 bypasses income check even with +inf taxable income.
    sim_pre25 = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 40},
                    "taxable_income": {"2025": np.inf},
                    "kiwisaver_member": {"2025": True},
                    "kiwisaver_voluntary_contribution": {"2025": 500},
                }
            }
        }
    )
    assert sim_pre25.calculate("kiwisaver_government_contribution", 2025)[
        0
    ] == pytest.approx(250.0, abs=0.01)

    # 2. MK 2B(2)(b): required filer missed 30 June -> $190k in 2025-26, $100k in 2024-25 -> ELIGIBLE!
    sim_missed = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 39, "2026": 40},
                    "employment_income": {"2025": 100_000, "2026": 190_000},
                    "kiwisaver_member": {"2025": True, "2026": True},
                    "kiwisaver_missed_filing_deadline": {"2026": True},
                }
            }
        }
    )
    assert sim_missed.calculate("kiwisaver_government_contribution", 2026)[
        0
    ] == pytest.approx(260.72, abs=0.005)

    # 3. Exact cent boundaries (within Core's float32 single-component cent range <$131,072):
    #    - $1,042.86 voluntary -> $260.72 (NOT $260.71!)
    #    - $120,000.04 + $59,999.96 = $180,000.00 -> ELIGIBLE ($260.72)
    #    - $120,000.04 + $59,999.97 = $180,000.01 -> INELIGIBLE ($0.00)
    sim_cents = _sim(
        {
            "people": {
                "exact_vol": {
                    "age": {"2027": 40},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
                "at_180k_split": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 120_000.04},
                    "investment_income": {"2027": 59_999.96},
                    "kiwisaver_member": {"2027": True},
                },
                "over_180k_split": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 120_000.04},
                    "investment_income": {"2027": 59_999.97},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    gov = sim_cents.calculate("kiwisaver_government_contribution", 2027)
    assert gov[0] == pytest.approx(260.72, abs=1e-4)
    assert gov[1] == pytest.approx(260.72, abs=1e-4)
    assert gov[2] == pytest.approx(0.0)


def test_kiwisaver_age_eligibility_before_and_after_budget_2025():
    for period, exp_emp, exp_er, exp_gov in [
        (2025, 1_200.0, 0.0, 0.0),
        (2026, 1_200.0, 0.0, 260.72),
        ("year:2025-04", 1_200.0, 0.0, 260.72),
        (2027, 1_400.0, 1_400.0, 260.72),
        ("year:2026-04", 1_400.0, 1_400.0, 260.72),
    ]:
        sim = _sim(
            {
                "people": {
                    "teen": {
                        "age": {period: 17},
                        "employment_income": {period: 40_000},
                        "kiwisaver_member": {period: True},
                    }
                }
            }
        )
        assert sim.calculate("kiwisaver_employee_contribution", period)[
            0
        ] == pytest.approx(exp_emp, abs=0.01)
        assert sim.calculate("kiwisaver_employer_contribution", period)[
            0
        ] == pytest.approx(exp_er, abs=0.01)
        assert sim.calculate("kiwisaver_government_contribution", period)[
            0
        ] == pytest.approx(exp_gov, abs=0.01)


def test_kiwisaver_validation_population_consistency_and_inf_override():
    # Invalid rate raises even when the sole record is a non-member (population-consistent).
    for bad_rate in (-0.05, 0.02, 0.03, 1.5, np.inf):
        sim_bad = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 30},
                        "employment_income": {"2027": 50_000},
                        "kiwisaver_member": {"2027": False},
                        "kiwisaver_employee_rate": {"2027": bad_rate},
                    }
                }
            }
        )
        with pytest.raises(ValueError, match="kiwisaver_employee_rate"):
            sim_bad.calculate("kiwisaver_employee_contribution", 2027)

    # Negative voluntary contribution raises even for a non-member alone.
    sim_bad_vol = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": False},
                    "kiwisaver_voluntary_contribution": {"2027": -10.0},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="kiwisaver_voluntary_contribution"):
        sim_bad_vol.calculate("kiwisaver_government_contribution", 2027)

    # +inf direct employee contribution override must NOT earn the government cap!
    sim_inf_emp = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_contribution": {"2027": np.inf},
                }
            }
        }
    )
    assert sim_inf_emp.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)


def test_kiwisaver_sol_r2_cross_year_multi_person_turn_65_leap_reform_and_canonical_rate():
    from policyengine_core.reforms import Reform

    # 1. April-June payroll uses next year's inputs when supplied:
    #    $28,000 wages in both years, 3% reduction ending March 2027 ->
    #    0.75 * $28k * 3% + 0.25 * $28k * 3.5% = $875 -> 25% = $218.75.
    for p1, p2 in ((2027, 2028), ("year:2026-04", "year:2027-04")):
        sim_apr = _sim(
            {
                "people": {
                    "worker": {
                        "age": {p1: 30, p2: 31},
                        "employment_income": {p1: 28_000, p2: 28_000},
                        "kiwisaver_member": {p1: True, p2: True},
                        "kiwisaver_has_rate_reduction": {p1: True},
                    }
                }
            }
        )
        assert sim_apr.calculate("kiwisaver_government_contribution", p1)[
            0
        ] == pytest.approx(218.75, abs=0.005)

    # 2. Explicit employee contribution override & taxable_income override follow Core semantics:
    sim_emp_ov = _sim(
        {
            "people": {
                "override_1000": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_contribution": {"2027": 1_000},
                }
            }
        }
    )
    assert sim_emp_ov.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(250.0, abs=0.01)

    sim_inc_ov = _sim(
        {
            "people": {
                "override_50k": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                }
            }
        }
    )
    assert sim_inc_ov.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(260.72, abs=1e-4)

    # Invalid elective rate still raises even if another person supplies payroll override.
    sim_bad_with_ov = _sim(
        {
            "people": {
                "bad": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.02},
                },
                "ov": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_contribution": {"2027": 1_000},
                },
            }
        }
    )
    with pytest.raises(ValueError, match="kiwisaver_employee_rate"):
        sim_bad_with_ov.calculate("kiwisaver_government_contribution", 2027)

    # 3. Turning 65 mid-year with explicit kiwisaver_employer_eligible_share=0.5 -> $1,400.
    sim_65 = _sim(
        {
            "people": {
                "turning_65": {
                    "age": {"2027": 65},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employer_eligible_share": {"2027": 0.5},
                }
            }
        }
    )
    assert sim_65.calculate("kiwisaver_employer_contribution", 2027)[
        0
    ] == pytest.approx(1_400.0, abs=0.01)

    # 4. Leap year (July 2027-June 2028) prorates by 365 under s MK 4(4) -> $129.29,
    #    and fractional days raise ValueError.
    sim_leap = _sim(
        {
            "people": {
                "p": {
                    "age": {"2028": 30},
                    "kiwisaver_member": {"2028": True},
                    "kiwisaver_voluntary_contribution": {"2028": 1_100},
                    "kiwisaver_mtc_eligible_days": {"2028": 181},
                }
            }
        }
    )
    assert sim_leap.calculate("kiwisaver_government_contribution", 2028)[
        0
    ] == pytest.approx(129.29, abs=1e-4)

    sim_frac_days = _sim(
        {
            "people": {
                "p": {
                    "age": {"2028": 30},
                    "kiwisaver_member": {"2028": True},
                    "kiwisaver_mtc_eligible_days": {"2028": 181.5},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="kiwisaver_mtc_eligible_days"):
        sim_frac_days.calculate("kiwisaver_government_contribution", 2028)

    # 5. Reform to taxable_income ($150k -> $190k) is respected ($0 credit),
    #    and exact float64 recovery fixes both float32-ULP threshold examples.
    class _RaiseTaxable(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                def formula(person, period, parameters):
                    return person("employment_income", period) + 40_000.0

            self.update_variable(taxable_income)

    reformed_sys = _RaiseTaxable(NewZealandTaxBenefitSystem())
    sim_ref = Simulation(
        tax_benefit_system=reformed_sys,
        situation={
            "people": {
                "p": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 150_000},
                    "kiwisaver_member": {"2027": True},
                }
            }
        },
    )
    assert sim_ref.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)

    sim_exact = _sim(
        {
            "people": {
                "exact_180k": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 131_000.04},
                    "investment_income": {"2027": 48_999.96},
                    "kiwisaver_member": {"2027": True},
                },
                "over_180k": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 131_000.00},
                    "investment_income": {"2027": 49_000.02},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    gov_exact = sim_exact.calculate("kiwisaver_government_contribution", 2027)
    assert gov_exact[0] == pytest.approx(260.72, abs=1e-4)
    assert gov_exact[1] == pytest.approx(0.0)

    # 6. Nearby elective rate within tolerance snaps to canonical 3.5% ($2,800.00).
    sim_snap = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 80_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.0350005},
                }
            }
        }
    )
    assert sim_snap.calculate("kiwisaver_employee_contribution", 2027)[
        0
    ] == pytest.approx(2_800.00, abs=1e-4)


def test_kiwisaver_sol_r3_april_joiner_q4_isolation_null_set_input_reform_override_cents_and_days():
    from policyengine_core.reforms import Reform

    # 1. April joiner: joins 1 April (next year), $20k wages, 91 eligible days -> $43.75 in both period formats!
    for p1, p2 in ((2027, 2028), ("year:2026-04", "year:2027-04")):
        sim_join = _sim(
            {
                "people": {
                    "joiner": {
                        "age": {p1: 30, p2: 31},
                        "kiwisaver_member": {p1: False, p2: True},
                        "employment_income": {p2: 20_000},
                        "kiwisaver_mtc_eligible_days": {p1: 91},
                    }
                }
            }
        )
        assert sim_join.calculate("kiwisaver_government_contribution", p1)[
            0
        ] == pytest.approx(43.75, abs=0.005)

    # 2. Non-payroll next-year input (investment_income) does NOT trigger Q4 payroll branch.
    sim_q4_alone = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "investment_income": {"2028": 500},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_has_rate_reduction": {"2027": True},
                }
            }
        }
    )
    assert sim_q4_alone.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(210.0, abs=0.01)

    # 3. Branch set_input updates employee contribution cleanly.
    sim_upd = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_contribution": {"2027": 1_000},
                },
            }
        }
    )
    branch_emp = sim_upd.get_branch("emp_upd")
    branch_emp.set_input("kiwisaver_employee_contribution", 2027, [800.0, 1_000.0])
    gov_upd = branch_emp.calculate("kiwisaver_government_contribution", 2027)
    assert gov_upd[0] == pytest.approx(200.0, abs=0.01)
    assert gov_upd[1] == pytest.approx(250.0, abs=0.01)

    # 4. Reform on taxable_income is respected cleanly ($190k -> $0 credit).
    class _BumpTaxable(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                def formula(person, period, parameters):
                    return person("employment_income", period) + 10_000.0

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_ref = Simulation(
        tax_benefit_system=_BumpTaxable(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "reformed": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 180_000},
                    "kiwisaver_member": {"2027": True},
                }
            }
        },
    )
    assert sim_ref.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)

    # 5. Exact 3-component cent sum: $51,565.86 + $92,127.10 + $36,307.04 = $180,000.00 -> $260.72!
    sim_3comp = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 51_565.86},
                    "self_employment_income": {"2027": 92_127.10},
                    "investment_income": {"2027": 36_307.04},
                    "kiwisaver_member": {"2027": True},
                }
            }
        }
    )
    assert sim_3comp.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(260.72, abs=1e-4)

    # 6. Representable fractional and out-of-range day counts raise ValueError.
    for bad_days in (0.0000005, 181.5, -2.0, 367.0):
        sim_bd = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 30},
                        "kiwisaver_member": {"2027": True},
                        "kiwisaver_mtc_eligible_days": {"2027": bad_days},
                    }
                }
            }
        )
        with pytest.raises(ValueError, match="kiwisaver_mtc_eligible_days"):
            sim_bd.calculate("kiwisaver_government_contribution", 2027)


def test_kiwisaver_sol_r4_r5_core_native_q4_age_reforms_and_scalars():
    from policyengine_core.reforms import Reform

    # 1. Future age entry (2028: 31) does NOT trigger next-year Q4 payroll branch -> keeps $245.
    sim_future_age = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 30, "2028": 31},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                }
            }
        }
    )
    assert sim_future_age.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 2. April joiner via branch.set_input receives $43.75.
    sim_join = _sim(
        {
            "people": {
                "a": {
                    "age": {"2026": 30},
                    "employment_income": {"2026": 20_000, "2027": 20_000},
                    "kiwisaver_member": {"2026": True},
                },
                "b": {
                    "age": {"2026": 30},
                    "kiwisaver_member": {"2026": False},
                },
            }
        }
    )
    br = sim_join.get_branch("april_joiner")
    br.set_input("employment_income", 2027, [20_000.0, 20_000.0])
    br.set_input("kiwisaver_member", 2027, [True, True])
    assert br.calculate("kiwisaver_government_contribution", 2026)[1] == pytest.approx(
        43.75, abs=1e-4
    )

    # 3. Cached branch recalculates cleanly after branch.set_input employee contribution update.
    sim_cache = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    br_cache = sim_cache.get_branch("override_zero")
    assert br_cache.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)
    br_cache.set_input("kiwisaver_employee_contribution", 2027, [0.0, 500.0])
    assert list(
        br_cache.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 125.0], abs=1e-4)

    # 4. Scalar inputs with default_input_period="2027" work identically to dated dicts.
    sim_scalar = Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation={
            "people": {
                "a": {
                    "age": 30,
                    "employment_income": 28_000,
                    "kiwisaver_member": True,
                    "kiwisaver_employee_contribution": 0,
                },
                "b": {
                    "age": 30,
                    "employment_income": 28_000,
                    "kiwisaver_member": True,
                    "kiwisaver_employee_contribution": {"2027": 500},
                },
            }
        },
        default_input_period="2027",
    )
    assert list(
        sim_scalar.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 125.0], abs=1e-4)

    # 5. Reform with defined_for + 2-arg formula is respected natively ($0 taxable -> $245).
    class _DefinedForTaxableReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "is_sole_parent"

                def formula(person, period):
                    return person("employment_income", period) + 180_000.0

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_df = Simulation(
        tax_benefit_system=_DefinedForTaxableReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                }
            }
        },
    )
    assert sim_df.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)


def test_kiwisaver_sol_r6_mixed_overrides_q4_and_carried_membership():
    from policyengine_core.reforms import Reform

    # 1. Mixed taxable_income override: A ($200k wages) gets $0 alongside B (taxable_income=50k),
    #    and a 2-arg reform (+ defined_for) runs cleanly for A alongside B's explicit $50k.
    sit_ti_mix = {
        "people": {
            "a": {
                "age": {"2027": 40},
                "employment_income": {"2027": 200_000},
                "kiwisaver_member": {"2027": True},
            },
            "b": {
                "age": {"2027": 40},
                "taxable_income": {"2027": 50_000},
                "kiwisaver_member": {"2027": True},
                "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
            },
        }
    }
    gov_ti = _sim(sit_ti_mix).calculate("kiwisaver_government_contribution", 2027)
    assert gov_ti[0] == pytest.approx(0.0)
    assert gov_ti[1] == pytest.approx(260.72, abs=1e-4)

    class _TwoArgBumpReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                def formula(person, period):
                    return person("employment_income", period) + 10_000.0

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_2arg_mix = Simulation(
        tax_benefit_system=_TwoArgBumpReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 180_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 40},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        },
    )
    gov_2arg = sim_2arg_mix.calculate("kiwisaver_government_contribution", 2027)
    assert gov_2arg[0] == pytest.approx(0.0)
    assert gov_2arg[1] == pytest.approx(260.72, abs=1e-4)

    class _DefinedForMixedReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "is_sole_parent"

                def formula(person, period):
                    return person("employment_income", period) + 180_000.0

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_df_mix = Simulation(
        tax_benefit_system=_DefinedForMixedReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        },
    )
    gov_df_mix = sim_df_mix.calculate("kiwisaver_government_contribution", 2027)
    assert gov_df_mix[0] == pytest.approx(245.0, abs=1e-4)
    assert gov_df_mix[1] == pytest.approx(260.72, abs=1e-4)

    # 2. Mixed employee contribution override preserves A's $245 alongside B's $500 override -> [245, 125].
    sit_emp_mix = {
        "people": {
            "a": {
                "age": {"2027": 30},
                "employment_income": {"2027": 28_000},
                "kiwisaver_member": {"2027": True},
            },
            "b": {
                "age": {"2027": 30},
                "kiwisaver_member": {"2027": True},
                "kiwisaver_employee_contribution": {"2027": 500},
            },
        }
    }
    assert list(
        _sim(sit_emp_mix).calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 125.0], abs=1e-4)

    # 3. Another person's 2028 employment_income does NOT drop A's 2027 wage override ($245).
    sim_q4_iso = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                },
                "b": {
                    "age": {"2027": 30},
                    "employment_income": {"2028": 40_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    assert sim_q4_iso.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 4. Carried 2025 membership for A is isolated from B's explicit 2026 kiwisaver_member=False ($218.75).
    sim_carry = _sim(
        {
            "people": {
                "a": {
                    "age": {"2026": 30},
                    "employment_income": {"2026": 28_000},
                    "kiwisaver_member": {"2025": True},
                },
                "b": {
                    "age": {"2026": 30},
                    "kiwisaver_member": {"2026": False},
                },
            }
        }
    )
    assert sim_carry.calculate("kiwisaver_government_contribution", 2026)[
        0
    ] == pytest.approx(218.75, abs=1e-4)


def test_kiwisaver_sol_r7_unrelated_set_input_defined_for_carry_warm_branch_alias_and_q4_override():
    from policyengine_core.reforms import Reform

    # 1. Unrelated set_input("age", ...) + drop_computed_arrays() preserves mixed overrides & Q4.
    sim_ti = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 200_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 40},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        }
    )
    sim_ti.set_input("age", 2027, [40, 40])
    sim_ti.drop_computed_arrays()
    assert list(
        sim_ti.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 260.72], abs=1e-4)

    sim_emp = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_contribution": {"2027": 500},
                },
            }
        }
    )
    sim_emp.set_input("age", 2027, [30, 30])
    sim_emp.drop_computed_arrays()
    assert list(
        sim_emp.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 125.0], abs=1e-4)

    # 2. Mixed defined_for reform matches Core (> 0, not bool) when investment_income = -1.
    class _NegDefinedForReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "investment_income"

                def formula(person, period):
                    return person("employment_income", period) + 180_000.0

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_neg_df = Simulation(
        tax_benefit_system=_NegDefinedForReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "investment_income": {"2027": -1.0},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        },
    )
    assert list(
        sim_neg_df.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 260.72], abs=1e-4)

    # 3. Carry-forward works when everyone omits the requested year (A 2025 True, B 2026 False -> 2027).
    sim_carry_2027 = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2025": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2026": False},
                },
            }
        }
    )
    assert sim_carry_2027.calculate("kiwisaver_employee_contribution", 2027)[
        0
    ] == pytest.approx(980.0, abs=1e-4)
    assert sim_carry_2027.calculate("kiwisaver_employer_contribution", 2027)[
        0
    ] == pytest.approx(980.0, abs=1e-4)
    assert sim_carry_2027.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 4. Wages in payroll and taxable_income stay consistent when B supplies 2027 wages.
    sim_wage_cons = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 40},
                    "employment_income": {"2026": 200_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    assert sim_wage_cons.calculate("kiwisaver_employee_contribution", 2027)[
        0
    ] == pytest.approx(0.0)
    assert sim_wage_cons.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)

    # 5a. Warm branch setting mixed employee override to [0, 500] invalidates cached [245, 125] -> [0, 125].
    br_emp = sim_emp.get_branch("warm_emp_zero")
    assert list(
        br_emp.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 125.0], abs=1e-4)
    br_emp.set_input("kiwisaver_employee_contribution", 2027, [0.0, 500.0])
    assert list(
        br_emp.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 125.0], abs=1e-4)

    # 5b. Warm branch inserting previously absent 2026 membership invalidates cached 2027 credit.
    sim_absent_2026 = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2025": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": False},
                },
            }
        }
    )
    br_mem = sim_absent_2026.get_branch("insert_2026")
    assert br_mem.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)
    br_mem.set_input("kiwisaver_member", 2026, [False, False])
    assert br_mem.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)

    # 6. Accepted 12-month period alias preserves per-person override tracking.
    sim_alias = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 200_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 40},
                    "taxable_income": {"month:2027-01:12": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        }
    )
    assert list(
        sim_alias.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 260.72], abs=1e-4)

    # 7. Next-year employee-contribution override supplies Q4 (0.25 * override) cleanly.
    sim_q4_ov = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                    "kiwisaver_employee_contribution": {"2028": 980.0},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                    "kiwisaver_employee_contribution": {"2028": 2_000.0},
                },
                "c": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                },
            }
        }
    )
    assert list(
        sim_q4_ov.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 260.72, 245.0], abs=1e-4)

    # 8. Explicit -0.0 / "-0.0", warm-branch [-0.0, 500], 12-month alias axes, and formula-free default.
    for neg_zero in (-0.0, "-0.0"):
        sim_nz_emp = _sim(
            {
                "people": {
                    "a": {
                        "age": {"2027": 30},
                        "employment_income": {"2027": 28_000},
                        "kiwisaver_member": {"2027": True},
                        "kiwisaver_employee_contribution": {"2027": neg_zero},
                    },
                    "b": {
                        "age": {"2027": 30},
                        "kiwisaver_member": {"2027": True},
                        "kiwisaver_employee_contribution": {"2027": 500},
                    },
                }
            }
        )
        assert list(
            sim_nz_emp.calculate("kiwisaver_government_contribution", 2027)
        ) == pytest.approx([0.0, 125.0], abs=1e-4)

    br_nz = sim_emp.get_branch("warm_emp_neg_zero")
    assert list(
        br_nz.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 125.0], abs=1e-4)
    br_nz.set_input("kiwisaver_employee_contribution", 2027, [-0.0, 500.0])
    assert list(
        br_nz.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 125.0], abs=1e-4)

    from policyengine_nz.model_api import YEAR, Person, Variable

    class _FormulaFreeDefaultReform(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR
                default_value = 200_000.0
                label = "Taxable income"

            self.replace_variable(taxable_income)

    sim_ff = Simulation(
        tax_benefit_system=_FormulaFreeDefaultReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_voluntary_contribution": {"2027": 1_042.86},
                },
            }
        },
    )
    assert list(
        sim_ff.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 260.72], abs=1e-4)
    assert list(sim_ff.calculate("taxable_income", 2027)) == pytest.approx(
        [200_000.0, 50_000.0], abs=0.01
    )
    assert sim_ff.calculate("income_tax", 2027)[1] == pytest.approx(7_658.0, abs=0.01)


def test_kiwisaver_sol_r8_2022_override_aliases_warm_reapply_q4_resets_wages_and_member_reform():
    from policyengine_core.reforms import Reform

    # 1. Pre-April-2022 partial employee override ($500) is preserved in public calculate().
    sim_2022 = _sim(
        {
            "people": {
                "a": {"age": {"2022": 30}},
                "b": {
                    "age": {"2022": 30},
                    "kiwisaver_employee_contribution": {"2022": 500.0},
                },
            }
        }
    )
    assert list(
        sim_2022.calculate("kiwisaver_employee_contribution", 2022)
    ) == pytest.approx([0.0, 500.0], abs=1e-4)

    # 2. Equivalent annual keys ("month:2027-01:12" + "year:2027") and trailing null alias stay intact.
    sim_equiv = _sim(
        {
            "people": {
                "b": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 28_000},
                    "taxable_income": {
                        "month:2027-01:12": 200_000,
                        "2027": None,
                    },
                    "kiwisaver_member": {"2027": True},
                },
                "a": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 28_000},
                    "taxable_income": {"year:2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    assert list(
        sim_equiv.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([0.0, 245.0], abs=1e-4)

    # 3a. Warm branch: write 2026 [False, False] -> $0, then write 2027 [True, False] -> $245 immediately!
    sim_reapply = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2025": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": False},
                },
            }
        }
    )
    br_re = sim_reapply.get_branch("reapply")
    br_re.set_input("kiwisaver_member", 2026, [False, False])
    assert br_re.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)
    br_re.set_input("kiwisaver_member", 2027, [True, False])
    assert br_re.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 3b. Default simulation changed-value write on employment_income clears obsolete mask after drop.
    sim_def_w = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_gross_salary_or_wages": {"2027": 28_000},
                },
                "b": {
                    "age": {"2027": 30},
                    "employment_income": {"2028": 40_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        }
    )
    sim_def_w.set_input("employment_income", 2028, [80_000.0, 40_000.0])
    sim_def_w.drop_computed_arrays()
    # Q1-Q3: 0.75 * 28000 * 3.5% = 735; Q4: 0.25 * 80000 * 3.5% = 700 -> total 1435 -> capped $260.72
    assert sim_def_w.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(260.72, abs=1e-4)

    # 4. Q4 honors explicit payroll resets (kiwisaver_on_savings_suspension={2028: False} -> $61.25;
    #    kiwisaver_employee_rate={2028: -1} resets elective 4% back to 3.5% in Q4).
    sim_resume = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_on_savings_suspension": {"2027": True, "2028": False},
                }
            }
        }
    )
    assert sim_resume.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(61.25, abs=1e-4)

    sim_rate_reset = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.04, "2028": -1.0},
                }
            }
        }
    )
    # Q1-Q3: 0.75 * 28000 * 4% = 840; Q4: 0.25 * 28000 * 3.5% = 245 -> total 1085 -> capped $260.72
    # vs staying at 4% all year (1120 -> capped $260.72); test at $20,000 wages:
    # Q1-Q3: 0.75 * 20000 * 4% = 600; Q4: 0.25 * 20000 * 3.5% = 175 -> 775 * 0.25 = $193.75 (vs $200.00).
    sim_rate_reset_20k = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 20_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2027": 0.04, "2028": -1.0},
                }
            }
        }
    )
    assert sim_rate_reset_20k.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(193.75, abs=1e-4)
    assert sim_rate_reset.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(260.72, abs=1e-4)

    # 5. Another person's 2028 wages do NOT erase A's carried 2027 wages in Q4 ($253.75).
    sim_q4_wages = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                    "kiwisaver_employee_rate": {"2028": 0.04},
                },
                "b": {
                    "age": {"2027": 30},
                    "employment_income": {"2028": 50_000},
                },
            }
        }
    )
    assert sim_q4_wages.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(253.75, abs=1e-4)

    # 6. Membership formula supplied by a reform (age >= 18) works across all three contributions.
    class _AutoEnrollReform(Reform):
        def apply(self):
            class kiwisaver_member(self.variables["kiwisaver_member"].__class__):
                def formula(person, period):
                    return person("age", period) >= 18

            self.update_variable(kiwisaver_member)

    sim_auto = Simulation(
        tax_benefit_system=_AutoEnrollReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 28_000},
                }
            }
        },
    )
    assert sim_auto.calculate("kiwisaver_employee_contribution", 2027)[
        0
    ] == pytest.approx(980.0, abs=1e-4)
    assert sim_auto.calculate("kiwisaver_employer_contribution", 2027)[
        0
    ] == pytest.approx(980.0, abs=1e-4)
    assert sim_auto.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)


def test_kiwisaver_sol_r9_mask_copy_reforms_suspension_and_noop_fallback():
    from policyengine_core.periods import YEAR
    from policyengine_core.reforms import Reform
    from policyengine_core.variables import Variable
    from policyengine_nz.entities import Person

    # 1. Calculating 2027 credit does not mutate 2028 membership partial mask (order-invariant $245).
    sit_mask = {
        "people": {
            "a": {
                "age": {"2027": 35, "2028": 36},
                "employment_income": {"2027": 28_000, "2028": 28_000},
                "kiwisaver_member": {"2027": True},
            },
            "b": {
                "age": {"2027": 35, "2028": 36},
                "kiwisaver_member": {"2028": False},
            },
        }
    }
    sim_ord1 = _sim(sit_mask)
    assert sim_ord1.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)
    sim_ord2 = _sim(sit_mask)
    assert list(sim_ord2.calculate("kiwisaver_member", 2028)) == [True, False]
    assert sim_ord2.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 2. Metadata-only defined_for reform on taxable_income preserves B's explicit $200k override ($0 credit).
    class _DefinedForTaxable(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "is_sole_parent"

            self.update_variable(taxable_income)

    sim_df = Simulation(
        tax_benefit_system=_DefinedForTaxable(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 28_000},
                    "taxable_income": {"2027": 200_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        },
    )
    assert sim_df.calculate("income_tax", 2027)[1] > 50_000
    assert list(
        sim_df.calculate("kiwisaver_government_contribution", 2027)
    ) == pytest.approx([245.0, 0.0], abs=1e-4)

    # 3. Full-array set_input("taxable_income", 2027, [60_000, 50_000]) supersedes partial mask.
    class _Add180kTaxable(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR

                def formula(person, period):
                    return person("employment_income", period) + 180_000.0

            self.update_variable(taxable_income)

    sim_set = Simulation(
        tax_benefit_system=_Add180kTaxable(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "kiwisaver_member": {"2027": True},
                },
            }
        },
    )
    sim_set.set_input("taxable_income", 2027, [60_000.0, 50_000.0])
    sim_set.drop_computed_arrays()
    assert sim_set.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 4. Column-shaped (n, 1) taxable_income reform result works without broadcasting error.
    class _ColumnTaxable(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR

                def formula(person, period):
                    return person("employment_income", period).reshape((-1, 1))

            self.update_variable(taxable_income)

    sim_col = Simulation(
        tax_benefit_system=_ColumnTaxable(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 28_000},
                    "kiwisaver_member": {"2027": True},
                }
            }
        },
    )
    assert sim_col.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(245.0, abs=1e-4)

    # 5. Full-array [False, False] suspension write resumes A's Q4 deductions ($61.25)
    #    on BOTH a warm branch (without drop_computed_arrays) AND the default simulation.
    sit_susp = {
        "people": {
            "a": {
                "age": {"2027": 35, "2028": 36},
                "employment_income": {"2027": 28_000},
                "kiwisaver_member": {"2027": True},
                "kiwisaver_on_savings_suspension": {"2027": True},
            },
            "b": {
                "age": {"2027": 35, "2028": 36},
                "kiwisaver_on_savings_suspension": {"2028": False},
            },
        }
    }
    sim_warm = _sim(sit_susp)
    assert sim_warm.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(0.0)
    br = sim_warm.get_branch("resume")
    br.set_input("kiwisaver_on_savings_suspension", 2028, [False, False])
    assert br.calculate("kiwisaver_government_contribution", 2027)[0] == pytest.approx(
        61.25, abs=1e-4
    )

    sim_def = _sim(sit_susp)
    sim_def.set_input("kiwisaver_on_savings_suspension", 2028, [False, False])
    sim_def.drop_computed_arrays()
    assert sim_def.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(61.25, abs=1e-4)

    # 6. Membership reform (age >= 18): pre-load & post-load keep A=False, B=True;
    #    turning 18 in 2028 pays $61.25 in Q4 without any redundant 2028 input.
    class _Age18MemberReform(Reform):
        def apply(self):
            class kiwisaver_member(self.variables["kiwisaver_member"].__class__):
                def formula(person, period):
                    return person("age", period) >= 18

            self.update_variable(kiwisaver_member)

    sit_two_adults = {
        "people": {
            "a": {
                "age": {"2027": 30},
                "employment_income": {"2027": 28_000},
                "kiwisaver_member": {"2027": False},
            },
            "b": {
                "age": {"2027": 30},
                "employment_income": {"2027": 28_000},
            },
        }
    }
    sim_pre = Simulation(
        tax_benefit_system=_Age18MemberReform(NewZealandTaxBenefitSystem()),
        situation=sit_two_adults,
    )
    assert list(
        sim_pre.calculate("kiwisaver_employee_contribution", 2027)
    ) == pytest.approx([0.0, 980.0], abs=1e-4)
    sim_post = _sim(sit_two_adults)
    sim_post.apply_reform(_Age18MemberReform)
    assert list(
        sim_post.calculate("kiwisaver_employee_contribution", 2027)
    ) == pytest.approx([0.0, 980.0], abs=1e-4)

    tbs_turn18 = _Age18MemberReform(NewZealandTaxBenefitSystem())
    tbs_turn18.auto_carry_over_input_variables = True
    sim_turn18 = Simulation(
        tax_benefit_system=tbs_turn18,
        situation={
            "people": {
                "a": {
                    "age": {"2027": 17, "2028": 18},
                    "employment_income": {"2027": 28_000},
                }
            }
        },
    )
    assert sim_turn18.calculate("kiwisaver_government_contribution", 2027)[
        0
    ] == pytest.approx(61.25, abs=1e-4)

    # 7. Under a no-op Core Reform (auto_carry_over_input_variables=False),
    #    another person's 2028 wages never toggle A's Q4 fallback ($183.75 either way).
    class _NoOpReform(Reform):
        def apply(self):
            pass

    for extra_b in (
        {},
        {"b": {"age": {"2027": 30}, "employment_income": {"2028": 50_000}}},
    ):
        sim_noop = Simulation(
            tax_benefit_system=_NoOpReform(NewZealandTaxBenefitSystem()),
            situation={
                "people": {
                    "a": {
                        "age": {"2027": 30},
                        "employment_income": {"2027": 28_000},
                        "kiwisaver_member": {"2027": True},
                        "kiwisaver_employee_rate": {"2028": 0.04},
                    },
                    **extra_b,
                }
            },
        )
        assert sim_noop.calculate("kiwisaver_government_contribution", 2027)[
            0
        ] == pytest.approx(183.75, abs=1e-4)
