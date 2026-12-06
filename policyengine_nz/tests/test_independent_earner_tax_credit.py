"""Tests for the Independent Earner Tax Credit (s LC 13, ss LC 14-15, s LA 2)."""

import numpy as np
import pytest
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.variables import Variable

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation):
    return Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation=situation,
    )


@pytest.mark.parametrize("period", [2026, 2027])
@pytest.mark.parametrize(
    ("income", "expected"),
    [
        (23_999.99, 0.0),
        (24_000.0, 520.0),
        (66_000.99, 520.0),
        (66_001.01, 519.87),
        (69_999.0, 0.13),
        (70_000.0, 0.0),
    ],
)
def test_ietc_2026_2027_thresholds(period, income, expected):
    sim = _sim({"people": {"p": {"employment_income": {str(period): income}}}})
    assert sim.calculate("independent_earner_tax_credit", period)[0] == pytest.approx(
        expected, abs=1e-4
    )


def test_ietc_exact_24000_sum_across_income_components_avoids_float32_drop():
    sim = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 10_000.0},
                    "self_employment_income": {"2026": 10_000.06},
                    "investment_income": {"2026": 3_999.94},
                }
            }
        }
    )
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        520.0, abs=1e-4
    )

    sim_abate = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 33_000.06},
                    "self_employment_income": {"2026": 33_000.94},
                }
            }
        }
    )
    assert sim_abate.calculate("independent_earner_tax_credit", 2026)[
        0
    ] == pytest.approx(519.87, abs=1e-4)


def test_ietc_excludes_linked_partner_receiving_jobseeker_couple_share():
    sim = _sim(
        {
            "people": {
                "claimant": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "partner": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 30_000},
                },
            },
            "benefit_units": {
                "bu": {
                    "adults": ["claimant", "partner"],
                    "jobseeker_weekly_assessable_income": {"2027": 0},
                }
            },
            "households": {
                "hh": {
                    "members": ["claimant", "partner"],
                }
            },
        }
    )
    js = sim.calculate("jobseeker_support", 2027)
    assert js[1] > 0
    ietc = sim.calculate("independent_earner_tax_credit", 2027)
    assert ietc[0] == pytest.approx(0.0, abs=1e-6)
    assert ietc[1] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("months", "expected"),
    [
        (0, 0.0),
        (1, 520.0 / 12.0),
        (6, 260.0),
        (11, 5_720.0 / 12.0),
        (12, 520.0),
    ],
)
def test_ietc_credit_period_months_proration(months, expected):
    sim = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 30_000},
                    "independent_earner_tax_credit_credit_period_months": {
                        "2026": months
                    },
                }
            }
        }
    )
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        expected, abs=1e-4
    )


def test_ietc_multi_person_vectorized_and_mixed_month_override():
    sim = _sim(
        {
            "people": {
                "a": {
                    "employment_income": {"2026": 30_000},
                    "independent_earner_tax_credit_credit_period_months": {"2026": 6},
                },
                "b": {
                    "employment_income": {"2026": 67_000},
                },
            }
        }
    )
    vals = sim.calculate("independent_earner_tax_credit", 2026)
    assert vals[0] == pytest.approx(260.0, abs=1e-4)
    assert vals[1] == pytest.approx(390.0, abs=1e-4)


def test_ietc_column_shaped_override_stays_1d():
    sim = _sim(
        {
            "people": {
                "a": {"employment_income": {"2026": 30_000}},
                "b": {"employment_income": {"2026": 67_000}},
            }
        }
    )
    sim.set_input(
        "independent_earner_tax_credit_credit_period_months",
        2026,
        np.array([[6.0], [-1.0]]),
    )
    vals = sim.calculate("independent_earner_tax_credit", 2026)
    assert vals.shape == (2,)
    assert vals[0] == pytest.approx(260.0, abs=1e-4)
    assert vals[1] == pytest.approx(390.0, abs=1e-4)
    after = sim.calculate("income_tax_after_credits", 2026)
    assert after.shape == (2,)


def test_ietc_couple_with_child_excluded_by_wff_but_not_adult_child():
    sim = _sim(
        {
            "people": {
                "p1": {"age": {"2026": 35}, "employment_income": {"2026": 30_000}},
                "p2": {"age": {"2026": 34}, "employment_income": {"2026": 30_000}},
                "child": {"age": {"2026": 5}},
                "adult_child": {
                    "age": {"2026": 20},
                    "employment_income": {"2026": 30_000},
                },
            },
            "families": {
                "f": {
                    "parents": ["p1", "p2"],
                    "children": ["child", "adult_child"],
                }
            },
        }
    )
    ftc = sim.calculate("family_tax_credit", 2026)[0]
    assert ftc > 0
    vals = sim.calculate("independent_earner_tax_credit", 2026)
    assert vals[0] == pytest.approx(0.0, abs=1e-6)
    assert vals[1] == pytest.approx(0.0, abs=1e-6)
    assert vals[2] == pytest.approx(0.0, abs=1e-6)
    assert vals[3] == pytest.approx(520.0, abs=1e-4)


def test_ietc_split_year_2025_statutory_days_vs_ir3_worksheet():
    sim_45 = _sim({"people": {"p": {"employment_income": {"2025": 45_000}}}})
    assert sim_45.calculate("independent_earner_tax_credit", 2025)[0] == pytest.approx(
        390.0 * 121.0 / 365.0 + 520.0 * 244.0 / 365.0, abs=1e-4
    )

    sim_50 = _sim({"people": {"p": {"employment_income": {"2025": 50_000}}}})
    assert sim_50.calculate("independent_earner_tax_credit", 2025)[0] == pytest.approx(
        520.0 * 244.0 / 365.0, abs=1e-4
    )

    # Statutory ss LC 14(6) & LC 15(6) day proration (April-Dec: 121 + 154 = 275 days -> $391.78,
    # vs IR3 guide 9-month simplified worksheet $390.00).
    sim_9mo = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2025": 44_000},
                    "independent_earner_tax_credit_lc14_credit_period_days": {
                        "2025": 121
                    },
                    "independent_earner_tax_credit_lc15_credit_period_days": {
                        "2025": 154
                    },
                }
            }
        }
    )
    assert sim_9mo.calculate("independent_earner_tax_credit", 2025)[0] == pytest.approx(
        520.0 * 275.0 / 365.0, abs=1e-4
    )

    sim_part = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2025": 30_000},
                    "receiving_jobseeker_support": {"2025": True},
                    "independent_earner_tax_credit_lc14_credit_period_days": {
                        "2025": 0
                    },
                    "independent_earner_tax_credit_lc15_credit_period_days": {
                        "2025": 100
                    },
                }
            }
        }
    )
    assert sim_part.calculate("independent_earner_tax_credit", 2025)[
        0
    ] == pytest.approx(520.0 * 100.0 / 365.0, abs=1e-4)


def test_ietc_2022_flagged_recipient_matches_taxable_income_or_uses_explicit():
    sim_no_ti = _sim(
        {
            "people": {
                "recipient": {
                    "employment_income": {"2022": 30_000},
                    "receiving_jobseeker_support": {"2022": True},
                },
                "earner": {
                    "employment_income": {"2022": 30_000},
                },
            }
        }
    )
    with pytest.raises(ValueError, match="from 1 April 2022"):
        sim_no_ti.calculate("independent_earner_tax_credit", 2022)

    sim_with_ti = _sim(
        {
            "people": {
                "recipient": {
                    "taxable_income": {"2022": 30_000},
                    "receiving_jobseeker_support": {"2022": True},
                },
                "earner": {
                    "taxable_income": {"2022": 30_000},
                },
            }
        }
    )
    assert sim_with_ti.calculate(
        "independent_earner_tax_credit", 2022
    ) == pytest.approx([0.0, 520.0], abs=1e-4)
    assert sim_with_ti.calculate("income_tax_after_credits", 2022) == pytest.approx(
        [4_270.0, 3_750.0], abs=1e-2
    )


def test_ietc_rejects_pre_2022_and_non_january_start_periods():
    sim = _sim({"people": {"p": {"employment_income": {"2021": 30_000}}}})
    with pytest.raises(ValueError, match="2021-22 tax year"):
        sim.calculate("independent_earner_tax_credit", 2021)

    sim_apr = _sim({"people": {"p": {"employment_income": {"year:2024-04": 30_000}}}})
    with pytest.raises(ValueError, match="starting on 1 January"):
        sim_apr.calculate("independent_earner_tax_credit", "year:2024-04")


def test_ietc_out_of_range_or_fractional_months_and_days_raise():
    sim_m = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 30_000},
                    "independent_earner_tax_credit_credit_period_months": {"2026": 13},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="must lie between 0 and 12"):
        sim_m.calculate("independent_earner_tax_credit", 2026)

    sim_d = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2025": 30_000},
                    "independent_earner_tax_credit_lc14_credit_period_days": {
                        "2025": 122
                    },
                }
            }
        }
    )
    with pytest.raises(ValueError, match="must lie between 0 and 121"):
        sim_d.calculate("independent_earner_tax_credit", 2025)

    sim_frac = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 30_000},
                    "independent_earner_tax_credit_credit_period_months": {"2026": 6.5},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="must be whole numbers"):
        sim_frac.calculate("independent_earner_tax_credit", 2026)


def test_income_tax_after_credits_floors_at_zero():
    sim = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 30_000},
                    "income_tax": {"2026": 200},
                }
            }
        }
    )
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        520.0, abs=1e-4
    )
    assert sim.calculate("income_tax_after_credits", 2026)[0] == pytest.approx(
        0.0, abs=1e-6
    )


def test_ietc_branch_taxable_income_override_invalidates_cache():
    parent = _sim({"people": {"p": {"employment_income": {"2026": 30_000}}}})
    assert parent.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        520.0, abs=1e-4
    )
    assert parent.calculate("income_tax_after_credits", 2026)[0] == pytest.approx(
        3_638.0, abs=1e-2
    )

    branch = parent.get_branch("override_taxable_income")
    branch.set_input("taxable_income", 2026, np.array([70_000.0]))
    assert branch.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert branch.calculate("independent_earner_tax_credit", "2026-01")[
        0
    ] == pytest.approx(0.0, abs=1e-6)
    assert branch.calculate("income_tax_after_credits", 2026)[0] == pytest.approx(
        13_220.50, abs=1e-2
    )
    assert parent.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        520.0, abs=1e-4
    )


def test_ietc_nil_rate_jobseeker_does_not_exclude():
    sim = _sim(
        {
            "people": {
                "p": {
                    "age": {"2026": 30},
                    "employment_income": {"2026": 30_000},
                    "receiving_jobseeker_support": {"2026": True},
                }
            },
            "benefit_units": {
                "bu": {
                    "adults": ["p"],
                    "jobseeker_weekly_assessable_income": {"2026": 1_000},
                }
            },
        }
    )
    assert sim.calculate("jobseeker_support", 2026)[0] == pytest.approx(0.0, abs=1e-6)
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        520.0, abs=1e-4
    )


def test_ietc_2022_explicit_benefit_payments_exclude_without_flags():
    sim_nzs = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2022": 30_000},
                    "nz_superannuation": {"2022": 10_000},
                }
            }
        }
    )
    assert sim_nzs.calculate("independent_earner_tax_credit", 2022)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    sim_js = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2022": 30_000},
                    "jobseeker_support": {"2022": 10_000},
                }
            }
        }
    )
    assert sim_js.calculate("independent_earner_tax_credit", 2022)[0] == pytest.approx(
        0.0, abs=1e-6
    )


def test_ietc_excludes_veterans_pension_recipient():
    sim = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2026": 30_000},
                    "receiving_veterans_pension": {"2026": True},
                }
            }
        }
    )
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        0.0, abs=1e-6
    )


def test_ietc_column_shaped_benefit_flags_stay_1d():
    sim_2022 = _sim(
        {
            "people": {
                "a": {"taxable_income": {"2022": 30_000}},
                "b": {"taxable_income": {"2022": 30_000}},
            }
        }
    )
    sim_2022.set_input("receiving_jobseeker_support", 2022, np.array([[True], [False]]))
    vals_2022 = sim_2022.calculate("independent_earner_tax_credit", 2022)
    assert vals_2022.shape == (2,)
    assert vals_2022[0] == pytest.approx(0.0, abs=1e-6)
    assert vals_2022[1] == pytest.approx(520.0, abs=1e-4)

    sim_2026 = _sim(
        {
            "people": {
                "a": {"age": {"2026": 30}, "employment_income": {"2026": 30_000}},
                "b": {"age": {"2026": 30}, "employment_income": {"2026": 30_000}},
            }
        }
    )
    sim_2026.set_input("receiving_veterans_pension", 2026, np.array([[True], [False]]))
    vals_2026 = sim_2026.calculate("independent_earner_tax_credit", 2026)
    assert vals_2026.shape == (2,)
    assert vals_2026[0] == pytest.approx(0.0, abs=1e-6)
    assert vals_2026[1] == pytest.approx(520.0, abs=1e-4)

    sim_js_2026 = _sim(
        {
            "people": {
                "a": {"age": {"2026": 30}, "employment_income": {"2026": 30_000}},
                "b": {"age": {"2026": 30}, "employment_income": {"2026": 30_000}},
            }
        }
    )
    sim_js_2026.set_input(
        "receiving_jobseeker_support", 2026, np.array([[True], [False]])
    )
    vals_js_2026 = sim_js_2026.calculate("independent_earner_tax_credit", 2026)
    assert vals_js_2026.shape == (2,)
    assert vals_js_2026[0] == pytest.approx(0.0, abs=1e-6)
    assert vals_js_2026[1] == pytest.approx(520.0, abs=1e-4)
    assert sim_js_2026.calculate("income_tax_after_credits", 2026).shape == (2,)

    sim_nzs_2026 = _sim(
        {
            "people": {
                "a": {"age": {"2026": 66}, "employment_income": {"2026": 30_000}},
                "b": {"age": {"2026": 66}, "employment_income": {"2026": 30_000}},
            }
        }
    )
    sim_nzs_2026.set_input("receiving_nz_super", 2026, np.array([[True], [False]]))
    vals_nzs_2026 = sim_nzs_2026.calculate("independent_earner_tax_credit", 2026)
    assert vals_nzs_2026.shape == (2,)
    assert vals_nzs_2026[0] == pytest.approx(0.0, abs=1e-6)
    assert vals_nzs_2026[1] == pytest.approx(520.0, abs=1e-4)
    assert sim_nzs_2026.calculate("income_tax_after_credits", 2026).shape == (2,)


def test_ietc_2022_branch_overrides_invalidate_cache():
    parent = _sim(
        {
            "people": {
                "recipient": {
                    "taxable_income": {"2022": 30_000},
                    "receiving_jobseeker_support": {"2022": True},
                },
                "earner": {"taxable_income": {"2022": 30_000}},
            }
        }
    )
    assert parent.calculate("independent_earner_tax_credit", 2022) == pytest.approx(
        [0.0, 520.0], abs=1e-4
    )

    b_ti = parent.get_branch("override_ti")
    b_ti.set_input("taxable_income", 2022, np.array([30_000.0, 70_000.0]))
    assert b_ti.calculate("independent_earner_tax_credit", 2022) == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )

    parent_clean = _sim({"people": {"p": {"employment_income": {"2022": 30_000}}}})
    assert parent_clean.calculate("independent_earner_tax_credit", 2022)[
        0
    ] == pytest.approx(520.0, abs=1e-4)
    assert parent_clean.calculate("income_tax_after_credits", 2022)[0] == pytest.approx(
        3_750.0, abs=1e-2
    )
    b_nzs = parent_clean.get_branch("add_nzs")
    b_nzs.set_input("nz_superannuation", 2022, np.array([10_000.0]))
    assert b_nzs.calculate("independent_earner_tax_credit", 2022)[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert b_nzs.calculate("income_tax_after_credits", 2022)[0] == pytest.approx(
        4_270.0, abs=1e-2
    )
    b_js = parent_clean.get_branch("add_js")
    b_js.set_input("jobseeker_support", 2022, np.array([10_000.0]))
    assert b_js.calculate("independent_earner_tax_credit", 2022)[0] == pytest.approx(
        0.0, abs=1e-6
    )


def test_ietc_follows_taxable_income_reform():
    class RaiseTaxableIncome(Reform):
        def apply(self):
            class taxable_income(Variable):
                def formula(person, period, parameters):
                    return person("employment_income", period) + 40_000.0

            self.update_variable(taxable_income)

    system = RaiseTaxableIncome(NewZealandTaxBenefitSystem())
    sim = Simulation(
        tax_benefit_system=system,
        situation={"people": {"p": {"employment_income": {"2026": 30_000}}}},
    )
    assert sim.calculate("taxable_income", 2026)[0] == pytest.approx(70_000.0, abs=1e-2)
    assert sim.calculate("independent_earner_tax_credit", 2026)[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert sim.calculate("income_tax_after_credits", 2026)[0] == pytest.approx(
        sim.calculate("income_tax", 2026)[0], abs=1e-2
    )

    # In 2022, an unrelated Jobseeker recipient must not bypass a taxable_income
    # reform for another earner in the same simulation.
    sim_2022 = Simulation(
        tax_benefit_system=system,
        situation={
            "people": {
                "recipient": {
                    "employment_income": {"2022": 30_000},
                    "jobseeker_support": {"2022": 10_000},
                },
                "earner": {"employment_income": {"2022": 30_000}},
            }
        },
    )
    assert sim_2022.calculate("independent_earner_tax_credit", 2022) == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )


def test_ietc_2022_mixed_explicit_payment_and_flag_and_consistent_income_base():
    sim_mixed = _sim(
        {
            "people": {
                "paid": {
                    "taxable_income": {"2022": 30_000},
                    "jobseeker_support": {"2022": 10_000},
                },
                "flagged": {
                    "taxable_income": {"2022": 30_000},
                    "receiving_jobseeker_support": {"2022": True},
                },
            }
        }
    )
    assert sim_mixed.calculate("independent_earner_tax_credit", 2022) == pytest.approx(
        [0.0, 0.0], abs=1e-6
    )

    # In 2022, a part-year claim with explicit benefit amounts requires
    # taxable_income so income_tax and IETC share the same net income base.
    sim_part_missing_ti = _sim(
        {
            "people": {
                "p": {
                    "employment_income": {"2022": 36_000},
                    "jobseeker_support": {"2022": 7_000},
                    "jobseeker_support_tax": {"2022": 2_000},
                    "independent_earner_tax_credit_credit_period_months": {"2022": 6},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="supply taxable_income directly"):
        sim_part_missing_ti.calculate("independent_earner_tax_credit", 2022)

    sim_part = _sim(
        {
            "people": {
                "p": {
                    "taxable_income": {"2022": 45_000},
                    "jobseeker_support": {"2022": 7_000},
                    "jobseeker_support_tax": {"2022": 2_000},
                    "independent_earner_tax_credit_credit_period_months": {"2022": 6},
                }
            }
        }
    )
    assert sim_part.calculate("independent_earner_tax_credit", 2022)[
        0
    ] == pytest.approx(195.0, abs=1e-4)
    assert sim_part.calculate("income_tax_after_credits", 2022)[0] == pytest.approx(
        6_700.0, abs=1e-2
    )
