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


def test_familyboost_historical_25pct_regime_and_cent_boundaries():
    # 2024-25 (bare 2025): Q1=$0, Q2-Q4 at 25% up to $975/qtr, 9.75c/$ above $35k, $45k cutout.
    sim_2025 = _sim(
        {
            "people": {
                # Uncapped 25% on $2,000/qtr ($8,000/yr) -> $500/qtr * 3 = $1,500
                "uncapped_25pct": {
                    "age": {"2025": 35},
                    "familyboost_annual_ece_fees": {"2025": 8_000},
                    "familyboost_quarterly_tax_credit_income": {"2025": 30_000},
                },
                # 9.75c abatement at $35,001.99/qtr -> floor(1.99)=1 -> $975 - $0.0975 = $974.9025 * 3
                "cent_boundary_25pct": {
                    "age": {"2025": 35},
                    "familyboost_annual_ece_fees": {"2025": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2025": 35_001.99},
                },
                # Cut-out at $45,000/qtr -> $0
                "cutout_25pct": {
                    "age": {"2025": 35},
                    "familyboost_annual_ece_fees": {"2025": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2025": 45_000},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["uncapped_25pct"]},
                "bu2": {"adults": ["cent_boundary_25pct"]},
                "bu3": {"adults": ["cutout_25pct"]},
            },
        }
    )
    c25 = sim_2025.calculate("familyboost_tax_credit", 2025)
    assert c25[0] == pytest.approx(3 * 500.0, abs=0.01)
    assert c25[1] == pytest.approx(3 * (975.0 - 0.0975), abs=0.01)
    assert c25[2] == pytest.approx(0.0)

    # 2026-27 derived cent precision via taxable_income's exact-cent float64 sum
    # (individual components <= $131,072): $70,000.99 + $70,003.01 = $140,004.00/yr
    # -> $35,001.00/qtr -> 7c abatement -> $1,559.93 * 4 = $6,239.72!
    sim_cent = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 70_000.99},
                    "investment_income": {"2027": 70_003.01},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    assert sim_cent.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_239.72, abs=1e-4
    )


def test_familyboost_omitted_bu_child_claimant_selection_overrides_and_quarterly():
    # 1. Omitted benefit_units with a partnered parent + 3yo child MUST NOT link child as partner!
    sim_child_omitted = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "child": {"age": {"2027": 3}},
            }
        }
    )
    with pytest.raises(ValueError, match="familyboost_quarterly_tax_credit_income"):
        sim_child_omitted.calculate("familyboost_tax_credit", 2027)

    # Unlinked partner WITH explicit combined quarterly income succeeds.
    sim_unlinked_ok = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 30_000},
                }
            }
        }
    )
    assert sim_unlinked_ok.calculate("familyboost_tax_credit", 2027)[
        0
    ] == pytest.approx(6_240.0, abs=0.01)

    # 2. Designating partner B via partner_is_claimant STILL aggregates full household fees ($6,240),
    #    and explicit unit literally named "benefit_unit" behaves identically.
    sim_claimant_b = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 50_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 8_000},
                    "familyboost_partner_is_claimant": {"2027": True},
                },
                "p2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 50_000},
                    "familyboost_annual_ece_fees": {"2027": 8_000},
                },
            },
            "benefit_units": {"benefit_unit": {"adults": ["p1", "p2"]}},
        }
    )
    assert list(
        sim_claimant_b.calculate("familyboost_tax_credit", 2027)
    ) == pytest.approx([0.0, 6_240.0], abs=0.01)

    # 3. Combined quarterly income override on the suppressed partner zeroes the couple's credit!
    sim_suppressed_ov = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 50_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "p2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 50_000},
                    "has_partner": {"2027": True},
                    "familyboost_quarterly_tax_credit_income": {"2027": 57_286},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
        }
    )
    assert list(
        sim_suppressed_ov.calculate("familyboost_tax_credit", 2027)
    ) == pytest.approx([0.0, 0.0])

    # 4. Quarter-specific separation in Q4:
    #    Two partners each earning $100k/yr ($200k combined -> $50k/qtr -> $510/qtr in Q1-Q3),
    #    separated in Q4 ($25k/qtr individually -> $1,560 in Q4) -> $510*3 + $1,560 = $3,090!
    sim_q4_sep = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_separated_at_quarter_end_q4": {"2027": True},
                },
                "p2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_separated_at_quarter_end_q4": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
        }
    )
    q4_credits = sim_q4_sep.calculate("familyboost_tax_credit", 2027)
    assert q4_credits[0] == pytest.approx(510.0 * 3 + 1_560.0, abs=0.01)
    # In Q4 both separated caregivers claim independently -> p2 gets $1,560 in Q4!
    assert q4_credits[1] == pytest.approx(1_560.0, abs=0.01)

    # 5. Nonfinite (-inf/+inf) taxable_income gives $0, and negative explicit taxable_income
    #    does NOT offset a partner's positive income!
    sim_edge = _sim(
        {
            "people": {
                "neg_inf": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": -np.inf},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "pos_partner": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 240_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "neg_partner": {
                    "age": {"2027": 34},
                    "taxable_income": {"2027": -100_000},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["neg_inf"]},
                "bu2": {"adults": ["pos_partner", "neg_partner"]},
            },
        }
    )
    edge_credits = sim_edge.calculate("familyboost_tax_credit", 2027)
    assert edge_credits[0] == pytest.approx(0.0)
    # pos_partner ($240k -> $60k/qtr >= $57,286) + floored neg_partner ($0) -> $0!
    assert edge_credits[1] == pytest.approx(0.0)

    # 6. Residency does NOT auto-carry across tax years (False in 2026 -> True in 2027).
    sim_res = _sim(
        {
            "people": {
                "p": {
                    "age": {"2026": 34, "2027": 35},
                    "familyboost_is_nz_resident": {"2026": False},
                    "familyboost_annual_ece_fees": {"2026": 16_000, "2027": 16_000},
                }
            }
        }
    )
    assert sim_res.calculate("familyboost_tax_credit", 2026)[0] == pytest.approx(0.0)
    assert sim_res.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )


def test_familyboost_sol_r2_quarterly_precedence_conflicts_null_set_input_cents_and_reforms():
    from policyengine_core.reforms import Reform

    # 1. Partner A $30k uniform annual fallback + Partner B $50k Q4 override ->
    #    Q1-Q3 at $30k ($1,560*3 = $4,680) + Q4 at $50k ($510) = $5,190 (no conflict!).
    sim_q_prec = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_quarterly_tax_credit_income": {"2027": 30_000},
                },
                "p2": {
                    "age": {"2027": 34},
                    "has_partner": {"2027": True},
                    "familyboost_tax_credit_income_q4": {"2027": 50_000},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
        }
    )
    assert sim_q_prec.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        5_190.0, abs=0.01
    )

    # 2. Conflicting couple overrides raise ValueError even when fees are zero.
    sim_conflict_zero = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "familyboost_quarterly_tax_credit_income": {"2027": 30_000},
                },
                "p2": {
                    "age": {"2027": 34},
                    "has_partner": {"2027": True},
                    "familyboost_quarterly_tax_credit_income": {"2027": 40_000},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
        }
    )
    with pytest.raises(ValueError, match="conflicting"):
        sim_conflict_zero.calculate("familyboost_tax_credit", 2027)

    # 3. Core-native taxable_income updates on a branch take effect cleanly.
    sim_br = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "p2": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "benefit_units": {"bu1": {"adults": ["p1"]}, "bu2": {"adults": ["p2"]}},
        }
    )
    c_init = sim_br.calculate("familyboost_tax_credit", 2027)
    assert c_init[0] == pytest.approx(2_040.0, abs=0.01)
    assert c_init[1] == pytest.approx(6_240.0, abs=0.01)

    branch = sim_br.get_branch("update_ti")
    branch.set_input("taxable_income", 2027, [100_000.0, 200_000.0])
    c_upd = branch.calculate("familyboost_tax_credit", 2027)
    assert c_upd[0] == pytest.approx(6_240.0, abs=0.01)
    assert c_upd[1] == pytest.approx(2_040.0, abs=0.01)

    # 4. Exact cent sum across 3 components: $66,024.68 + $67,417.67 + $6,561.65 = $140,004 -> $6,239.72!
    sim_3comp = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 66_024.68},
                    "self_employment_income": {"2027": 67_417.67},
                    "investment_income": {"2027": 6_561.65},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    assert sim_3comp.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_239.72, abs=1e-4
    )

    # 5. Reform rounding $140,003.99 to $140,004.00 (same float32 bit pattern!) is detected -> $6,239.72!
    class _RoundUpTaxable(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                def formula(person, period, parameters):
                    return np.ceil(person("employment_income", period))

            self.update_variable(taxable_income)

    sim_ref = Simulation(
        tax_benefit_system=_RoundUpTaxable(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 140_003.99},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_ref.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_239.72, abs=1e-4
    )


def test_familyboost_sol_r3_r4_core_native_taxable_income_and_partner_sum():
    from policyengine_core.reforms import Reform

    # 1. Explicit zero via set_input survives sim.drop_computed_arrays() -> $6,240.
    sit_ab = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "employment_income": {"2027": 200_000},
                "taxable_income": {"2027": None},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "taxable_income": {"2027": 50_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }
    sim_zero = _sim(sit_ab)
    sim_zero.set_input("taxable_income", 2027, [0.0, 50_000.0])
    sim_zero.drop_computed_arrays()
    assert sim_zero.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 2. Scalar override with default_input_period="2027" is respected -> $6,240.
    sim_scalar = Simulation(
        tax_benefit_system=NewZealandTaxBenefitSystem(),
        situation={
            "people": {
                "a": {
                    "age": 35,
                    "employment_income": 200_000,
                    "taxable_income": 0,
                    "familyboost_annual_ece_fees": 16_000,
                },
                "b": {"age": 35, "taxable_income": {"2027": 50_000}},
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        },
        default_input_period="2027",
    )
    assert sim_scalar.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 3. Core string expression "100000/2" works cleanly -> $6,240.
    sim_expr = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": "100000/2"},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    assert sim_expr.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 4. Superseded carry-forward wages via set_input(2026) are never restored.
    sim_cf = _sim(
        {
            "people": {
                "a": {
                    "age": {"2026": 34, "2027": 35},
                    "employment_income": {"2026": 140_004.0},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    sim_cf.set_input("employment_income", 2026, [140_003.0])
    assert sim_cf.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 5. Reform with defined_for + 2-arg formula is respected cleanly ($0 taxable -> $6,240).
    class _DefinedForReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "receiving_nz_super"

                def formula(person, period):
                    return person("employment_income", period)

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_df = Simulation(
        tax_benefit_system=_DefinedForReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {"age": {"2027": 35}},
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        },
    )
    assert sim_df.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 6. Two-arg reform produces exact $6,239.72.
    class _TwoArgReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                def formula(person, period):
                    return np.ceil(person("employment_income", period))

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_2arg = Simulation(
        tax_benefit_system=_TwoArgReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 140_003.4},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_2arg.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_239.72, abs=1e-4
    )

    # 7. Partner lookup uses exact integer indexing (no float subtraction) + Decimal sum:
    #    $16,888.33 + $133,115.67 = $150,004.00/yr -> $37,501.00/qtr -> $5,539.72 in EITHER order!
    for inc_a, inc_b in ((16_888.33, 133_115.67), (133_115.67, 16_888.33)):
        sim_couple = _sim(
            {
                "people": {
                    "a": {
                        "age": {"2027": 35},
                        "taxable_income": {"2027": inc_a},
                        "has_partner": {"2027": True},
                        "familyboost_annual_ece_fees": {"2027": 16_000},
                    },
                    "b": {
                        "age": {"2027": 34},
                        "taxable_income": {"2027": inc_b},
                        "has_partner": {"2027": True},
                    },
                },
                "benefit_units": {"bu": {"adults": ["a", "b"]}},
            }
        )
        assert sim_couple.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
            5_539.72, abs=1e-4
        )


def test_familyboost_sol_r5_mixed_override_axes_couple_bu_quarter_flag_and_neg_inf():
    from policyengine_core.reforms import Reform

    # 1. Mixed override (B=$50k) & axes sweep targeting B keep A's derived $200k ($2,040).
    sit_mixed = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "employment_income": {"2027": 200_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "taxable_income": {"2027": 50_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }
    assert _sim(sit_mixed).calculate("familyboost_tax_credit", 2027)[
        0
    ] == pytest.approx(2_040.0, abs=0.01)

    sim_axes = _sim(
        {
            **sit_mixed,
            "axes": [
                [
                    {
                        "name": "taxable_income",
                        "count": 3,
                        "min": 0,
                        "max": 100_000,
                        "period": "2027",
                        "index": 1,
                    }
                ]
            ],
        }
    )
    assert list(
        sim_axes.calculate("familyboost_tax_credit", 2027)[0::2]
    ) == pytest.approx([2_040.0, 2_040.0, 2_040.0], abs=0.01)

    # Mixed override with defined_for + 2-arg reform respects defined_for -> A gets $6,240.
    class _DefinedForMixedReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "receiving_nz_super"

                def formula(person, period):
                    return person("employment_income", period)

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_df_mix = Simulation(
        tax_benefit_system=_DefinedForMixedReform(NewZealandTaxBenefitSystem()),
        situation=sit_mixed,
    )
    assert sim_df_mix.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 2. Explicit two-adult benefit_unit links partners even without has_partner=True -> $2,040 total.
    sim_bu_only = _sim(
        {
            "people": {
                "s1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "s2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 100_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "benefit_units": {"bu": {"adults": ["s1", "s2"]}},
        }
    )
    bu_credits = sim_bu_only.calculate("familyboost_tax_credit", 2027)
    assert list(bu_credits) == pytest.approx([2_040.0, 0.0], abs=0.01)

    # 3. Non-boolean fractional quarter flag (1.5) raises ValueError via situation & set_input.
    sim_bad_q = _sim(
        {
            "people": {
                "s1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                    "familyboost_separated_at_quarter_end_q4": {"2027": 1.5},
                },
                "s2": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 100_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "benefit_units": {"bu": {"adults": ["s1", "s2"]}},
        }
    )
    with pytest.raises(ValueError, match="familyboost_separated_at_quarter_end_q4"):
        sim_bad_q.calculate("familyboost_tax_credit", 2027)

    sim_bad_q_set = _sim(
        {
            "people": {
                "s1": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    sim_bad_q_set.set_input("familyboost_separated_at_quarter_end_q4", 2027, [1.5])
    with pytest.raises(ValueError, match="familyboost_separated_at_quarter_end_q4"):
        sim_bad_q_set.calculate("familyboost_tax_credit", 2027)

    # 4. employment_income=-inf produces $0 credit (not $6,240).
    sim_neg_inf = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": -np.inf},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        }
    )
    assert sim_neg_inf.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        0.0
    )


def test_familyboost_sol_r6_unrelated_set_input_defined_for_builder_and_benefit_neg_inf():
    from policyengine_core.reforms import Reform
    from policyengine_core.simulations.simulation_builder import SimulationBuilder

    sit_mixed = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "employment_income": {"2027": 200_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "taxable_income": {"2027": 50_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }

    # 1. Unrelated set_input("age", ...) with or without drop_computed_arrays() keeps A at $2,040.
    for drop_cache in (False, True):
        sim_age = _sim(sit_mixed)
        sim_age.set_input("age", 2027, [35, 35])
        if drop_cache:
            sim_age.drop_computed_arrays()
        assert sim_age.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
            2_040.0, abs=0.01
        )

    # 2. defined_for uses Core's `> 0` test (negative investment_income = -1 is excluded)
    #    and skips running the formula entirely when every row is excluded.
    class _GuardedDefinedForReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "investment_income"

                def formula(person, period):
                    raise RuntimeError(
                        "formula must not run when defined_for is all false"
                    )

                formula_2022_04_01 = formula

            self.update_variable(taxable_income)

    sim_guard = Simulation(
        tax_benefit_system=_GuardedDefinedForReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "investment_income": {"2027": -1.0},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "investment_income": {"2027": -1.0},
                    "taxable_income": {"2027": 50_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        },
    )
    assert sim_guard.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 3. SimulationBuilder.build_from_dict preserves both mixed-override isolation ($2,040)
    #    and omitted-benefit_units child protection (raises for unlinked partner).
    tbs = NewZealandTaxBenefitSystem()
    sim_builder_mix = SimulationBuilder().build_from_dict(tbs, sit_mixed)
    assert sim_builder_mix.calculate("familyboost_tax_credit", 2027)[
        0
    ] == pytest.approx(2_040.0, abs=0.01)

    sim_builder_child = SimulationBuilder().build_from_dict(
        tbs,
        {
            "people": {
                "parent": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 100_000},
                    "has_partner": {"2027": True},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "child": {"age": {"2027": 3}},
            }
        },
    )
    with pytest.raises(ValueError, match="familyboost_quarterly_tax_credit_income"):
        sim_builder_child.calculate("familyboost_tax_credit", 2027)

    # 4. -inf on any taxable benefit component produces $0 credit (never floored to $6,240).
    for ben_var in (
        "nz_superannuation",
        "jobseeker_support",
        "jobseeker_support_tax",
        "sole_parent_support",
        "youth_payment",
        "youth_payment_tax",
        "young_parent_payment",
        "young_parent_payment_tax",
    ):
        sim_ben = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 35},
                        "employment_income": {"2027": 100_000},
                        ben_var: {"2027": -np.inf},
                        "familyboost_annual_ece_fees": {"2027": 16_000},
                    }
                }
            }
        )
        assert sim_ben.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
            0.0
        )

    # 5. Inactive Q1 of 2025 still validates quarter flags and rejects 1.5.
    sim_q1_2025 = _sim(
        {
            "people": {
                "p": {
                    "age": {"2025": 35},
                    "familyboost_annual_ece_fees": {"2025": 16_000},
                    "familyboost_separated_at_quarter_end_q1": {"2025": 1.5},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="familyboost_separated_at_quarter_end_q1"):
        sim_q1_2025.calculate("familyboost_tax_credit", 2025)

    # 6. apply_reform({}), warm-branch set_input([0, 50000]), and 12-month alias preserve provenance.
    sim_ref_before = _sim(sit_mixed)
    sim_ref_before.apply_reform({})
    assert sim_ref_before.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )

    sim_ref_after = _sim(sit_mixed)
    sim_ref_after.set_input("taxable_income", 2027, [0.0, 50_000.0])
    sim_ref_after.apply_reform({})
    assert sim_ref_after.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    sim_warm = _sim(sit_mixed)
    assert sim_warm.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )
    br_warm = sim_warm.get_branch("explicit_zero")
    br_warm.set_input("taxable_income", 2027, [0.0, 50_000.0])
    assert br_warm.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    sim_alias = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"month:2027-01:12": 50_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        }
    )
    assert sim_alias.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )


def test_familyboost_sol_r8_neg_zero_alias_axes_mixed_aliases_and_formula_free_default():
    from policyengine_core.reforms import Reform

    # 1. Explicit -0.0, "-0.0" expression, and warm-branch set_input([-0.0, 50_000]) all pay $6,240.
    for neg_zero in (-0.0, "-0.0"):
        sim_nz = _sim(
            {
                "people": {
                    "a": {
                        "age": {"2027": 35},
                        "employment_income": {"2027": 200_000},
                        "taxable_income": {"2027": neg_zero},
                        "familyboost_annual_ece_fees": {"2027": 16_000},
                    },
                    "b": {
                        "age": {"2027": 35},
                        "taxable_income": {"2027": 50_000},
                    },
                },
                "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
                "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
            }
        )
        assert sim_nz.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
            6_240.0, abs=0.01
        )

    sim_warm_nz = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        }
    )
    br_nz = sim_warm_nz.get_branch("explicit_neg_zero")
    assert br_nz.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )
    br_nz.set_input("taxable_income", 2027, [-0.0, 50_000.0])
    assert br_nz.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 2a. Axis sweeping B's taxable_income with "month:2027-01:12" pays [$6,240, $0] (matching "2027").
    for axis_period in ("2027", "month:2027-01:12"):
        sim_ax = _sim(
            {
                "people": {
                    "a": {
                        "age": {"2027": 35},
                        "employment_income": {"2027": 200_000},
                        "familyboost_annual_ece_fees": {"2027": 16_000},
                    },
                    "b": {
                        "age": {"2027": 35},
                        "familyboost_annual_ece_fees": {"2027": 16_000},
                    },
                },
                "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
                "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
                "axes": [
                    [
                        {
                            "name": "taxable_income",
                            "min": 50_000,
                            "max": 230_000,
                            "count": 2,
                            "period": axis_period,
                            "index": 1,
                        }
                    ]
                ],
            }
        )
        fb_ax = sim_ax.calculate("familyboost_tax_credit", 2027)
        # Slices: [a_0, b_0, a_1, b_1] -> [2040, 6240, 2040, 0]
        assert list(fb_ax) == pytest.approx([2_040.0, 6_240.0, 2_040.0, 0.0], abs=0.01)

    # 2b. Mixed aliases ("2027" for A, "month:2027-01:12" for B) preserve A's $230k ($0) and B's $50k ($6,240).
    sim_mix_alias = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 230_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"month:2027-01:12": 50_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        }
    )
    assert list(
        sim_mix_alias.calculate("familyboost_tax_credit", 2027)
    ) == pytest.approx([0.0, 6_240.0], abs=0.01)

    # 3. Formula-free taxable_income reform with default_value=200_000 keeps A at $2,040 alongside B's $50k.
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
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        },
    )
    assert list(sim_ff.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
        [2_040.0, 6_240.0], abs=0.01
    )
    assert list(sim_ff.calculate("taxable_income", 2027)) == pytest.approx(
        [200_000.0, 50_000.0], abs=0.01
    )
    assert sim_ff.calculate("income_tax", 2027)[1] == pytest.approx(7_658.0, abs=0.01)


def test_familyboost_sol_r9_null_alias_neutralized_end_date_2022_override_and_float64_cent():
    from policyengine_core.reforms import Reform

    # 1. Trailing null 12-month alias never erases non-null annual value.
    sim_null_alias = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 230_000, "month:2027-01:12": None},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        }
    )
    assert list(
        sim_null_alias.calculate("familyboost_tax_credit", 2027)
    ) == pytest.approx([0.0, 6_240.0], abs=0.01)

    # 2. Neutralized and ended taxable_income ignore partial overrides ($6,240 each).
    class _NeutralizeTaxable(Reform):
        def apply(self):
            self.neutralize_variable("taxable_income")

    class _EndTaxable(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                end = "2025-12-31"

            self.update_variable(taxable_income)

    sit_partial_high = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "taxable_income": {"2027": 230_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }
    for reform_cls in (_NeutralizeTaxable, _EndTaxable):
        sim_r = Simulation(
            tax_benefit_system=reform_cls(NewZealandTaxBenefitSystem()),
            situation=sit_partial_high,
        )
        assert list(sim_r.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
            [6_240.0, 6_240.0], abs=0.01
        )

    # 3. Pre-April-2022 partial taxable_income override + receiving_nz_super does not error.
    sim_2022 = _sim(
        {
            "people": {
                "a": {
                    "age": {"2022": 35},
                    "employment_income": {"2022": 30_000},
                },
                "b": {
                    "age": {"2022": 66},
                    "taxable_income": {"2022": 50_000},
                    "receiving_nz_super": {"2022": True},
                },
            },
            "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
            "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
        }
    )
    assert sim_2022.calculate("income_tax", 2022)[1] == pytest.approx(8_020.0, abs=0.01)

    # 4. Exact float64 cent boundary for linked couple: $70k + $70,003.01 + $0.98 = $140,003.99 -> $6,240.
    sim_cent = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 70_000.0},
                    "self_employment_income": {"2027": 70_003.01},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                },
                "b": {
                    "age": {"2027": 34},
                    "taxable_income": {"2027": 0.98},
                },
            },
            "benefit_units": {"bu": {"adults": ["a", "b"]}},
        }
    )
    assert sim_cent.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )


def test_familyboost_sol_r10_reforms_set_input_abolitions_shape_and_carryover():
    from policyengine_core.parameters import ParameterNode
    from policyengine_core.periods import YEAR
    from policyengine_core.reforms import Reform
    from policyengine_core.variables import Variable
    from policyengine_nz.entities import Person

    sit_partial_high = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "employment_income": {"2027": 200_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "taxable_income": {"2027": 230_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }

    # 1a. Metadata-only defined_for reform preserves B's explicit $230k override.
    class _DefinedForMetaReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                defined_for = "receiving_nz_super"

            self.update_variable(taxable_income)

    sim_df = Simulation(
        tax_benefit_system=_DefinedForMetaReform(NewZealandTaxBenefitSystem()),
        situation=sit_partial_high,
    )
    assert sim_df.calculate("income_tax", 2027)[1] == pytest.approx(68_777.5, abs=0.1)
    assert list(sim_df.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
        [6_240.0, 0.0], abs=0.01
    )

    # 1b. Post-load Simulation.apply_reform preserves previously relocated $50k override.
    class _ReplacementFormula(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR

                def formula(person, period):
                    return person("employment_income", period)

            self.update_variable(taxable_income)

    sit_post = {
        "people": {
            "a": {
                "age": {"2027": 35},
                "employment_income": {"2027": 200_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
            "b": {
                "age": {"2027": 35},
                "employment_income": {"2027": 230_000},
                "taxable_income": {"2027": 50_000},
                "familyboost_annual_ece_fees": {"2027": 16_000},
            },
        },
        "households": {"hh1": {"members": ["a"]}, "hh2": {"members": ["b"]}},
        "benefit_units": {"bu1": {"adults": ["a"]}, "bu2": {"adults": ["b"]}},
    }
    sim_post = _sim(sit_post)
    sim_post.apply_reform(_ReplacementFormula)
    assert list(sim_post.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
        [2_040.0, 6_240.0], abs=0.01
    )

    # 1c. Declarative replacement (adds = ["employment_income"]) computes A=$200k ($2,040) & B=$50k ($6,240).
    class _DeclarativeAdds(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR
                adds = ["employment_income"]

            self.update_variable(taxable_income)

    sim_adds = Simulation(
        tax_benefit_system=_DeclarativeAdds(NewZealandTaxBenefitSystem()),
        situation=sit_post,
    )
    assert list(sim_adds.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
        [2_040.0, 6_240.0], abs=0.01
    )

    # 2. sim.set_input("taxable_income", 2027, [230_000, 50_000]) supersedes original partial mask.
    sim_set = Simulation(
        tax_benefit_system=_ReplacementFormula(NewZealandTaxBenefitSystem()),
        situation=sit_post,
    )
    sim_set.set_input("taxable_income", 2027, [230_000.0, 50_000.0])
    assert list(sim_set.calculate("familyboost_tax_credit", 2027)) == pytest.approx(
        [0.0, 6_240.0], abs=0.01
    )

    # 3a. gov.abolitions.taxable_income abolishes taxable_income -> $6,240 even with $200k wages.
    class _AbolishParam(Reform):
        def apply(self):
            def _modify(parameters):
                parameters.gov.abolitions.taxable_income.update(
                    period="year:2000:100", value=True
                )
                return parameters

            self.modify_parameters(_modify)

    sim_abol = Simulation(
        tax_benefit_system=_AbolishParam(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_abol.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        6_240.0, abs=0.01
    )

    # 3b. Neutralized variable with reformed default_value = 200_000 uses $200k -> $2,040.
    class _NeutralNonZeroDefault(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                default_value = 200_000.0

            self.update_variable(taxable_income)
            self.neutralize_variable("taxable_income")

    sim_nzdef = Simulation(
        tax_benefit_system=_NeutralNonZeroDefault(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_nzdef.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )

    # 4a. Column-shaped (n, 1) replacement formula result does not raise broadcasting error.
    class _ColumnShapeReform(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR

                def formula(person, period):
                    return person("employment_income", period).reshape((-1, 1))

            self.update_variable(taxable_income)

    sim_col = Simulation(
        tax_benefit_system=_ColumnShapeReform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 200_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_col.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        2_040.0, abs=0.01
    )

    # 4b. Formula returning None with carry-over keeps prior $230k input -> $0 credit.
    class _NoneFormulaReform(Reform):
        def apply(self):
            class taxable_income(Variable):
                value_type = float
                entity = Person
                definition_period = YEAR

                def formula(person, period):
                    return None

            self.update_variable(taxable_income)

    tbs_carry = _NoneFormulaReform(NewZealandTaxBenefitSystem())
    tbs_carry.auto_carry_over_input_variables = True
    sim_carry = Simulation(
        tax_benefit_system=tbs_carry,
        situation={
            "people": {
                "a": {
                    "age": {"2026": 34, "2027": 35},
                    "taxable_income": {"2026": 230_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_carry.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=0.01
    )

    # 4c. Period after var.end with carry-over keeps valid prior-year $230k input -> $0 credit.
    class _EndedFormulaReform(Reform):
        def apply(self):
            class taxable_income(self.variables["taxable_income"].__class__):
                end = "2026-12-31"

            self.update_variable(taxable_income)

    tbs_dated = _EndedFormulaReform(NewZealandTaxBenefitSystem())
    tbs_dated.auto_carry_over_input_variables = True
    sim_dated = Simulation(
        tax_benefit_system=tbs_dated,
        situation={
            "people": {
                "a": {
                    "age": {"2026": 34, "2027": 35},
                    "taxable_income": {"2026": 230_000},
                    "familyboost_annual_ece_fees": {"2027": 16_000},
                }
            }
        },
    )
    assert sim_dated.calculate("familyboost_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=0.01
    )
