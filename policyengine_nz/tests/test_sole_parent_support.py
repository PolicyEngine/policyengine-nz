"""Tests for Sole Parent Support (SSA 2018 ss 29-33, Sch 4 Pt 2) and cross-program links."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation, system=None):
    return Simulation(
        tax_benefit_system=system or NewZealandTaxBenefitSystem(),
        situation=situation,
    )


@pytest.mark.parametrize(
    ("date_str", "expected"),
    [
        ("2022-04-01", 440.96),
        ("2023-03-31", 440.96),
        ("2023-04-01", 472.79),
        ("2024-04-01", 494.80),
        ("2025-04-01", 505.80),
        ("2026-04-01", 521.52),
        ("2027-01-01", 521.52),
    ],
)
def test_sps_statutory_rate_dates(date_str, expected):
    system = NewZealandTaxBenefitSystem()
    rate = system.parameters(
        date_str
    ).gov.msd.sole_parent_support.payment_rates.rates.weekly
    assert float(rate) == pytest.approx(expected)


def test_sps_full_rate_and_tax_gross_up():
    # 2026-27 (bare year 2027): $521.52/wk * 52 = $27,119.04 net.
    # Independently inverted against 2026-27 tax brackets:
    #   Bracket 1: $0-$15,600 at 10.5% -> tax $1,638.00, net $13,962.00.
    #   Remaining net: $27,119.04 - $13,962.00 = $13,157.04 at 17.5% marginal
    #   -> gross above $15,600 = $13,157.04 / 0.825 = $15,947.9272727...
    #   -> tax = $1,638.00 + $15,947.9272727... * 0.175 = $4,428.8872727...
    #   -> gross = $31,547.9272727...
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                }
            }
        }
    )
    expected_net = 27_119.04
    expected_tax = 1_638.00 + (expected_net - 13_962.00) * (0.175 / 0.825)
    expected_gross = expected_net + expected_tax

    assert sim.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        expected_net, abs=0.01
    )
    assert sim.calculate("sole_parent_support_tax", 2027)[0] == pytest.approx(
        expected_tax, abs=0.01
    )
    assert sim.calculate("taxable_income", 2027)[0] == pytest.approx(
        expected_gross, abs=0.01
    )
    assert sim.calculate("family_scheme_income", 2027)[0] == pytest.approx(
        expected_gross, abs=0.01
    )


def test_sps_income_test_1_and_childcare_disregard_cl2():
    # Weekly assessable income = $300, childcare earnings = $30 -> capped at $20 disregard
    # Net assessable = $280 -> Income Test 1: ($250-$160)*0.30 + ($280-$250)*0.70 = $27 + $21 = $48
    # Weekly net payment = 521.52 - 48 = 473.52 -> annual = 24,623.04
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 28},
                    "receiving_sole_parent_support": {"2027": True},
                    "sole_parent_support_weekly_assessable_income": {"2027": 300},
                    "sole_parent_support_childcare_earnings_weekly": {"2027": 30},
                }
            }
        }
    )
    assert sim.calculate("sole_parent_support_weekly_income_disregard", 2027)[
        0
    ] == pytest.approx(20.0)
    assert sim.calculate("sole_parent_support_weekly_income_test_reduction", 2027)[
        0
    ] == pytest.approx(48.0)
    assert sim.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        473.52 * 52.0, abs=0.01
    )


def test_sps_exact_cents_and_msd_annual_cutout():
    # Case 1: $190.01 override - $10.01 childcare = $180.00 -> ($180 - $160)*0.30 = $6.00/wk
    # The published annual cut-out still leaves 32 cents a week at $956 counted.
    sim = _sim(
        {
            "people": {
                "cents_case": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "sole_parent_support_weekly_assessable_income": {"2027": 190.01},
                    "sole_parent_support_childcare_earnings_weekly": {"2027": 10.01},
                },
                "cutout_case": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "employment_income": {"2027": 49_736},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["cents_case"]},
                "bu2": {"adults": ["cutout_case"]},
            },
            "households": {
                "h1": {"members": ["cents_case"]},
                "h2": {"members": ["cutout_case"]},
            },
        }
    )
    reductions = sim.calculate("sole_parent_support_weekly_income_test_reduction", 2027)
    payments = sim.calculate("sole_parent_support", 2027)
    assert reductions[0] == pytest.approx(6.0, abs=1e-4)
    assert payments[0] == pytest.approx((521.52 - 6.0) * 52.0, abs=0.01)
    assert payments[1] == pytest.approx(16.64, abs=1e-6)


def test_sps_auto_derives_weekly_income_from_annual_earnings():
    # $13,000/yr = $250/wk -> Income Test 1 = ($250 - $160) * 0.30 = $27/wk
    # Weekly net = 521.52 - 27 = 494.52
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "receiving_sole_parent_support": {"2027": True},
                    "employment_income": {"2027": 13_000},
                }
            }
        }
    )
    assert sim.calculate("sole_parent_support_weekly_income_test_reduction", 2027)[
        0
    ] == pytest.approx(27.0)
    assert sim.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        494.52 * 52.0, abs=0.01
    )


def test_sps_age_gate_and_partnered_income_fallback():
    # Under-20 pays $0 (s 29(d)).
    # Admitted partnered grant (e.g. s 30(d)/(e)) with linked partner earning $300/wk ($15,600/yr)
    # includes partner income in Income Test 1 -> $62/wk reduction -> $459.52/wk.
    # Explicit override of $0 models MSD Sch 4 Pt 2 cl 3 disregard -> full $521.52/wk.
    sim = _sim(
        {
            "people": {
                "under_20": {
                    "age": {"2027": 19},
                    "receiving_sole_parent_support": {"2027": True},
                },
                "claimant_linked": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "partner_linked": {
                    "age": {"2027": 32},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 15_600},
                },
                "claimant_override": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "sole_parent_support_weekly_assessable_income": {"2027": 0},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["under_20"]},
                "bu2": {"adults": ["claimant_linked", "partner_linked"]},
                "bu3": {"adults": ["claimant_override"]},
            },
            "households": {
                "h1": {"members": ["under_20"]},
                "h2": {"members": ["claimant_linked", "partner_linked"]},
                "h3": {"members": ["claimant_override"]},
            },
        }
    )
    sps = sim.calculate("sole_parent_support", 2027)
    assert sps[0] == pytest.approx(0.0)
    assert sps[1] == pytest.approx((521.52 - 62.0) * 52.0, abs=0.01)
    assert sps[3] == pytest.approx(521.52 * 52.0, abs=0.01)


def test_sps_partnered_without_linked_partner_requires_assessed_income():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="sole_parent_support_weekly_assessable_income"
    ):
        sim.calculate("sole_parent_support", 2027)


def test_sps_infinite_and_invalid_negative_assessable_income():
    # +inf assessable income yields $0 (never falls back to $0 earnings and pays full benefit).
    sim_posinf = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "sole_parent_support_weekly_assessable_income": {"2027": np.inf},
                }
            }
        }
    )
    assert sim_posinf.calculate("sole_parent_support", 2027)[0] == pytest.approx(0.0)

    # Non-sentinel negative overrides (-50, -inf) raise ValueError.
    for bad_val in (-50.0, -np.inf):
        sim_bad = _sim(
            {
                "people": {
                    "parent": {
                        "age": {"2027": 30},
                        "receiving_sole_parent_support": {"2027": True},
                        "sole_parent_support_weekly_assessable_income": {
                            "2027": bad_val
                        },
                    }
                }
            }
        )
        with pytest.raises(ValueError, match="non-negative or -1"):
            sim_bad.calculate("sole_parent_support", 2027)


def test_sps_excludes_ietc_with_eligible_control():
    # Control: $30,000 employment income, no SPS -> eligible for full $520 IETC.
    # With SPS (abated at $30,000/yr = $576.92/wk -> reduction $255.85/wk -> SPS > 0): IETC = $0.
    base_person = {"age": {"2027": 30}, "employment_income": {"2027": 30_000}}
    sim_ctrl = _sim({"people": {"p": base_person}})
    assert sim_ctrl.calculate("independent_earner_tax_credit", 2027)[
        0
    ] == pytest.approx(520.0, abs=0.01)

    sim_sps = _sim(
        {
            "people": {
                "p": {**base_person, "receiving_sole_parent_support": {"2027": True}}
            }
        }
    )
    assert sim_sps.calculate("sole_parent_support", 2027)[0] > 0.0
    assert sim_sps.calculate("independent_earner_tax_credit", 2027)[0] == pytest.approx(
        0.0
    )


def test_sps_excludes_mftc_with_eligible_control():
    # Control: sole parent working 20 hrs/wk earning $15,000 with 1 child -> positive MFTC.
    # With SPS paid at $600/wk explicit assessable income (small positive SPS so total
    # family income stays well below the MFTC threshold): MFTC would be ~$11,177 without
    # the SPS receipt exclusion, and drops to $0 because of the exclusion.
    def _sit(with_sps: bool):
        p = {
            "age": {"2027": 30},
            "employment_income": {"2027": 15_000},
            "mftc_paye_hours_per_week": {"2027": 20},
            "in_work_tax_credit_earner": {"2027": True},
        }
        if with_sps:
            p["receiving_sole_parent_support"] = {"2027": True}
            p["sole_parent_support_weekly_assessable_income"] = {"2027": 600}
        return {
            "people": {"parent": p, "child": {"age": {"2027": 5}}},
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }

    assert _sim(_sit(False)).calculate("minimum_family_tax_credit", 2027)[0] > 0.0
    sim_sps = _sim(_sit(True))
    assert sim_sps.calculate("sole_parent_support", 2027)[0] > 0.0
    assert sim_sps.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(0.0)


def test_sps_iwtc_checks_actual_payment_not_grant_flag():
    def _sit(extra_parent):
        return {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 40_000},
                    "in_work_tax_credit_earner": {"2027": True},
                    **extra_parent,
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }

    # Control: no SPS -> positive IWTC.
    ctrl_iwtc = _sim(_sit({})).calculate("in_work_tax_credit", 2027)[0]
    assert ctrl_iwtc > 0.0

    # Positive SPS payment -> IWTC = $0.
    sim_paid = _sim(_sit({"receiving_sole_parent_support": {"2027": True}}))
    assert sim_paid.calculate("sole_parent_support", 2027)[0] > 0.0
    assert sim_paid.calculate("in_work_tax_credit", 2027)[0] == pytest.approx(0.0)

    # Fully abated SPS grant ($0 payment) -> IWTC is NOT excluded!
    sim_abated = _sim(
        _sit(
            {
                "receiving_sole_parent_support": {"2027": True},
                "sole_parent_support_weekly_assessable_income": {"2027": 1_000},
            }
        )
    )
    assert sim_abated.calculate("sole_parent_support", 2027)[0] == pytest.approx(0.0)
    assert sim_abated.calculate("in_work_tax_credit", 2027)[0] == pytest.approx(
        ctrl_iwtc, abs=0.01
    )

    # Direct positive sole_parent_support input without grant flag -> IWTC = $0.
    sim_direct = _sim(_sit({"sole_parent_support": {"2027": 5_000}}))
    assert sim_direct.calculate("in_work_tax_credit", 2027)[0] == pytest.approx(0.0)


def test_sps_accommodation_supplement_single_partnered_and_reciprocal():
    # 1. Single SPS in Area 1 with 1 child (age 5), $550/wk rent, $0 cash assets:
    #    Base rate = $521.52 + $7,921/52 = $673.8469...
    #    Entry threshold = floor(0.25 * $673.8469...) = $168.00
    #    Raw AS = 0.70 * ($550 - $168) = $267.40 -> capped at Area 1 sole-parent max ($235) -> $12,220/yr
    sim_single = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 550},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    expected_base = 521.52 + 7_921.0 / 52.0
    assert sim_single.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(expected_base, abs=0.01)
    assert sim_single.calculate("accommodation_supplement", 2027)[0] == pytest.approx(
        235.0 * 52.0, abs=0.01
    )

    # 2. Partnered SPS (Reg 17(2)(d)) with unpaid partner, 1 child (age 5), $350/wk rent, $0 cash assets:
    #    Base rate = $521.52 + $7,921/52 = $673.85 (NOT Jobseeker couple $821.73!)
    #    Entry threshold = floor(0.25 * 673.8469...) = $168 -> 0.70 * (350 - 168) = $127.40 -> ceil = $128/wk = $6,656/yr
    sim_partnered = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "partner": {
                    "age": {"2027": 32},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {
                "f": {"parents": ["parent", "partner"], "children": ["child"]}
            },
            "benefit_units": {
                "bu": {"adults": ["parent", "partner"], "children": ["child"]}
            },
        }
    )
    assert sim_partnered.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(expected_base, abs=0.01)
    assert sim_partnered.calculate("accommodation_supplement", 2027)[
        0
    ] == pytest.approx(6_656.0, abs=0.01)

    # 3. Reciprocal: linked partner on Jobseeker Support + claimant on SPS -> valid positive base (never -1!)
    sim_js_sps = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {
                "f": {"parents": ["js_partner", "sps_partner"], "children": ["child"]}
            },
            "benefit_units": {
                "bu": {"adults": ["js_partner", "sps_partner"], "children": ["child"]}
            },
        }
    )
    # Jobseeker clause 1(g) partnered-with-children ($334.70) + SPS ($521.52) + FTC ($7,921/52)
    js_partner_base = sim_js_sps.calculate(
        "accommodation_supplement_weekly_base_rate", 2027
    )[0]
    sps_partner_base = sim_js_sps.calculate(
        "accommodation_supplement_weekly_base_rate", 2027
    )[1]
    assert js_partner_base > 0.0
    assert js_partner_base == pytest.approx(sps_partner_base, abs=0.01)


def test_sps_pre_2022_taxable_and_family_scheme_income_raise():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2022": 30},
                    "receiving_sole_parent_support": {"2022": True},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="Sole Parent Support.*1 April 2022"):
        sim.calculate("taxable_income", 2022)
    with pytest.raises(ValueError, match="Sole Parent Support.*1 April 2022"):
        sim.calculate("family_scheme_income", 2022)


def test_sps_exact_2025_26_cutout_preserves_iwtc_and_pre_2022_grant_blocks_iwtc():
    # 1. Exact 2025-26 MSD cut-out ($48,568/yr = $934/wk -> $505.80 reduction == $505.80 rate):
    #    must produce exact $0.00 SPS (no float32 residue) and preserve IWTC!
    sim_cutout = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2026": 30},
                    "employment_income": {"2026": 48_568},
                    "receiving_sole_parent_support": {"2026": True},
                    "in_work_tax_credit_earner": {"2026": True},
                },
                "child": {"age": {"2026": 5}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_cutout.calculate("sole_parent_support", 2026)[0] == 0.0
    assert sim_cutout.calculate("in_work_tax_credit", 2026)[0] > 0.0

    # 2. Pre-2022 (bare 2022) with family_income override: grant flag still blocks IWTC.
    sim_2022 = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2022": 30},
                    "receiving_sole_parent_support": {"2022": True},
                    "in_work_tax_credit_earner": {"2022": True},
                },
                "child": {"age": {"2022": 5}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "family_income": {"2022": 40_000},
                }
            },
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_2022.calculate("in_work_tax_credit", 2022)[0] == pytest.approx(0.0)


def test_sps_abated_grant_direct_payment_is_sole_parent_and_living_apart_links():
    # 1. Fully abated SPS grant ($1,000/wk) + Jobseeker partner in Area 1 ($350/wk rent):
    #    Jobseeker partner keeps clause 1(g) + FTC ($487.03 base -> $8,320/yr AS), never -1!
    sim_abated_as = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "sole_parent_support_weekly_assessable_income": {"2027": 1_000},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {
                "f": {"parents": ["js_partner", "sps_partner"], "children": ["child"]}
            },
            "benefit_units": {
                "bu": {"adults": ["js_partner", "sps_partner"], "children": ["child"]}
            },
        }
    )
    assert sim_abated_as.calculate("sole_parent_support", 2027)[1] == 0.0
    assert sim_abated_as.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(334.70 + 7_921.0 / 52.0, abs=0.01)
    assert sim_abated_as.calculate("accommodation_supplement", 2027)[
        0
    ] == pytest.approx(8_320.0, abs=0.01)

    # 2. Direct positive sole_parent_support input + is_sole_parent=True on SPS partner:
    #    Jobseeker partner still takes clause 1(g) with children ($334.70/wk),
    #    and does NOT pay half of clause 1(j) to the SPS partner!
    sim_direct_js = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "sole_parent_support": {"2027": 20_000},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                },
                "child": {"age": {"2027": 5}},
            },
            "benefit_units": {
                "bu": {"adults": ["js_partner", "sps_partner"], "children": ["child"]}
            },
        }
    )
    js_amounts = sim_direct_js.calculate("jobseeker_support", 2027)
    assert js_amounts[0] == pytest.approx(334.70 * 52.0, abs=0.01)
    assert js_amounts[1] == pytest.approx(0.0)

    # 3. Linked partners in one benefit unit living in separate households:
    #    fallback derives combined income without raising missing-partner error.
    sim_apart = _sim(
        {
            "people": {
                "sps_claimant": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "apart_partner": {
                    "age": {"2027": 32},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 15_600},
                },
            },
            "benefit_units": {"bu": {"adults": ["sps_claimant", "apart_partner"]}},
            "households": {
                "h1": {"members": ["sps_claimant"]},
                "h2": {"members": ["apart_partner"]},
            },
        }
    )
    assert sim_apart.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        (521.52 - 62.0) * 52.0, abs=0.01
    )


def test_sps_jobseeker_isolation_sole_parent_child_evidence_as_equivalence_and_2022_direct_iwtc():
    # 1. Unrelated SPS record with unlinked partner in another BU must NOT cause
    #    Jobseeker Support calculation to fail!
    sim_iso = _sim(
        {
            "people": {
                "js_single": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "unrelated_sps": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {
                "bu_js": {"adults": ["js_single"]},
                "bu_sps": {"adults": ["unrelated_sps"]},
            },
            "households": {
                "h_js": {"members": ["js_single"]},
                "h_sps": {"members": ["unrelated_sps"]},
            },
        }
    )
    assert sim_iso.calculate("jobseeker_support", 2027)[0] == pytest.approx(
        372.55 * 52.0, abs=0.01
    )

    # 2. Linked SPS partner with ONLY is_sole_parent=True (no child entity):
    #    Jobseeker claimant still gets partnered-with-children clause 1(g) ($334.70/wk).
    sim_sp_flag = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "sole_parent_support": {"2027": 20_000},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["js_partner", "sps_partner"]}},
        }
    )
    assert sim_sp_flag.calculate("jobseeker_support", 2027)[0] == pytest.approx(
        334.70 * 52.0, abs=0.01
    )

    # 3. AS treats direct SPS payment identically to an SPS grant when SPS partner
    #    is marked NON_BENEFICIARY: Jobseeker claimant gets $487.03 base / $8,320 AS.
    sim_as_direct = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "sole_parent_support": {"2027": 20_000},
                    "has_partner": {"2027": True},
                    "accommodation_supplement_beneficiary_status": {
                        "2027": "NON_BENEFICIARY"
                    },
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "families": {
                "f": {"parents": ["js_partner", "sps_partner"], "children": ["child"]}
            },
            "benefit_units": {
                "bu": {"adults": ["js_partner", "sps_partner"], "children": ["child"]}
            },
        }
    )
    assert sim_as_direct.calculate("accommodation_supplement_weekly_base_rate", 2027)[
        0
    ] == pytest.approx(334.70 + 7_921.0 / 52.0, abs=0.01)
    assert sim_as_direct.calculate("accommodation_supplement", 2027)[
        0
    ] == pytest.approx(8_320.0, abs=0.01)

    # 4. Pre-2022 (bare 2022) direct SPS payment also blocks IWTC.
    sim_2022_direct = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2022": 30},
                    "sole_parent_support": {"2022": 1_000},
                    "in_work_tax_credit_earner": {"2022": True},
                },
                "child": {"age": {"2022": 5}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "family_income": {"2022": 40_000},
                }
            },
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_2022_direct.calculate("in_work_tax_credit", 2022)[0] == pytest.approx(
        0.0
    )

    # 5. Adding a direct SPS payment on a simulation branch invalidates cached
    #    Jobseeker Support so the SPS partner drops to $0 Jobseeker.
    sim_branch_base = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "b": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                },
                "c": {"age": {"2027": 5}},
            },
            "benefit_units": {"bu": {"adults": ["a", "b"], "children": ["c"]}},
        }
    )
    assert list(sim_branch_base.calculate("jobseeker_support", 2027)) == pytest.approx(
        [334.70 * 52.0, 334.70 * 52.0, 0.0], abs=0.01
    )
    branch = sim_branch_base.get_branch("direct_sps")
    branch.set_input("sole_parent_support", 2027, [0.0, 20_000.0, 0.0])
    assert list(branch.calculate("jobseeker_support", 2027)) == pytest.approx(
        [334.70 * 52.0, 0.0, 0.0], abs=0.01
    )

    # 6. Accommodation Supplement recognizes a linked SPS partner's
    #    is_sole_parent=True as child evidence so both partners get identical
    #    Regulation 17(2)(d) base rates ($334.70 + $521.52 + FTC benchmark)
    #    and identical Accommodation Supplement.
    sim_as_partner_sp = _sim(
        {
            "people": {
                "js_partner": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 300},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 300},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
            },
            "benefit_units": {"bu": {"adults": ["js_partner", "sps_partner"]}},
        }
    )
    expected_base = 334.70 + 521.52 + 7_921.0 / 52.0
    assert list(
        sim_as_partner_sp.calculate("accommodation_supplement_weekly_base_rate", 2027)
    ) == pytest.approx([expected_base, expected_base], abs=0.01)
    assert list(
        sim_as_partner_sp.calculate("accommodation_supplement", 2027)
    ) == pytest.approx([1_768.0, 1_768.0], abs=0.01)

    # 7. Column-shaped direct SPS input [[0], [20000]] in 2021 does NOT crash
    #    Accommodation Supplement for an unrelated applicant.
    sim_col_sps = _sim(
        {
            "people": {
                "applicant": {
                    "age": {"2021": 35},
                    "accommodation_supplement_area": {"2021": 1},
                    "accommodation_supplement_weekly_costs": {"2021": 350},
                    "accommodation_supplement_assessed_weekly_base_rate": {"2021": 500},
                    "accommodation_supplement_beneficiary_status": {
                        "2021": "BENEFICIARY"
                    },
                    "accommodation_supplement_cash_assets": {"2021": 0},
                },
                "other": {"age": {"2021": 30}},
            },
            "benefit_units": {
                "bu1": {"adults": ["applicant"]},
                "bu2": {"adults": ["other"]},
            },
        }
    )
    sim_col_sps.set_input("sole_parent_support", 2021, [[0.0], [20_000.0]])
    assert sim_col_sps.calculate("accommodation_supplement", 2021)[0] == pytest.approx(
        8_216.0, abs=0.01
    )

    # 8. SPS-side AS base rate counts a linked Jobseeker partner's clause 6
    #    sole-parent rate ($521.52) rather than clause 1(g) ($334.70).
    sim_cl6_sps = _sim(
        {
            "people": {
                "js_cl6": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "sps_partner": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "child": {"age": {"2027": 5}},
            },
            "benefit_units": {
                "bu": {"adults": ["js_cl6", "sps_partner"], "children": ["child"]}
            },
        }
    )
    expected_cl6_base = 521.52 + 521.52 + 7_921.0 / 52.0
    assert list(
        sim_cl6_sps.calculate("accommodation_supplement_weekly_base_rate", 2027)[:2]
    ) == pytest.approx([expected_cl6_base, expected_cl6_base], abs=0.01)
    assert list(
        sim_cl6_sps.calculate("accommodation_supplement", 2027)[:2]
    ) == pytest.approx([1_872.0, 1_872.0], abs=0.01)

    # 9. Column-shaped direct SPS input [[0], [20000]] in 2027 does NOT crash AS.
    sim_col_2027 = _sim(
        {
            "people": {
                "applicant": {
                    "age": {"2027": 35},
                    "accommodation_supplement_area": {"2027": 1},
                    "accommodation_supplement_weekly_costs": {"2027": 350},
                    "accommodation_supplement_assessed_weekly_base_rate": {"2027": 500},
                    "accommodation_supplement_beneficiary_status": {
                        "2027": "BENEFICIARY"
                    },
                    "accommodation_supplement_cash_assets": {"2027": 0},
                },
                "other": {"age": {"2027": 30}},
            },
            "benefit_units": {
                "bu1": {"adults": ["applicant"]},
                "bu2": {"adults": ["other"]},
            },
        }
    )
    sim_col_2027.set_input("sole_parent_support", 2027, [[0.0], [20_000.0]])
    assert sim_col_2027.calculate("accommodation_supplement", 2027)[0] == pytest.approx(
        8_216.0, abs=0.01
    )

    # 10. Omitted benefit_units with unrelated partnered SPS recipient in another
    #     household must NOT link across households ($316.97/wk childless rate).
    sim_omitted_hh = _sim(
        {
            "people": {
                "js_a": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                    "jobseeker_partner_has_main_benefit": {"2027": True},
                },
                "sps_b": {
                    "age": {"2027": 30},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                },
            },
            "households": {
                "h1": {"members": ["js_a"]},
                "h2": {"members": ["sps_b"]},
            },
        }
    )
    assert sim_omitted_hh.calculate("jobseeker_support", 2027)[0] == pytest.approx(
        316.97 * 52.0, abs=0.01
    )


@pytest.mark.parametrize(
    "income, childcare, reduction, annual",
    [
        (160.99, 0, 0, 27119.04),
        (161, 0, 0.30, 27103.44),
        (250.99, 0, 27, 25715.04),
        (251, 0, 27.70, 25678.64),
        (300.50, 10.75, 54.30, 24295.44),
        (956.99, 0, 521.20, 16.64),
        (957, 0, 521.90, 0),
    ],
)
def test_sps_whole_dollars_after_childcare(income, childcare, reduction, annual):
    parent = {
        "age": {"2027": 30},
        "receiving_sole_parent_support": {"2027": True},
        "sole_parent_support_weekly_assessable_income": {"2027": income},
        "sole_parent_support_childcare_earnings_weekly": {"2027": childcare},
    }
    sim = _sim({"people": {"parent": parent}})
    assert sim.calculate("sole_parent_support_weekly_income_test_reduction", 2027)[
        0
    ] == pytest.approx(reduction, abs=0.001)
    assert sim.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        annual, abs=0.01
    )


def test_sps_matches_sole_parent_jobseeker():
    axis = {"count": 10001, "min": 0, "max": 1000, "period": "2027"}
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "is_sole_parent": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                    "receiving_jobseeker_support": {"2027": True},
                }
            },
            "benefit_units": {"unit": {"adults": ["parent"]}},
            "axes": [
                [
                    dict(axis, name="sole_parent_support_weekly_assessable_income"),
                    dict(axis, name="jobseeker_weekly_assessable_income"),
                ]
            ],
        }
    )
    np.testing.assert_allclose(
        sim.calculate("sole_parent_support", 2027),
        sim.calculate("jobseeker_support", 2027),
        rtol=0,
        atol=0.002,
    )
