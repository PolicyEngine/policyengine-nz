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
    # Rating year 2026-27 (period 2027 or year:2026-07, effective 2026-07-01):
    # - Preceding tax year for default taxable_income is 2026 (1 Apr 2025 - 31 Mar 2026).
    # - Standard threshold $33,210; SuperGold threshold $46,400; max rebate $830.
    # - Base excess $160; formula: min(830, max(0, (rates - 160) * 2/3 - floor(max(0, inc - thr) / 8))).
    sim = _sim(
        {
            "people": {
                # Rates $3,160 -> (3160-160)*2/3 = $2,000; 2026 inc $33,210 -> $0 red -> capped $830.
                "std_cap": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 3_160.0},
                    "employment_income": {"2026": 33_210.0, "2027": 99_000.0},
                },
                # Rates $1,360 -> (1360-160)*2/3 = $800; 2026 inc $34,010 -> excess $800 / 8 = $100 -> $700.
                "std_abated": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "employment_income": {"2026": 34_010.0, "2027": 10_000.0},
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
    # Equivalent July-start rating-year key must produce the exact same awards.
    reb_july = sim.calculate("rates_rebate", "year:2026-07")
    assert list(reb_july) == pytest.approx(
        [830.0, 700.0, 830.0, 800.0, 799.0], abs=0.01
    )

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
    # Linked couple combining preceding-tax-year (2026) taxable_income:
    # $20k + $20k = $40k (even if one carries is_sole_parent=True); thr $33,210 ->
    # excess $6,790; floor(6790/8) = 848; rates $2,560 -> 1600 - 848 = $752.
    sim = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "employment_income": {"2026": 20_000.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                },
                "b": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2026": 20_000.0},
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

    # Non-finite income (+inf and -inf) returns $0; pre-2024-07 period returns $0.
    sim_inf = _sim(
        {
            "people": {
                "a_pos": {
                    "age": {"2027": 45},
                    "employment_income": {"2026": np.inf},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                },
                "a_neg": {
                    "age": {"2027": 45},
                    "taxable_income": {"2026": -np.inf},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                },
            }
        }
    )
    assert list(sim_inf.calculate("rates_rebate", 2027)) == [0.0, 0.0]
    assert sim_inf.calculate("rates_rebate", 2024)[0] == 0.0


def test_rates_rebate_supergold_false_july1_dependants_override_isolation_and_age_carryover():
    # 1. Explicit rates_rebate_is_supergold_cardholder=False overrides age>=65 inference.
    # 2. Automatic dependant counting checks 1 July age (17 on 1 July -> included;
    #    born after 1 July -> excluded) and same-household residence.
    # 3. Applicant with age=66 entered in 2026 keeps SuperGold when an unrelated
    #    person enters age=40 in 2027.
    # 4. Explicit income override skips taxable_income so an unrelated unlinked
    #    SPS household does not abort the calculation.
    sim = _sim(
        {
            "people": {
                "no_sg": {
                    "age": {"2027": 66},
                    "rates_rebate_is_supergold_cardholder": {"2027": False},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 46_400.0},
                },
                "p_turn18": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 33_710.0},
                },
                # Born 2008-10-01 -> 17 on 2026-07-01, turns 18 before 2027-03-31 -> dependant!
                "c_17_on_jul1": {
                    "age": {"2027": 18},
                    "child_birth_date": {"2027": "2008-10-01"},
                },
                "p_after_jul1": {
                    "age": {"2027": 40},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 33_710.0},
                },
                # Born 2026-09-01 -> born after 2026-07-01 -> NOT dependant on 1 July.
                "c_after_jul1": {
                    "age": {"2027": 0},
                    "child_birth_date": {"2027": "2026-09-01"},
                },
                "p_sep_hh": {
                    "age": {"2027": 42},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 33_710.0},
                },
                # Child in same benefit_unit but different household -> NOT resident dependant.
                "c_sep_hh": {"age": {"2027": 10}},
                # Age 66 entered only in 2026 must still qualify as SuperGold in 2027.
                "sg_carried_age": {
                    "age": {"2026": 66},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 35_500.0},
                },
                # Unrelated unlinked partnered SPS recipient whose taxable_income would raise.
                "unrelated_sps": {
                    "age": {"2027": 35},
                    "has_partner": {"2027": True},
                    "receiving_sole_parent_support": {"2027": True},
                },
            },
            "benefit_units": {
                "b0": {"adults": ["no_sg"]},
                "b1": {"adults": ["p_turn18"], "children": ["c_17_on_jul1"]},
                "b2": {"adults": ["p_after_jul1"], "children": ["c_after_jul1"]},
                "b3": {"adults": ["p_sep_hh"], "children": ["c_sep_hh"]},
                "b4": {"adults": ["sg_carried_age"]},
                "b5": {"adults": ["unrelated_sps"]},
            },
            "households": {
                "h0": {"members": ["no_sg"]},
                "h1": {"members": ["p_turn18", "c_17_on_jul1"]},
                "h2": {"members": ["p_after_jul1", "c_after_jul1"]},
                "h3a": {"members": ["p_sep_hh"]},
                "h3b": {"members": ["c_sep_hh"]},
                "h4": {"members": ["sg_carried_age"]},
                "h5": {"members": ["unrelated_sps"]},
            },
        }
    )
    reb = sim.calculate("rates_rebate", 2027)
    # no_sg: standard threshold $33,210, excess $13,190 -> floor/8 = 1648 -> $0.
    assert reb[0] == 0.0
    # p_turn18: 1 dependant -> thr $33,710 -> $0 red -> $800.
    assert reb[1] == pytest.approx(800.0, abs=0.01)
    # p_after_jul1: 0 dependants -> thr $33,210, excess $500 -> floor(500/8)=62 -> $738.
    assert reb[3] == pytest.approx(738.0, abs=0.01)
    # p_sep_hh: child in other household -> 0 dependants -> $738.
    assert reb[5] == pytest.approx(738.0, abs=0.01)
    # sg_carried_age: age 66 carried from 2026 -> SuperGold thr $46,400 -> $800.
    assert reb[7] == pytest.approx(800.0, abs=0.01)


def test_rates_rebate_sol_r2_regressions():
    # 1. Mixed rating-year aliases (bare 2027 and year:2026-07) in the SAME simulation
    #    must both return $514 whether queried as 2027 or year:2026-07.
    sim_alias = _sim(
        {
            "people": {
                "p_bare": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 35_500.0},
                },
                "p_july": {
                    "age": {"year:2026-07": 45},
                    "rates_rebate_is_residential_ratepayer": {"year:2026-07": True},
                    "rates_payable_before_rebate": {"year:2026-07": 1_360.0},
                    "rates_rebate_household_income_override": {
                        "year:2026-07": 35_500.0
                    },
                },
            }
        }
    )
    assert list(sim_alias.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )
    assert list(sim_alias.calculate("rates_rebate", "year:2026-07")) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )

    # 2. Business loss cannot offset wages ($40k wages - $10k loss -> $40k -> $0 rebate);
    #    Accommodation Supplement counts in reportable income; mixed derived + override
    #    claims are not aborted by an unrelated household's invalid 2026 SPS inputs.
    sim_inc = _sim(
        {
            "people": {
                "loss_offset": {
                    "age": {"2027": 45},
                    "employment_income": {"2026": 40_000.0},
                    "self_employment_income": {"2026": -10_000.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                },
                "with_as": {
                    "age": {"2027": 45},
                    "employment_income": {"2026": 33_210.0},
                    "accommodation_supplement": {"2026": 800.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                },
                "override_ok": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 35_500.0},
                },
                "broken_2026_sps": {
                    "age": {"2026": 35},
                    "has_partner": {"2026": True},
                    "receiving_sole_parent_support": {"2026": True},
                },
            },
            "benefit_units": {
                "b1": {"adults": ["loss_offset"]},
                "b2": {"adults": ["with_as"]},
                "b3": {"adults": ["override_ok"]},
                "b4": {"adults": ["broken_2026_sps"]},
            },
            "households": {
                "h1": {"members": ["loss_offset"]},
                "h2": {"members": ["with_as"]},
                "h3": {"members": ["override_ok"]},
                "h4": {"members": ["broken_2026_sps"]},
            },
        }
    )
    reb_inc = sim_inc.calculate("rates_rebate", 2027)
    assert reb_inc[0] == 0.0
    assert reb_inc[1] == pytest.approx(700.0, abs=0.01)
    assert reb_inc[2] == pytest.approx(514.0, abs=0.01)

    # 3. Post-load Simulation.set_input([False, False]) overrides SuperGold inference
    #    both before calculation and on a warm branch after initial calculation.
    sit_set = {
        "people": {
            "a": {
                "age": {"2027": 66},
                "rates_rebate_is_supergold_cardholder": {"2027": False},
                "rates_rebate_is_residential_ratepayer": {"2027": True},
                "rates_payable_before_rebate": {"2027": 1_360.0},
                "rates_rebate_household_income_override": {"2027": 35_500.0},
            },
            "b": {
                "age": {"2027": 66},
                "rates_rebate_is_residential_ratepayer": {"2027": True},
                "rates_payable_before_rebate": {"2027": 1_360.0},
                "rates_rebate_household_income_override": {"2027": 35_500.0},
            },
        }
    }
    sim_fresh = _sim(sit_set)
    sim_fresh.set_input(
        "rates_rebate_is_supergold_cardholder", 2027, np.array([False, False])
    )
    assert list(sim_fresh.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )
    sim_warm = _sim(sit_set)
    assert list(sim_warm.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 800.0], abs=0.01
    )
    branch = sim_warm.get_branch("sg_override")
    branch.set_input(
        "rates_rebate_is_supergold_cardholder", 2027, np.array([False, False])
    )
    assert list(branch.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )

    # 4. Multi-year age carry-over (2025 survives 2026+2027 unrelated ages),
    #    partner with only one has_partner=True combines income, linked partner in
    #    separate household is excluded without raising, and partnered 17yo is excluded.
    sim_links = _sim(
        {
            "people": {
                "age_2025": {
                    "age": {"2025": 66},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 35_500.0},
                },
                "other_26_27": {"age": {"2026": 40, "2027": 41}},
                "one_flag_a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2026": 20_000.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 2_560.0},
                },
                "one_flag_b": {
                    "age": {"2027": 45},
                    "employment_income": {"2026": 20_000.0},
                },
                "sep_a": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2026": 33_210.0},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                },
                "sep_b": {
                    "age": {"2027": 45},
                    "has_partner": {"2027": True},
                    "employment_income": {"2026": 100_000.0},
                },
                "parent_p17": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 33_710.0},
                },
                "child_partnered_17": {
                    "age": {"2027": 17},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {
                "b0": {"adults": ["age_2025"]},
                "b1": {"adults": ["other_26_27"]},
                "b2": {"adults": ["one_flag_a", "one_flag_b"]},
                "b3": {"adults": ["sep_a", "sep_b"]},
                "b4": {"adults": ["parent_p17"], "children": ["child_partnered_17"]},
            },
            "households": {
                "h0": {"members": ["age_2025"]},
                "h1": {"members": ["other_26_27"]},
                "h2": {"members": ["one_flag_a", "one_flag_b"]},
                "h3a": {"members": ["sep_a"]},
                "h3b": {"members": ["sep_b"]},
                "h4": {"members": ["parent_p17", "child_partnered_17"]},
            },
        }
    )
    reb_links = sim_links.calculate("rates_rebate", 2027)
    assert reb_links[0] == pytest.approx(800.0, abs=0.01)
    assert reb_links[2] == pytest.approx(752.0, abs=0.01)
    assert reb_links[4] == pytest.approx(800.0, abs=0.01)
    assert reb_links[6] == pytest.approx(738.0, abs=0.01)

    # 5. Reforming rates_rebate_proportion to 0.5 changes ($1,360 - $160) * 0.5 = $600.
    from policyengine_core.reforms import Reform

    reform = Reform.from_dict(
        {
            "gov.dia.rates_rebate.rates_rebate.rates_rebate_proportion": {
                "2024-07-01.2100-12-31": 0.5
            }
        },
        country_id="nz",
    )
    sim_ref = Simulation(
        tax_benefit_system=reform(NewZealandTaxBenefitSystem()),
        situation={
            "people": {
                "p": {
                    "age": {"2027": 45},
                    "rates_rebate_is_residential_ratepayer": {"2027": True},
                    "rates_payable_before_rebate": {"2027": 1_360.0},
                    "rates_rebate_household_income_override": {"2027": 0.0},
                }
            }
        },
    )
    assert sim_ref.calculate("rates_rebate", 2027)[0] == pytest.approx(600.0, abs=0.01)


def test_birth_date_given_for_one_person_only_loads_and_counts_the_child():
    """A birth date holds for every period, so it can be entered for one person under ETERNITY."""
    parent = {
        "age": {"2027": 45},
        "rates_rebate_is_residential_ratepayer": {"2027": True},
        "rates_payable_before_rebate": {"2027": 1_360.0},
        "rates_rebate_household_income_override": {"2027": 33_710.0},
    }
    rebates = []
    # Born on 1 July 2008, the child is already 18 on 1 July 2026. A day later, still 17.
    for born in ("2008-07-01", "2008-07-02"):
        sim = Simulation(
            tax_benefit_system=CountryTaxBenefitSystem(),
            situation={
                "people": {
                    "parent": parent,
                    "child": {"child_birth_date": {"ETERNITY": born}},
                },
                "benefit_units": {"b": {"adults": ["parent"], "children": ["child"]}},
                "households": {"h": {"members": ["parent", "child"]}},
            },
        )
        rebates.append(sim.calculate("rates_rebate", 2027)[0])
    # (1,360 - 160) x 2/3 = 800. Income is $500 over $33,210, which takes off 62.
    # A dependant raises the threshold by $500, so nothing comes off.
    assert rebates == pytest.approx([738.0, 800.0], abs=0.01)
