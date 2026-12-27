"""Tests for the rates rebate (Rates Rebate Act 1973)."""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz.system import NewZealandTaxBenefitSystem


SYSTEM = NewZealandTaxBenefitSystem()


def _sim(situation: dict) -> Simulation:
    return Simulation(tax_benefit_system=SYSTEM, situation=situation)


def test_rates_rebate_standard_supergold_dependants_and_caps_across_years():
    # Rating year 2026-27 (period 2027, effective 2026-07-01):
    # - The preceding tax year is 2026 (1 Apr 2025 - 31 Mar 2026).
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
                # A card from NZ Super, inc $46,400 (at threshold -> $0 red), rates $3,160 -> $830.
                "supergold": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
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
                    "rates_rebate_supergold_card_status": {
                        "2025": "YES",
                        "2026": "YES",
                    },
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
    # Linked couple combining preceding-tax-year (2026) income:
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
    with pytest.raises(ValueError, match="without a linked partner"):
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


def test_rates_rebate_no_card_july1_dependants_and_override_isolation():
    # 1. NO takes away the card that NZ Super would give.
    # 2. Automatic dependant counting checks 1 July age (17 on 1 July -> included;
    #    born after 1 July -> excluded) and same-household residence.
    # 3. Being 66 gives no card.
    # 4. Explicit income override skips taxable_income so an unrelated unlinked
    #    SPS household does not abort the calculation.
    sim = _sim(
        {
            "people": {
                "no_sg": {
                    "age": {"2027": 66},
                    "receiving_nz_super": {"2027": True},
                    "rates_rebate_supergold_card_status": {"2027": "NO"},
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
                "aged_66": {
                    "age": {"2027": 66},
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
                "b4": {"adults": ["aged_66"]},
                "b5": {"adults": ["unrelated_sps"]},
            },
            "households": {
                "h0": {"members": ["no_sg"]},
                "h1": {"members": ["p_turn18", "c_17_on_jul1"]},
                "h2": {"members": ["p_after_jul1", "c_after_jul1"]},
                "h3a": {"members": ["p_sep_hh"]},
                "h3b": {"members": ["c_sep_hh"]},
                "h4": {"members": ["aged_66"]},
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
    # aged_66: thr $33,210, excess $2,290 -> floor/8 = 286 -> $514.
    assert reb[7] == pytest.approx(514.0, abs=0.01)


def test_rates_rebate_income_branch_and_partner_links():
    # 1. Business loss cannot offset wages ($40k wages - $10k loss -> $40k -> $0 rebate);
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

    # 2. Simulation.set_input of NO for both takes away the card from NZ Super,
    #    both before calculation and on a warm branch after initial calculation.
    sit_set = {
        "people": {
            "a": {
                "age": {"2027": 66},
                "receiving_nz_super": {"2027": True},
                "rates_rebate_supergold_card_status": {"2027": "NO"},
                "rates_rebate_is_residential_ratepayer": {"2027": True},
                "rates_payable_before_rebate": {"2027": 1_360.0},
                "rates_rebate_household_income_override": {"2027": 35_500.0},
            },
            "b": {
                "age": {"2027": 66},
                "receiving_nz_super": {"2027": True},
                "rates_rebate_is_residential_ratepayer": {"2027": True},
                "rates_payable_before_rebate": {"2027": 1_360.0},
                "rates_rebate_household_income_override": {"2027": 35_500.0},
            },
        }
    }
    sim_fresh = _sim(sit_set)
    no_card = np.array(["NO", "NO"])
    sim_fresh.set_input("rates_rebate_supergold_card_status", 2027, no_card)
    assert list(sim_fresh.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )
    sim_warm = _sim(sit_set)
    assert list(sim_warm.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 800.0], abs=0.01
    )
    branch = sim_warm.get_branch("sg_override")
    branch.set_input("rates_rebate_supergold_card_status", 2027, no_card)
    assert list(branch.calculate("rates_rebate", 2027)) == pytest.approx(
        [514.0, 514.0], abs=0.01
    )

    # 3. Being 66 gives no card, partner with only one has_partner=True combines
    #    income, linked partner in separate household is excluded without raising,
    #    and partnered 17yo is excluded.
    sim_links = _sim(
        {
            "people": {
                "aged_66": {
                    "age": {"2027": 66},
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
                "b0": {"adults": ["aged_66"]},
                "b1": {"adults": ["other_26_27"]},
                "b2": {"adults": ["one_flag_a", "one_flag_b"]},
                "b3": {"adults": ["sep_a", "sep_b"]},
                "b4": {"adults": ["parent_p17"], "children": ["child_partnered_17"]},
            },
            "households": {
                "h0": {"members": ["aged_66"]},
                "h1": {"members": ["other_26_27"]},
                "h2": {"members": ["one_flag_a", "one_flag_b"]},
                "h3a": {"members": ["sep_a"]},
                "h3b": {"members": ["sep_b"]},
                "h4": {"members": ["parent_p17", "child_partnered_17"]},
            },
        }
    )
    reb_links = sim_links.calculate("rates_rebate", 2027)
    assert reb_links[0] == pytest.approx(514.0, abs=0.01)
    assert reb_links[2] == pytest.approx(752.0, abs=0.01)
    assert reb_links[4] == pytest.approx(800.0, abs=0.01)
    assert reb_links[6] == pytest.approx(738.0, abs=0.01)

    # 4. Reforming rates_rebate_proportion to 0.5 changes ($1,360 - $160) * 0.5 = $600.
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
        sim = _sim(
            {
                "people": {
                    "parent": parent,
                    "child": {"child_birth_date": {"ETERNITY": born}},
                },
                "benefit_units": {"b": {"adults": ["parent"], "children": ["child"]}},
                "households": {"h": {"members": ["parent", "child"]}},
            }
        )
        rebates.append(sim.calculate("rates_rebate", 2027)[0])
    # (1,360 - 160) x 2/3 = 800. Income is $500 over $33,210, which takes off 62.
    # A dependant raises the threshold by $500, so nothing comes off.
    assert rebates == pytest.approx([738.0, 800.0], abs=0.01)


RATEPAYER = "rates_rebate_is_residential_ratepayer"
RATES = "rates_payable_before_rebate"
INCOME = "rates_rebate_household_income_override"
DEPENDANTS = "rates_rebate_dependants"
CARD = "rates_rebate_supergold_card_status"


def _claimant(rates, year=2027, **inputs):
    """A ratepayer. A plain value is for the rating year, a dict gives its years."""
    given = {"age": 45, RATEPAYER: True, RATES: rates} | inputs
    return _person(year, **given)


def _person(year=2027, **inputs):
    return {
        name: value if isinstance(value, dict) else {str(year): value}
        for name, value in inputs.items()
    }


def _ages(age):
    return {"2026": age - 1, "2027": age}


def _home(adults, children=None):
    """One benefit unit, family and household."""
    children = children or {}
    return {
        "people": adults | children,
        "benefit_units": {"b": {"adults": [*adults], "children": [*children]}},
        "families": {"f": {"parents": [*adults], "children": [*children]}},
        "households": {"h": {"members": [*adults, *children]}},
    }


def _rebates(situation, year=2027):
    return list(_sim(situation).calculate("rates_rebate", year))


def _approx(*amounts):
    return pytest.approx(list(amounts), abs=0.005)


# Page 1 of the national application form for 2026-27, without dependants:
# income, rates, card and rebate.
OFFICIAL_FIGURES = [
    (47_000, 4_000, "NO", 830.00),
    (50_000, 4_000, "NO", 462.00),
    (53_000, 4_000, "NO", 87.00),
    (59_000, 6_000, "NO", 670.33),
    (62_000, 6_000, "NO", 295.33),
    (71_000, 8_000, "NO", 503.67),
    (61_000, 4_000, "YES", 735.00),
    (73_000, 6_000, "YES", 568.33),
    (85_000, 8_000, "YES", 401.67),
]


def test_official_figures():
    people = {
        str(i): _claimant(rates, **{INCOME: income, CARD: card})
        for i, (income, rates, card, _) in enumerate(OFFICIAL_FIGURES)
    }
    expected = [row[-1] for row in OFFICIAL_FIGURES]
    assert _rebates({"people": people}) == _approx(*expected)
    # Later years keep the amounts of 2026-27 until a new order.
    later = {
        name: {
            key: {"2028": value for value in years.values()}
            for key, years in person.items()
        }
        for name, person in people.items()
    }
    assert _rebates({"people": later}, 2028) == _approx(*expected)


@pytest.mark.parametrize(
    "year, card, threshold, rates, most",
    [
        (2025, "NO", 31_510, 1_345, 790),
        (2025, "YES", 31_510, 1_345, 790),
        (2026, "NO", 32_210, 1_360, 800),
        (2026, "YES", 45_000, 1_360, 800),
        (2027, "NO", 33_210, 1_360, 800),
        (2027, "YES", 46_400, 1_360, 800),
    ],
)
def test_only_whole_eights_over_the_threshold_count(year, card, threshold, rates, most):
    people = {
        str(over): _claimant(rates, year, **{INCOME: threshold + over, CARD: card})
        for over in (0, 7.99, 8)
    }
    assert _rebates({"people": people}, year) == _approx(most, most, most - 1)


def _sole_parent(child_ages=None, **inputs):
    # Wages of 33,210 are below the point where the credits of 2025-26 abate.
    inputs = {"age": _ages(40), "employment_income": {"2026": 33_210}} | inputs
    parent = _claimant(inputs.pop("rates", 1_360), **inputs)
    return _home({"p": parent}, {"c": _person(age=child_ages or _ages(8))})


def test_working_for_families_counts_as_income_but_not_the_family_tax_credit():
    # In-Work Tax Credit 5,070: income 38,280, threshold 33,710, cut 571.
    assert _rebates(_sole_parent())[0] == pytest.approx(229)
    # Minimum Family Tax Credit 35,316 - (33,210 - 4,719.75) = 6,825.75: cut 1,424.
    hours = {"work_hours_per_week": {"2026": 40}, "rates": 2_560}
    assert _rebates(_sole_parent(**hours))[0] == pytest.approx(176)
    # Best Start 3,838: income 42,118, cut 1,051.
    assert _rebates(_sole_parent(_ages(2), rates=2_560))[0] == pytest.approx(549)


def test_a_couple_counts_each_family_once_in_any_order():
    parent = _claimant(
        1_360, age=_ages(40), employment_income={"2026": 33_210}, has_partner=True
    )
    partner = _person(age=_ages(38), has_partner=True)
    child = _person(age=_ages(8))
    for adults in ({"p": parent, "q": partner}, {"q": partner, "p": parent}):
        sim = _sim(_home(adults, {"c": child}))
        assert sorted(sim.calculate("rates_rebate", 2027)) == _approx(0, 0, 229)

    # Caregivers of different families: 33,210 + 5,070 + Best Start of 3,838 =
    # 42,118. Two dependants give a threshold of 34,210 and a cut of 988.
    parent = parent | {RATES: {"2027": 2_560}}
    baby = _person(age=_ages(2))
    people = {"p": parent, "q": partner, "c": child, "d": baby}
    for order in ("pqcd", "dcqp", "qdpc"):
        situation = {
            "people": {name: people[name] for name in order},
            "benefit_units": {"b": {"adults": ["p", "q"], "children": ["c", "d"]}},
            "families": {
                "f": {"parents": ["p"], "children": ["c"]},
                "g": {"parents": ["q"], "children": ["d"]},
            },
            "households": {"h": {"members": [*order]}},
        }
        assert sorted(_rebates(situation)) == _approx(0, 0, 0, 612)


def test_credits_of_an_unrelated_household_do_not_count():
    # Without families, Core puts everybody in the run in one.
    situation = _sole_parent()
    del situation["families"], situation["benefit_units"]
    situation["people"]["s"] = _claimant(
        1_360, age=_ages(45), employment_income={"2026": 33_210}
    )
    situation["households"]["i"] = {"members": ["s"]}
    assert _rebates(situation)[2] == pytest.approx(800)


def test_who_has_the_card():
    # The cut is 848 under the ordinary threshold, and nothing with the card.
    income = {INCOME: 40_000}
    people = {
        "aged_66": _claimant(1_360, age=66, **income),
        "nz_super": _claimant(1_360, age=66, receiving_nz_super=True, **income),
        "yes": _claimant(1_360, age=66, **{CARD: "YES"}, **income),
        "no": _claimant(
            1_360, age=66, receiving_nz_super=True, **{CARD: "NO"}, **income
        ),
        "veteran": _claimant(1_360, age=63, receiving_veterans_pension=True, **income),
    }
    assert _rebates({"people": people}) == _approx(0, 800, 800, 0, 800)
    # A partner's card doesn't count.
    adults = {
        "p": _claimant(1_360, age=60, has_partner=True, **income),
        "q": _person(age=70, has_partner=True, receiving_nz_super=True),
    }
    assert _rebates(_home(adults)) == [0, 0]


def test_nz_super_of_the_year_before_counts_before_tax():
    # 52 x 627.14 + 15,000 = 47,611.28: a cut of 151.
    person = _claimant(
        1_360,
        age=_ages(70),
        receiving_nz_super={"2026": True, "2027": True},
        living_alone={"2026": True},
        employment_income={"2026": 15_000},
    )
    assert _rebates({"people": {"p": person}}) == _approx(649)


def test_a_benefit_counts_with_the_tax_paid_on_it():
    # 15,000 + 20,000 + 2,500 = 37,500: a cut of 536.
    person = _claimant(
        1_360,
        employment_income={"2026": 15_000},
        jobseeker_support={"2026": 20_000},
        jobseeker_support_tax={"2026": 2_500},
    )
    assert _rebates({"people": {"p": person}}) == _approx(264)


def test_supported_living_payment_counts_from_its_first_year():
    # A couple gets 18,757.44 each after tax, 21,412.65 before: 42,825.30.
    # 2/3 x (2,560 - 160) = 1,600, less (42,825.30 - 33,210) / 8 = 1,201.
    ages = {"2027": 45, "2028": 46}
    adult = {
        "age": ages,
        "has_partner": {"2027": True, "2028": True},
        "receiving_supported_living_payment": {"2027": True},
    }
    home = _home({"p": _claimant(2_560, 2028, **adult), "s": _person(**adult)})
    assert _rebates(home, 2028)[0] == pytest.approx(399)


def test_supported_living_payment_entered_for_one_of_two():
    # 20,000 + 18,757.44 + tax of 2,655.21 = 41,412.65: a cut of 1,025.
    adult = {
        "age": {"2027": 45, "2028": 46},
        "has_partner": {"2027": True, "2028": True},
    }
    ratepayer = _claimant(2_560, 2028, employment_income={"2027": 20_000}, **adult)
    partner = _person(supported_living_payment={"2027": 18_757.44}, **adult)
    home = _home({"p": ratepayer, "s": partner})
    assert _rebates(home, 2028)[0] == pytest.approx(575)


def test_supported_living_payment_before_its_first_year_needs_an_amount():
    adult = {"age": _ages(45), "has_partner": {"2026": True, "2027": True}}
    adult |= {"receiving_supported_living_payment": {"2026": True}}
    home = _home({"p": _claimant(2_560, **adult), "s": _person(**adult)})
    with pytest.raises(ValueError, match="Enter supported_living_payment") as error:
        _rebates(home)
    assert INCOME in str(error.value)
    # 2 x (18,000 + tax of 2,494.55) = 40,989.10: a cut of 972.
    for person in home["people"].values():
        person["supported_living_payment"] = {"2026": 18_000}
    assert _rebates(home)[0] == pytest.approx(628)


YOUTH_GRANT = "receiving_youth_payment"
PARENT_GRANT = "receiving_young_parent_payment"


def test_the_youth_payments_count_with_their_tax():
    # 14,000 + 27,119.04 + tax of 4,428.89 = 45,547.93: a cut of 1,542.
    parent = _claimant(
        2_560,
        2028,
        age={"2027": 19, "2028": 20},
        employment_income={"2027": 14_000},
        **{PARENT_GRANT: {"2027": True}},
    )
    # 14,800 + 16,874.00 + tax of 2,255.70 = 33,929.70: a cut of 89.
    youth = _claimant(
        1_360,
        2028,
        age={"2027": 17, "2028": 18},
        employment_income={"2027": 14_800},
        **{YOUTH_GRANT: {"2027": True}},
    )
    assert _rebates({"people": {"p": parent, "y": youth}}, 2028) == _approx(58, 711)


@pytest.mark.parametrize("amount", ["youth_payment", "young_parent_payment"])
def test_an_earlier_youth_payment_counts_when_its_amount_is_entered(amount):
    # 30,000 + 10,000 + tax of 1,173.18 = 41,173.18: a cut of 995.
    entered = {amount: {"2026": 10_000}, "employment_income": {"2026": 30_000}}
    person = _claimant(2_560, age=_ages(19), **entered)
    assert _rebates({"people": {"p": person}}) == _approx(605)


@pytest.mark.parametrize("grant", [YOUTH_GRANT, PARENT_GRANT])
def test_a_youth_grant_is_income_of_its_own_year_only(grant):
    def rebate(year, grant_year):
        ages = {str(y): 17 for y in (2026, 2027, 2028)}
        person = _claimant(1_360, year, age=ages, **{grant: {grant_year: True}})
        return _rebates({"people": {"p": person}}, year)

    # Below the threshold with 16,874.00 or 27,119.04 and the tax.
    assert rebate(2028, "2027") == _approx(800)
    for year, grant_year in ((2028, "2026"), (2027, "2026"), (2028, "2028")):
        with pytest.raises(ValueError, match=f"income of {year - 1}, and none was"):
            rebate(year, grant_year)


def test_a_partner_in_care_brings_the_ratepayer_a_payment():
    # 52 x 424.60 less 30% x (10,000 - 8,320) = 21,575.20, and tax of 3,252.92.
    # With 10,000 invested: 34,828.12, a cut of 202.
    adult = {
        "age": {"2027": 45, "2028": 46},
        "has_partner": {"2027": True, "2028": True},
    }
    care = {
        "receiving_supported_living_payment": {"2027": True},
        "supported_living_payment_in_residential_care": {"2027": True},
    }
    home = _home(
        {
            "p": _claimant(1_360, 2028, investment_income={"2027": 10_000}, **adult),
            "s": _person(**adult, **care),
        }
    )
    home["households"] = {"h": {"members": ["p"]}, "i": {"members": ["s"]}}
    assert _rebates(home, 2028)[0] == pytest.approx(598)


def test_an_undated_child_elsewhere_raises():
    home = _sole_parent()
    home["people"]["k"] = _person(age=5)
    for group in ("families", "benefit_units"):
        next(iter(home[group].values()))["children"].append("k")
    home["households"]["i"] = {"members": ["k"]}
    with pytest.raises(ValueError, match="enter age for 2026"):
        _rebates(home)
    home["people"]["k"] = _person(age=_ages(5))
    assert _rebates(home)[0] == pytest.approx(229)


def test_missing_ages_of_the_year_before_raise():
    pensioner = _claimant(
        1_360,
        age=70,
        receiving_nz_super={"2026": True, "2027": True},
        employment_income={"2026": 15_000},
    )
    # Without families, an adult of age 0 would count as the partner's child.
    couple = _home(
        {
            "p": _claimant(1_360, has_partner=True, employment_income={"2026": 1_000}),
            "q": _person(age=_ages(45), has_partner=True),
        }
    )
    del couple["families"]
    # Here the parent would count as a child too, and nobody as a caregiver.
    parent = _sole_parent(age=40)
    del parent["families"]
    people = {"people": {"p": pensioner}}
    # A grant of Jobseeker Support pays nothing at age 0.
    jobseeker = _claimant(1_360, receiving_jobseeker_support={"2026": True})
    benefit = {"people": {"j": jobseeker}}
    for situation in (_sole_parent(age=40), parent, people, couple, benefit):
        with pytest.raises(ValueError, match="enter age for 2026") as error:
            _rebates(situation)
        assert INCOME in str(error.value)


def test_a_missing_age_of_a_child_or_housemate_raises():
    # Age 0 in 2026 would add a newborn's credits, 2,535 and 1,913.74.
    late = _person(age=0)
    housemate = {
        "people": {
            "p": _sole_parent()["people"]["p"],
            "s": _person(age=45),
        }
    }
    situations = [housemate]
    for child in (_person(age=8), late):
        situation = _sole_parent()
        situation["people"]["c"] = child
        situations.append(situation)
    for situation in situations:
        with pytest.raises(ValueError, match="enter age for 2026"):
            _rebates(situation)
    # Born after the year before, and after 1 July.
    late["child_birth_date"] = {"ETERNITY": "2026-10-01"}
    assert _rebates(situations[-1])[0] == pytest.approx(800)


def test_a_year_before_that_nobody_entered_raises():
    def rebate(**inputs):
        return _rebates({"people": {"p": _claimant(4_000, **inputs)}})

    for nothing in (
        {"employment_income": 99_000},
        # Core doesn't carry these forward, since they have formulas.
        {"taxable_income": {"2025": 99_000}},
        {"nz_superannuation": {"2025": 99_000}},
    ):
        with pytest.raises(ValueError, match="income of 2026, and none was") as error:
            rebate(**nothing)
        assert INCOME in str(error.value)
    assert rebate(employment_income={"2026": 99_000}) == [0]
    assert rebate(employment_income={"2025": 50_000}) == _approx(462)
    assert rebate(employment_income={"2026": 0}) == _approx(830)
    assert rebate(taxable_income={"2026": 50_000}) == _approx(462)
    assert rebate(**{INCOME: 0}) == _approx(830)
    # One input in the run is enough. The others count as nil.
    people = {
        "p": _claimant(4_000, taxable_income={"2026": 50_000}),
        "q": _claimant(4_000),
    }
    assert _rebates({"people": people}) == _approx(462, 830)


def test_taxable_income_leaves_the_supplement_and_the_credits_in():
    person = _claimant(
        1_360,
        taxable_income={"2026": 33_210},
        employment_income={"2026": 99_000},
        accommodation_supplement={"2026": 800},
    )
    assert _rebates({"people": {"p": person}}) == _approx(700)
    # The sole parent's credit of 5,070 again, with the wages entered this way.
    taxable = _sole_parent(taxable_income={"2026": 33_210})
    assert _rebates(taxable)[0] == pytest.approx(229)


def test_dependants():
    parent = _claimant(1_360, **{INCOME: 33_710})

    def rebate(age, **birth):
        return _rebates(_home({"p": parent}, {"c": _person(age=age, **birth)}))[0]

    def born(day):
        return {"child_birth_date": {"ETERNITY": day}}

    # Without a birth date, the child of 18 is born on 1 October 2008, and the
    # child of 0 on 1 October 2026.
    assert [rebate(18), rebate(0), rebate(17), rebate(1), rebate(19)] == _approx(
        800, 738, 800, 800, 738
    )
    assert rebate(0, **born("2026-07-01")) == pytest.approx(800)
    assert rebate(0, **born("2026-07-02")) == pytest.approx(738)
    # A relative with a benefit, entered by number.
    people = {
        str(n): _claimant(1_360, **{INCOME: 33_710, DEPENDANTS: n}) for n in (0, 1)
    }
    assert _rebates({"people": people}) == _approx(738, 800)


def test_whole_cents():
    # 18,000.01 + 15,000.11 + 1,217.88 = 34,218.00: exactly 126 eights.
    wages = _claimant(
        1_360,
        employment_income={"2026": 18_000.01},
        self_employment_income={"2026": 15_000.11},
        investment_income={"2026": 1_217.88},
    )
    # 65,840.05 x 2/3 = 43,893.3667, less 43,200.
    large = _claimant(66_000.05, **{INCOME: 378_810})
    rebates = _rebates({"people": {"w": wages, "l": large}})
    assert rebates == pytest.approx([674, 693.3667], abs=0.0005)


def test_two_owners_who_are_not_a_couple_need_the_total():
    adults = {
        "p": _claimant(2_560, employment_income={"2026": 20_000}),
        "q": _person(age=45, employment_income={"2026": 20_000}),
    }
    assert _rebates(_home(adults))[0] == pytest.approx(830)
    adults["p"][INCOME] = {"2027": 40_000}
    assert _rebates(_home(adults))[0] == pytest.approx(752)


def test_each_input_holds_for_its_own_year():
    def rebate(**inputs):
        inputs = {RATES: 1_360, INCOME: 33_710} | inputs
        return _rebates({"people": {"p": _claimant(**{"rates": 0} | inputs)}})[0]

    assert rebate() == pytest.approx(738)
    assert rebate(**{RATEPAYER: {"2026": True}}) == 0
    assert rebate(**{RATES: {"2026": 1_360}}) == 0
    assert rebate(**{DEPENDANTS: 1}) == pytest.approx(800)
    assert rebate(**{DEPENDANTS: {"2026": 1}}) == pytest.approx(738)
    assert rebate(**{CARD: "YES"}) == pytest.approx(800)
    assert rebate(**{CARD: {"2026": "YES"}}) == pytest.approx(738)
    with pytest.raises(ValueError, match="income of 2026"):
        rebate(**{INCOME: {"2026": 33_710}})


def test_only_years_from_january_work():
    given = {RATEPAYER: True, RATES: 1_360, INCOME: 35_500, DEPENDANTS: 0, CARD: "NO"}
    sim = _sim({"people": {"p": _person(**given)}})
    with pytest.raises(ValueError, match="starts on 1 January"):
        sim.calculate("rates_rebate", "year:2026-07")
    assert sim.calculate("rates_rebate", 2024)[0] == 0
    assert sim.calculate("rates_rebate", 2027)[0] == pytest.approx(514)
    for name, value in given.items():
        person = _person(**given | {name: {"year:2026-07": value}})
        with pytest.raises(ValueError, match=f"{name} must be for a year"):
            _rebates({"people": {"p": person}})


@pytest.mark.parametrize("calculate_first", [False, True])
def test_a_branch_reads_its_new_inputs_for_everybody(calculate_first):
    def branch(situation, first, name, values):
        sim = _sim(situation)
        if calculate_first:
            assert list(sim.calculate("rates_rebate", 2027)) == _approx(*first)
        other = sim.get_branch("other")
        other.set_input(name, 2027, np.array(values))
        return list(other.calculate("rates_rebate", 2027))

    wages = {"employment_income": {"2026": 35_500}}
    p, q = _claimant(1_360, **wages), _claimant(1_360, **wages)
    del q[RATES]
    situation = {"people": {"p": p, "q": q}}
    new_rates = [1_060.0, 1_060.0]
    assert branch(situation, [514, 0], RATES, new_rates) == _approx(314, 314)

    # The first person's total replaces the wages, which would take off 2,098.
    wages = {"employment_income": {"2026": 50_000}}
    p, q = _claimant(1_360, **wages, **{INCOME: 35_500}), _claimant(1_360, **wages)
    situation = {"people": {"p": p, "q": q}}
    assert branch(situation, [514, 0], INCOME, [40_000.0, 40_000.0]) == [0, 0]
    assert branch(situation, [514, 0], INCOME, [0.0, 0.0]) == _approx(800, 800)


def test_orphans_benefit_is_not_the_carers_income():
    # The model pays the benefit from 2026-27, and the child stays a dependant.
    # In-Work Tax Credit 7,670: income 40,880, threshold 33,710, cut 896. The
    # benefit of 15,788.24 would take off the rest.
    carer = {"employment_income": {"2027": 33_210}, "age": {"2027": 40, "2028": 41}}
    child = {"age": {"2027": 8, "2028": 9}, "receiving_orphans_benefit": {"2027": True}}
    home = _home({"p": _claimant(2_560, 2028, **carer)}, {"c": _person(**child)})
    sim = _sim(home)
    assert sim.calculate("rates_rebate", 2028)[0] == pytest.approx(704)
    assert sim.calculate("orphans_benefit", 2027)[1] == pytest.approx(15_788.24)
    assert sim.calculate("in_work_tax_credit", 2027)[0] == pytest.approx(7_670)


@pytest.mark.parametrize("grant", [YOUTH_GRANT, PARENT_GRANT])
@pytest.mark.parametrize("year", [2027, 2028])
def test_an_ignored_grant_does_not_require_a_prior_age(grant, year):
    # Section 3. (1,360 - 160) x 2/3 - floor((35,000 - 33,210) / 8)
    # = 800 - 223 = 577. No rates for 2026 and no carry-over into 2027.
    wages = {"employment_income": {str(year - 1): 35_000}}
    for given in ({}, {grant: {"2026": True}}):
        claimant = _claimant(1_360, year, **wages, **given)
        assert _rebates({"people": {"p": claimant}}, year) == _approx(577)


@pytest.mark.parametrize(
    "teen, expected",
    [
        ({"age": 17}, 800),
        ({"age": 17, YOUTH_GRANT: True}, 800),
        ({"age": 17, YOUTH_GRANT: True, "youth_payment_weeks_payable": 10}, 800),
        ({"age": 17, PARENT_GRANT: True}, 800),
        # 18 since 1 October, so 17 on 1 July.
        ({"age": 18, YOUTH_GRANT: True, "youth_payment_weeks_payable": 52}, 800),
        ({"age": 17, "is_financially_independent": True}, 738),
        # The mark counts at 16 and 17 on 1 July only.
        ({"age": 15, "is_financially_independent": True}, 800),
        (
            {
                "age": 16,
                "is_financially_independent": True,
                "child_birth_date": "2010-07-01",
            },
            738,
        ),
        (
            {
                "age": 16,
                "is_financially_independent": True,
                "child_birth_date": "2010-07-02",
            },
            800,
        ),
    ],
)
def test_a_youth_payment_leaves_a_dependant(teen, expected):
    # Section 2(1) "dependant" counts (a) a financially dependent child and (b)
    # another relative who receives a benefit. One dependant adds 500 to 33,210,
    # so an income of 33,710 takes nothing off (1,360 - 160) x 2/3 = 800.
    # Without one, 500 // 8 = 62 comes off: 738.
    parent = _claimant(1_360, **{INCOME: 33_710})
    home = _home({"p": parent}, {"t": _person(**teen)})
    assert _rebates(home) == _approx(expected, 0)


@pytest.mark.parametrize("status", ["is_financially_independent", "has_partner"])
@pytest.mark.parametrize("entered, expected", [({}, 738), ({DEPENDANTS: 1}, 800)])
def test_a_relative_with_a_benefit_can_need_the_number_entered(
    status, entered, expected
):
    # Section 2(1) "dependant" (b) counts the teenager, and the count leaves out a
    # marked or partnered one. The same 800 and 800 - 62 as above.
    parent = _claimant(1_360, **{INCOME: 33_710}, **entered)
    teen = _person(age=17, **{YOUTH_GRANT: True, status: True})
    assert _rebates(_home({"p": parent}, {"t": teen})) == _approx(expected, 0)


@pytest.mark.parametrize(
    "youth", [{YOUTH_GRANT: {"2027": True}}, {"youth_payment": {"2027": 5_000}}]
)
def test_a_youth_payment_is_no_income_of_another_claimant(youth):
    # The recipient has less than 33,210, so (1,360 - 160) x 2/3 = 800.
    recipient = _claimant(1_360, 2028, age={"2027": 17, "2028": 18}, **youth)
    assert _rebates({"people": {"r": recipient}}, 2028) == _approx(800)
    other = _claimant(1_360, 2028, age={"2027": 40, "2028": 41})
    with pytest.raises(ValueError, match="income of 2027, and none was"):
        _rebates({"people": {"r": recipient, "o": other}}, 2028)
