"""Tests for NZ Superannuation special rates (Issue #19).

Covers all 17 statutory test cases from Issue #19:
- Sections 17 and 18: partner in long-term residential care (cases 1-3)
- Section 19 & Schedule 1 Part 1 clause 3: hospitalisation >13 weeks, funded
  contracted care exemption, partnered with dependent child exemption,
  partner s 19(7)-(7C) increase, s 19(8) 28-day absence continuity, and
  s 19(9) couple cap with s 19(4A) approved rate (cases 4-12)
- Schedule 1 Part 2 clause 1 & Schedule 1AA clause 7: saved couple rates
  with Income Test 3 and cl 7(2)(a) bar (cases 13-16)
- Parameter values across 31 March and 1 April 2026 and full 2022-2026 series
  (case 17).
"""

import numpy as np
import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem

PERIOD = "year:2026-04"


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _sim(system, people, benefit_units=None, period=PERIOD):
    situation = {
        "people": {name: {} for name in people},
        "households": {"h": {"members": list(people)}},
    }
    if benefit_units is not None:
        situation["benefit_units"] = benefit_units
    sim = Simulation(tax_benefit_system=system, situation=situation)
    names = list(people)
    keys = {k for spec in people.values() for k in spec}
    for key in sorted(keys):
        var = system.variables[key]
        default = var.default_value
        vals = [people[n].get(key, default) for n in names]
        dtype = bool if var.value_type is bool else float
        sim.set_input(key, period, np.array(vals, dtype=dtype))
    return sim


# Cases 1-3: Long-term residential care partner (ss 17 and 18).
def test_care_partner_living_alone_and_sharing(system):
    # Case 1: Partnered, living alone, partner in long-term care -> 52 × $647.37.
    sim1 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "living_alone": True,
                "nz_super_partner_in_long_term_residential_care": True,
            }
        },
    )
    assert sim1.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        33_663.24, abs=0.05
    )

    # Case 2: Partnered, sharing with adult child (living_alone=False), partner in care -> 52 × $595.57.
    sim2 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "living_alone": False,
                "nz_super_partner_in_long_term_residential_care": True,
            }
        },
    )
    assert sim2.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        30_969.64, abs=0.05
    )

    # Case 3: Partnered, living_alone=True, partner NOT in care/hospital -> 52 × $492.14.
    sim3 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "living_alone": True,
            }
        },
    )
    assert sim3.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )

    # Person themselves in long-term residential care does not get s 17 single rate.
    sim_in_care = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "living_alone": True,
                "nz_super_partner_in_long_term_residential_care": True,
                "nz_super_in_long_term_residential_care": True,
            }
        },
    )
    assert sim_in_care.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )


# Cases 4-6: Hospital rate >13 weeks, funded contracted care, partnered with dependent child.
def test_hospital_rate_and_exemptions(system):
    # Case 4: Single, in hospital >13 weeks, no funded care, no s 19(4A) award.
    sim4 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "living_alone": True,
                "nz_super_hospital_weeks": 20,
            }
        },
    )
    assert sim4.calculate("nz_superannuation_hospital_net", PERIOD)[0] == pytest.approx(
        3_033.68, abs=0.05
    )
    gross = float(sim4.calculate("nz_superannuation", PERIOD)[0])
    tax = float(sim4.calculate("income_tax", PERIOD)[0])
    # Grossed up under code M (10.5% bottom bracket): net after tax = $3,033.68 (52 × $58.34).
    assert gross - tax == pytest.approx(3_033.68, abs=0.05)

    # Case 5: As case 4, with funded contracted care and living_alone=False -> 52 × $595.57.
    sim5 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "living_alone": False,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_funded_contracted_care": True,
            }
        },
    )
    assert sim5.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        30_969.64, abs=0.05
    )
    assert sim5.calculate("nz_superannuation_hospital_net", PERIOD)[0] == pytest.approx(
        0.0
    )

    # Case 6: As case 4, partnered with dependent child -> s 19(2) exempt, 52 × $492.14.
    sim6 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
            },
            "partner": {"age": 68, "has_partner": True},
            "child": {"age": 12},
        },
        benefit_units={"u": {"adults": ["p", "partner"], "children": ["child"]}},
    )
    assert sim6.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )


# Cases 7-8: Partner at home s 19(7)-(7A) increase, and both in hospital s 19(7C).
def test_hospital_partner_increase_and_both_hospitalised(system):
    # Case 7: Spouse in hospital >13w, partner at home on NZ Super -> $33,663.24.
    sim7 = _sim(
        system,
        {
            "patient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
            },
            "partner": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
            },
        },
        benefit_units={"u": {"adults": ["patient", "partner"]}},
    )
    assert sim7.calculate("nz_superannuation", PERIOD)[1] == pytest.approx(
        33_663.24, abs=0.05
    )
    assert sim7.calculate("nz_superannuation_hospital_net", PERIOD)[0] == pytest.approx(
        3_033.68, abs=0.05
    )

    # Case 8: Both in hospital >13w -> no s 19(7) increase; both get cl 3 rate (s 19(7C)).
    sim8 = _sim(
        system,
        {
            "patient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
            },
            "partner": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 15,
            },
        },
        benefit_units={"u": {"adults": ["patient", "partner"]}},
    )
    assert sim8.calculate(
        "nz_superannuation_hospital_net", PERIOD
    ).tolist() == pytest.approx([3_033.68, 3_033.68], abs=0.05)


# Cases 9-11: Section 19(8) 28-day absence continuity.
def test_hospital_absence_continuity_s19_8(system):
    # Case 9: Prior reduction + 28-day absence + return -> keeps cl 3 net rate.
    sim9 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "living_alone": True,
                "nz_super_hospital_prior_reduction": True,
                "nz_super_hospital_absence_days": 28,
                "nz_super_hospital_weeks": 1,
            }
        },
    )
    assert sim9.calculate("nz_superannuation_hospital_net", PERIOD)[0] == pytest.approx(
        3_033.68, abs=0.05
    )

    # Case 10: Prior reduction + 29-day absence + return -> restarts 13w count -> $647.37/wk.
    sim10 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "living_alone": True,
                "nz_super_hospital_prior_reduction": True,
                "nz_super_hospital_absence_days": 29,
                "nz_super_hospital_weeks": 1,
            }
        },
    )
    assert sim10.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        33_663.24, abs=0.05
    )

    # Case 11: 12 weeks (no prior reduction) + 28-day absence + 2 weeks -> $647.37/wk.
    sim11 = _sim(
        system,
        {
            "p": {
                "age": 70,
                "receiving_nz_super": True,
                "living_alone": True,
                "nz_super_hospital_prior_reduction": False,
                "nz_super_hospital_absence_days": 28,
                "nz_super_hospital_weeks": 2,
            }
        },
    )
    assert sim11.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        33_663.24, abs=0.05
    )


# Case 12: Section 19(9) couple cap with s 19(4A) approved rate $450/wk.
def test_hospital_s19_9_couple_cap(system):
    sim12 = _sim(
        system,
        {
            "patient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_approved_weekly_rate": 450.0,
            },
            "partner": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
            },
        },
        benefit_units={"u": {"adults": ["patient", "partner"]}},
    )
    amounts = sim12.calculate("nz_superannuation", PERIOD)
    # Combined capped at ordinary couple total: 52 × $984.28 = $51,182.56.
    assert float(amounts[0] + amounts[1]) == pytest.approx(51_182.56, abs=0.05)


# Cases 13-16: Schedule 1 Part 2 saved couple rates & Income Test 3 (split 50/50 under reg 191).
def test_saved_couple_rates_and_income_test_3(system):
    # Case 13: Pt 2 cl 1(b), partner aged 60 earning $15,600 ($300/wk) ->
    # $43,428.32 across the couple, split 50/50 ($21,714.16 each) under reg 191.
    sim13 = _sim(
        system,
        {
            "recipient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_saved_couple_rate_eligible": True,
            },
            "partner": {
                "age": 60,
                "has_partner": True,
                "employment_income": 15_600.0,
            },
        },
        benefit_units={"u": {"adults": ["recipient", "partner"]}},
    )
    amounts13 = sim13.calculate("nz_superannuation", PERIOD)
    assert amounts13.tolist() == pytest.approx([21_714.16, 21_714.16], abs=0.05)
    assert float(amounts13.sum()) == pytest.approx(43_428.32, abs=0.05)

    # Case 14: Pt 2 cl 1(b), couple income exactly $160/wk -> $0 reduction ->
    # $48,524.32 combined ($24,262.16 each under reg 191).
    sim14 = _sim(
        system,
        {
            "recipient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_saved_couple_rate_eligible": True,
                "nz_super_saved_couple_weekly_income": 160.0,
            },
            "partner": {
                "age": 60,
                "has_partner": True,
            },
        },
        benefit_units={"u": {"adults": ["recipient", "partner"]}},
    )
    amounts14 = sim14.calculate("nz_superannuation", PERIOD)
    assert amounts14.tolist() == pytest.approx([24_262.16, 24_262.16], abs=0.05)
    assert float(amounts14.sum()) == pytest.approx(48_524.32, abs=0.05)

    # Case 15: Pt 2 cl 1(a) pre-1991 alternative, no income ->
    # $51,182.56 combined ($25,591.28 each under reg 191).
    sim15 = _sim(
        system,
        {
            "recipient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_saved_couple_rate_eligible": True,
                "nz_super_saved_couple_pre_1991": True,
            },
            "partner": {
                "age": 60,
                "has_partner": True,
            },
        },
        benefit_units={"u": {"adults": ["recipient", "partner"]}},
    )
    amounts15 = sim15.calculate("nz_superannuation", PERIOD)
    assert amounts15.tolist() == pytest.approx([25_591.28, 25_591.28], abs=0.05)
    assert float(amounts15.sum()) == pytest.approx(51_182.56, abs=0.05)

    # Case 16: Saved-rate election in effect, but partner now entitled to NZ Super
    # (or linked veteran's pension) -> barred under Sch 1AA cl 7(2)(a) -> 52 × $492.14.
    sim16 = _sim(
        system,
        {
            "recipient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_saved_couple_rate_eligible": True,
                "nz_super_partner_entitled_to_super": True,
            }
        },
    )
    assert sim16.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )

    sim16_vp = _sim(
        system,
        {
            "recipient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_saved_couple_rate_eligible": True,
            },
            "partner": {
                "age": 68,
                "has_partner": True,
                "receiving_veterans_pension": True,
            },
        },
        benefit_units={"u": {"adults": ["recipient", "partner"]}},
    )
    assert sim16_vp.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )


def test_hospital_s19_9_cap_both_hospitalised_and_s19_7c_funded_care(system):
    # Two hospitalised recipients with $550/wk s 19(4A) awards each -> combined
    # capped at $984.28/wk ($51,182.56/yr) under s 19(9).
    sim_both = _sim(
        system,
        {
            "a": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_approved_weekly_rate": 550.0,
            },
            "b": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_approved_weekly_rate": 550.0,
            },
        },
        benefit_units={"u": {"adults": ["a", "b"]}},
    )
    amounts_both = sim_both.calculate("nz_superannuation", PERIOD)
    assert float(amounts_both.sum()) == pytest.approx(51_182.56, abs=0.05)

    # Partnered patient with unlinked partner and $600/wk award -> capped at $492.14/wk.
    sim_unlinked = _sim(
        system,
        {
            "a": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_approved_weekly_rate": 600.0,
            }
        },
    )
    assert sim_unlinked.calculate("nz_superannuation", PERIOD)[0] == pytest.approx(
        25_591.28, abs=0.05
    )

    # Partner hospitalised >13w but exempt under s 19(5) gets no s 19(7) increase (s 19(7C)).
    sim_7c = _sim(
        system,
        {
            "patient": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
            },
            "partner": {
                "age": 70,
                "receiving_nz_super": True,
                "has_partner": True,
                "nz_super_hospital_weeks": 20,
                "nz_super_hospital_funded_contracted_care": True,
            },
        },
        benefit_units={"u": {"adults": ["patient", "partner"]}},
    )
    assert sim_7c.calculate("nz_superannuation", PERIOD)[1] == pytest.approx(
        25_591.28, abs=0.05
    )


def test_unrelated_adults_in_separate_households_are_not_linked_without_shared_household(
    system,
):
    """Omitting benefit_units puts unrelated households in one default unit; do not link them."""
    situation = {
        "people": {"a": {}, "b": {}},
        "households": {
            "h1": {"members": ["a"]},
            "h2": {"members": ["b"]},
        },
    }
    sim = Simulation(tax_benefit_system=system, situation=situation)
    sim.set_input("age", PERIOD, np.array([70.0, 70.0]))
    sim.set_input("receiving_nz_super", PERIOD, np.array([True, True]))
    sim.set_input("has_partner", PERIOD, np.array([True, True]))
    sim.set_input("nz_super_hospital_weeks", PERIOD, np.array([20.0, 0.0]))
    # Adult b in h2 is NOT adult a's spouse -> stays at ordinary $25,591.28 (not $33,663.24).
    assert sim.calculate("nz_superannuation", PERIOD)[1] == pytest.approx(
        25_591.28, abs=0.05
    )


# Case 17: Parameter dates across 31 March and 1 April 2026 (and full 2022-2026 series).
@pytest.mark.parametrize(
    ("day", "cl1a", "cl1b", "cl3_net"),
    [
        ("2022-04-01", 817.32, 774.70, 49.33),
        ("2023-04-01", 879.58, 834.08, 52.89),
        ("2024-04-01", 922.82, 874.88, 55.35),
        ("2025-04-01", 952.94, 903.42, 56.58),
        ("2026-03-31", 952.94, 903.42, 56.58),
        ("2026-04-01", 984.28, 933.16, 58.34),
    ],
)
def test_special_rate_parameter_dates(system, day, cl1a, cl1b, cl3_net):
    sr = system.parameters(day).gov.msd.superannuation.special_rates
    assert sr.saved_couple.pre_1991_alternative == pytest.approx(cl1a, abs=0.001)
    assert sr.saved_couple.other == pytest.approx(cl1b, abs=0.001)
    assert sr.hospital.reduced_weekly_net_rate == pytest.approx(cl3_net, abs=0.001)
    assert sr.hospital.unaffected_weeks == 13
    assert sr.hospital.absence_continuity_days == 28
