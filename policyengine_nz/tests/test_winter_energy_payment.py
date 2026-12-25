"""Tests for Winter Energy Payment (SSA 2018, ss 70-75, 220, Sch 4 Pt 8)."""

import pytest
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation, system=None):
    return Simulation(
        tax_benefit_system=system or NewZealandTaxBenefitSystem(),
        situation=situation,
    )


@pytest.mark.parametrize(
    ("date_str", "single_expected", "other_expected"),
    [
        ("2018-07-01", 265.91, 413.64),
        ("2019-04-30", 265.91, 413.64),
        ("2019-05-01", 450, 700),
        ("2020-04-30", 450, 700),
        ("2020-05-01", 900, 1400),
        ("2021-04-30", 900, 1400),
        ("2021-05-01", 450, 700),
        ("2026-04-01", 450, 700),
        ("2027-01-01", 450, 700),
    ],
)
def test_wep_statutory_rate_dates_and_covid_doubling(
    date_str, single_expected, other_expected
):
    system = NewZealandTaxBenefitSystem()
    rates = system.parameters(date_str).gov.msd.winter_energy.payment_rates.rates
    assert float(rates.single_no_dependent_children) == pytest.approx(single_expected)
    assert float(rates.couple_or_with_dependent_children) == pytest.approx(
        other_expected
    )


@pytest.mark.parametrize(
    ("period", "single_expected", "couple_expected"),
    [
        ("2019", 265.91, 413.64),
        ("year:2018-04", 265.91, 413.64),
        ("2020", 450.01, 700.04),
        ("year:2019-04", 450.01, 700.04),
        ("2021", 900.02, 1400.08),
        ("year:2020-04", 900.02, 1400.08),
        ("2022", 450.01, 700.04),
        ("year:2021-04", 450.01, 700.04),
        ("2027", 450.01, 700.04),
        ("year:2026-04", 450.01, 700.04),
    ],
)
def test_wep_bare_and_april_anchored_tax_years_match(
    period, single_expected, couple_expected
):
    sim = _sim(
        {
            "people": {
                "single": {
                    "age": {period: 67},
                    "receiving_nz_super": {period: True},
                },
                "partnered": {
                    "age": {period: 67},
                    "receiving_veterans_pension": {period: True},
                    "has_partner": {period: True},
                },
            },
            "benefit_units": {
                "bu_single": {"adults": ["single"]},
                "bu_partnered": {"adults": ["partnered"]},
            },
            "households": {
                "hh_single": {"members": ["single"]},
                "hh_partnered": {"members": ["partnered"]},
            },
        }
    )
    assert list(sim.calculate("winter_energy_payment", period)) == pytest.approx(
        [single_expected, couple_expected], abs=0.01
    )


def test_wep_single_jobseeker_without_children_rates_and_instalments():
    sim = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                }
            }
        }
    )
    assert bool(sim.calculate("entitled_to_winter_energy_payment", 2027)[0]) is True
    assert bool(sim.calculate("winter_energy_payment_payable", 2027)[0]) is True
    assert sim.calculate("winter_energy_payment_rate", 2027)[0] == pytest.approx(450.0)
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.12)
    assert sim.calculate("winter_energy_payment_weekly_instalment", 2027)[
        0
    ] == pytest.approx(20.46)
    assert sim.calculate("winter_energy_payment_fortnightly_instalment", 2027)[
        0
    ] == pytest.approx(40.91)


def test_wep_abated_to_zero_jobseeker_not_payable_gets_zero():
    sim = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                }
            },
            "benefit_units": {
                "bu": {
                    "adults": ["adult"],
                    "jobseeker_weekly_assessable_income": {"2027": 1_000},
                }
            },
        }
    )
    assert sim.calculate("jobseeker_support", 2027)[0] == pytest.approx(0.0)
    assert bool(sim.calculate("entitled_to_winter_energy_payment", 2027)[0]) is False
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(0.0)
    assert sim.calculate("winter_energy_payment_weekly_instalment", 2027)[
        0
    ] == pytest.approx(0.0)
    assert sim.calculate("winter_energy_payment_fortnightly_instalment", 2027)[
        0
    ] == pytest.approx(0.0)


def test_wep_sole_parent_and_financially_independent_child_exclusion():
    sim = _sim(
        {
            "people": {
                "parent_dep": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child_dep": {"age": {"2027": 6}},
                "parent_indep": {
                    "age": {"2027": 45},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child_indep": {
                    "age": {"2027": 17},
                    "is_financially_independent": {"2027": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["parent_dep"], "children": ["child_dep"]},
                "bu2": {"adults": ["parent_indep"], "children": ["child_indep"]},
            },
            "households": {
                "hh1": {"members": ["parent_dep", "child_dep"]},
                "hh2": {"members": ["parent_indep", "child_indep"]},
            },
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert wep[0] == pytest.approx(700.04)
    assert wep[2] == pytest.approx(450.12)
    assert sim.calculate("winter_energy_payment_weekly_instalment", 2027)[
        0
    ] == pytest.approx(31.82)
    assert sim.calculate("winter_energy_payment_fortnightly_instalment", 2027)[
        0
    ] == pytest.approx(63.64)


def test_wep_partnered_couple_paid_once_even_with_asymmetric_has_partner():
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "p2": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": False},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
            "households": {"hh": {"members": ["p1", "p2"]}},
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert list(wep) == pytest.approx([700.04, 0.0])


def test_wep_partner_determined_entitled_and_care_reconciliation():
    # Partner A marked partner_determined_entitled -> Partner B gets $700.04.
    # If Partner B is disqualified by residential care, Partner A is NOT suppressed.
    sim = _sim(
        {
            "people": {
                "a1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_partner_determined_entitled": {"2027": True},
                },
                "b1": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "a2": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_partner_determined_entitled": {"2027": True},
                },
                "b2_care": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_rcdss_qualifying": {"2027": True},
                    "winter_energy_payment_ltr_care_contribution_below_max": {
                        "2027": True
                    },
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["a1", "b1"]},
                "bu2": {"adults": ["a2", "b2_care"]},
            },
            "households": {
                "hh1": {"members": ["a1", "b1"]},
                "hh2": {"members": ["a2", "b2_care"]},
            },
        }
    )
    assert list(sim.calculate("winter_energy_payment", 2027)) == pytest.approx(
        [0.0, 700.04, 700.04, 0.0]
    )


def test_wep_couple_opt_out_requires_both_partners_s73_2():
    sim = _sim(
        {
            "people": {
                "p1_one_opt": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
                "p2_one_opt": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "p1_both_opt": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
                "p2_both_opt": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["p1_one_opt", "p2_one_opt"]},
                "bu2": {"adults": ["p1_both_opt", "p2_both_opt"]},
            },
            "households": {
                "hh1": {"members": ["p1_one_opt", "p2_one_opt"]},
                "hh2": {"members": ["p1_both_opt", "p2_both_opt"]},
            },
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert float(wep[0] + wep[1]) == pytest.approx(700.04)
    assert float(wep[2] + wep[3]) == pytest.approx(0.0)


def test_wep_two_unpartnered_roommates_both_receive_single_rate():
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 28},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": False},
                },
                "p2": {
                    "age": {"2027": 29},
                    "receiving_jobseeker_support": {"2027": True},
                    "has_partner": {"2027": False},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
            "households": {"hh": {"members": ["p1", "p2"]}},
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert list(wep) == pytest.approx([450.12, 450.12])


def test_wep_residential_care_disqualifications_s72_2_c_ca_d():
    sim = _sim(
        {
            "people": {
                "age_65_rcdss": {
                    "age": {"2027": 65},
                    "receiving_nz_super": {"2027": True},
                    "winter_energy_payment_rcdss_qualifying": {"2027": True},
                    "winter_energy_payment_ltr_care_contribution_below_max": {
                        "2027": True
                    },
                },
                "age_64_single_rcdss": {
                    "age": {"2027": 64},
                    "receiving_jobseeker_support": {"2027": True},
                    "winter_energy_payment_rcdss_50_plus_single": {"2027": True},
                    "winter_energy_payment_ltr_care_contribution_below_max": {
                        "2027": True
                    },
                },
                "age_49_not_disqualified": {
                    "age": {"2027": 49},
                    "receiving_jobseeker_support": {"2027": True},
                    "winter_energy_payment_rcdss_50_plus_single": {"2027": True},
                    "winter_energy_payment_ltr_care_contribution_below_max": {
                        "2027": True
                    },
                },
                "disability_redirected": {
                    "age": {"2027": 40},
                    "receiving_jobseeker_support": {"2027": True},
                    "winter_energy_payment_disability_care_partly_funded": {
                        "2027": True
                    },
                    "winter_energy_payment_care_contribution_redirected": {
                        "2027": True
                    },
                },
            }
        }
    )
    disq = sim.calculate("winter_energy_payment_residential_care_disqualified", 2027)
    wep = sim.calculate("winter_energy_payment", 2027)
    assert list(disq) == [True, True, False, True]
    assert list(wep) == pytest.approx([0.0, 0.0, 450.12, 0.0])


def test_wep_absence_prorating_and_couple_payee_switch_s220():
    # 28 days absent: full $700.04.
    # 29 days absent: 1 excess day out of 154 -> 700.04 * 153 / 154 = $695.49.
    # 182 days absent (all 154 winter days non-payable): $0.
    # 10 days absent with s72 broken: $0.
    # Couple where Partner 1 is absent 182 days -> Partner 2 receives $700.04.
    sim = _sim(
        {
            "people": {
                "day_28": {
                    "age": {"2027": 67},
                    "receiving_veterans_pension": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 28},
                },
                "day_29": {
                    "age": {"2027": 67},
                    "receiving_veterans_pension": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 29},
                },
                "full_winter_absent": {
                    "age": {"2027": 67},
                    "receiving_veterans_pension": {"2027": True},
                    "is_sole_parent": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 182},
                },
                "day_10_s72_broken": {
                    "age": {"2027": 67},
                    "receiving_veterans_pension": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 10},
                    "winter_energy_payment_absence_disqualifies_s72": {"2027": True},
                },
                "p1_away": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 182},
                },
                "p2_home": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["day_28"]},
                "bu2": {"adults": ["day_29"]},
                "bu3": {"adults": ["full_winter_absent"]},
                "bu4": {"adults": ["day_10_s72_broken"]},
                "bu_couple": {"adults": ["p1_away", "p2_home"]},
            },
            "households": {
                "hh1": {"members": ["day_28"]},
                "hh2": {"members": ["day_29"]},
                "hh3": {"members": ["full_winter_absent"]},
                "hh4": {"members": ["day_10_s72_broken"]},
                "hh_couple": {"members": ["p1_away", "p2_home"]},
            },
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    # day_10_s72_broken loses the 10 absent days only (144/154 * $450.01 = $420.79).
    assert list(wep) == pytest.approx(
        [700.04, 695.49, 0.0, 420.79, 0.0, 700.04], abs=0.01
    )


def test_wep_cents_reform_precision_and_invalid_inputs():
    # Reform rate to $440.22 with 22 weeks -> exact $20.01 (not $20.02 from float32 noise).
    reform = Reform.from_dict(
        {
            "gov.msd.winter_energy.payment_rates.rates.single_no_dependent_children": {
                "2026-01-01.2027-12-31": 440.22
            }
        },
        country_id="nz",
    )
    sim = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                }
            }
        },
        system=reform(NewZealandTaxBenefitSystem()),
    )
    assert sim.calculate("winter_energy_payment_weekly_instalment", 2027)[
        0
    ] == pytest.approx(20.01, abs=1e-4)

    # Zero weeks divisor raises ValueError.
    bad_weeks = Reform.from_dict(
        {
            "gov.msd.winter_energy.payment_rates.winter_period_weeks": {
                "2026-01-01.2027-12-31": 0
            }
        },
        country_id="nz",
    )
    sim_bad = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 30},
                    "receiving_jobseeker_support": {"2027": True},
                }
            }
        },
        system=bad_weeks(NewZealandTaxBenefitSystem()),
    )
    with pytest.raises(ValueError, match="finite and positive"):
        sim_bad.calculate("winter_energy_payment_weekly_instalment", 2027)

    # Negative absent days raises ValueError.
    sim_neg = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 67},
                    "receiving_nz_super": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": -1},
                }
            }
        }
    )
    with pytest.raises(ValueError, match="cannot be negative"):
        sim_neg.calculate("winter_energy_payment", 2027)


def test_wep_tax_exemption():
    sim_27 = _sim(
        {
            "people": {
                "worker_vp": {
                    "age": {"2027": 67},
                    "employment_income": {"2027": 20_000},
                    "receiving_veterans_pension": {"2027": True},
                }
            }
        }
    )
    assert sim_27.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.01)
    assert sim_27.calculate("taxable_income", 2027)[0] == pytest.approx(20_000.0)
    assert sim_27.calculate("family_scheme_income", 2027)[0] == pytest.approx(20_000.0)


def test_wep_stale_payee_designation_with_zero_payable_days_switches_payee():
    # Designated partner is absent all winter (0 payable days); stale
    # partner_determined_entitled must not zero out the eligible partner in NZ.
    sim = _sim(
        {
            "people": {
                "p_away_designated": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 182},
                },
                "p_home": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_partner_determined_entitled": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p_away_designated", "p_home"]}},
            "households": {"hh": {"members": ["p_away_designated", "p_home"]}},
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert list(wep) == pytest.approx([0.0, 700.04])


def test_wep_joint_opt_out_required_even_when_partner_disqualified():
    # Under s 73(2), opting out of a relationship-rate payment requires both
    # partners to elect out even when one partner is hospital-disqualified.
    sim_one = _sim(
        {
            "people": {
                "p_elig": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
                "p_hosp": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_hospital_terminated": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p_elig", "p_hosp"]}},
            "households": {"hh": {"members": ["p_elig", "p_hosp"]}},
        }
    )
    assert list(sim_one.calculate("winter_energy_payment", 2027)) == pytest.approx(
        [700.04, 0.0]
    )

    sim_both = _sim(
        {
            "people": {
                "p_elig": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
                "p_hosp": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_hospital_terminated": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p_elig", "p_hosp"]}},
            "households": {"hh": {"members": ["p_elig", "p_hosp"]}},
        }
    )
    assert list(sim_both.calculate("winter_energy_payment", 2027)) == pytest.approx(
        [0.0, 0.0]
    )


def test_wep_two_unrelated_children_do_not_trigger_dependent_child_rate():
    # child_other_hh is in adult's BU but a different household;
    # child_other_bu is in adult's household but a different BU.
    # Neither child belongs to both groups, so adult receives $450.12 (not $700.04).
    sim = _sim(
        {
            "people": {
                "adult": {
                    "age": {"2027": 35},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child_other_hh": {"age": {"2027": 6}},
                "other_adult": {"age": {"2027": 40}},
                "child_other_bu": {"age": {"2027": 7}},
            },
            "benefit_units": {
                "bu1": {"adults": ["adult"], "children": ["child_other_hh"]},
                "bu2": {"adults": ["other_adult"], "children": ["child_other_bu"]},
            },
            "households": {
                "hh1": {"members": ["adult", "other_adult", "child_other_bu"]},
                "hh2": {"members": ["child_other_hh"]},
            },
        }
    )
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.12)


def test_wep_2018_transitional_fortnightly_instalments_use_six_divisor():
    # Families Package Act 2017 Sch 2 cl 30: 6 fortnightly instalments in 2018
    # ceil(265.91 / 6) = $44.32, ceil(413.64 / 6) = $68.94.
    sim = _sim(
        {
            "people": {
                "single": {
                    "age": {"2019": 70},
                    "receiving_nz_super": {"2019": True},
                },
                "parent": {
                    "age": {"2019": 35},
                    "receiving_jobseeker_support": {"2019": True},
                    "is_sole_parent": {"2019": True},
                },
            },
            "benefit_units": {
                "bu1": {"adults": ["single"]},
                "bu2": {"adults": ["parent"]},
            },
            "households": {
                "hh1": {"members": ["single"]},
                "hh2": {"members": ["parent"]},
            },
        }
    )
    fortnightly = sim.calculate("winter_energy_payment_fortnightly_instalment", 2019)
    assert list(fortnightly) == pytest.approx([44.32, 68.94], abs=0.01)


def test_wep_partial_absence_preserves_couple_total_and_apart_partners_paid_once():
    # 1. Partial 56-day absence by designated payee while eligible partner stays
    #    in NZ preserves the couple's $700.04 total by transferring to the partner at home.
    # 2. Partners in a shared benefit unit living in separate households receive
    #    one $700.04 couple payment (not $1,400.08).
    # 3. Mixed trips: 20 qualifying absent days + 10 disqualifying absent days
    #    -> 144/154 * $450.01 = $420.79.
    sim = _sim(
        {
            "people": {
                "away_56": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 56},
                },
                "home_partner": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_partner_determined_entitled": {"2027": True},
                },
                "apart_1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "apart_2": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "mixed_trips": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 20},
                    "winter_energy_payment_disqualifying_absent_days": {"2027": 10},
                },
            },
            "benefit_units": {
                "bu_partial": {"adults": ["away_56", "home_partner"]},
                "bu_apart": {"adults": ["apart_1", "apart_2"]},
                "bu_mixed": {"adults": ["mixed_trips"]},
            },
            "households": {
                "hh_partial": {"members": ["away_56", "home_partner"]},
                "hh_apart_1": {"members": ["apart_1"]},
                "hh_apart_2": {"members": ["apart_2"]},
                "hh_mixed": {"members": ["mixed_trips"]},
            },
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert list(wep) == pytest.approx([0.0, 700.04, 700.04, 0.0, 420.79], abs=0.01)

    # 4. Omitted benefit_units with two unrelated partnered NZ Super recipients
    #    in separate households must NOT link across households ($700.04 each).
    sim_omitted_bu = _sim(
        {
            "people": {
                "person_a": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
                "person_b": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
            },
            "households": {
                "h1": {"members": ["person_a"]},
                "h2": {"members": ["person_b"]},
            },
        }
    )
    assert list(
        sim_omitted_bu.calculate("winter_energy_payment", 2027)
    ) == pytest.approx([700.04, 700.04])

    # 5. Explicit shared benefit unit literally named "benefit_unit" with
    #    partners living in separate households still links as one couple ($700.04).
    sim_explicit_default_name = _sim(
        {
            "people": {
                "apart_1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "apart_2": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {"benefit_unit": {"adults": ["apart_1", "apart_2"]}},
            "households": {
                "h1": {"members": ["apart_1"]},
                "h2": {"members": ["apart_2"]},
            },
        }
    )
    assert list(
        sim_explicit_default_name.calculate("winter_energy_payment", 2027)
    ) == pytest.approx([700.04, 0.0])

    # 6. Omitted benefit_units with an axis keeps unrelated recipients in
    #    separate households unlinked across every axis point ($700.04 each).
    sim_omitted_bu_axis = _sim(
        {
            "people": {
                "person_a": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
                "person_b": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
            },
            "households": {
                "h1": {"members": ["person_a"]},
                "h2": {"members": ["person_b"]},
            },
            "axes": [
                [{"name": "age", "count": 2, "min": 65, "max": 75, "period": "2027"}]
            ],
        }
    )
    assert list(
        sim_omitted_bu_axis.calculate("winter_energy_payment", 2027)
    ) == pytest.approx([700.04, 700.04, 700.04, 700.04])

    # 7. SimulationBuilder.build_from_dict (used by YAML runner, situation_input=None)
    #    with omitted benefit_units & age axis keeps unrelated recipients unlinked ($700.04 each).
    from policyengine_core.simulations.simulation_builder import SimulationBuilder

    tbs = NewZealandTaxBenefitSystem()
    sim_builder_omitted = SimulationBuilder().build_from_dict(
        tbs,
        {
            "people": {
                "person_a": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
                "person_b": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "benefit_unit_is_explicit": {"ETERNITY": None},
                },
            },
            "households": {
                "h1": {"members": ["person_a"]},
                "h2": {"members": ["person_b"]},
            },
            "axes": [
                [{"name": "age", "count": 2, "min": 65, "max": 75, "period": "2027"}]
            ],
        },
    )
    assert list(
        sim_builder_omitted.calculate("winter_energy_payment", 2027)
    ) == pytest.approx([700.04, 700.04, 700.04, 700.04])

    # 8. Singular `benefit_unit` shorthand is recognized as an explicit shared
    #    unit, linking partners living apart for one $700.04 payment.
    sim_singular = _sim(
        {
            "people": {
                "apart_1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "apart_2": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_unit": {"adults": ["apart_1", "apart_2"]},
            "households": {
                "h1": {"members": ["apart_1"]},
                "h2": {"members": ["apart_2"]},
            },
        }
    )
    assert list(sim_singular.calculate("winter_energy_payment", 2027)) == pytest.approx(
        [700.04, 0.0]
    )


@pytest.mark.parametrize(
    "period, inputs, expected",
    [
        ("2027", {"receiving_jobseeker_support": True}, 450.12),
        ("2027", {"receiving_nz_super": True}, 450.01),
        ("2027", {"receiving_veterans_pension": True}, 450.01),
        (
            "2027",
            {"winter_energy_payment_qualifying_benefit_status": "PAYABLE"},
            450.12,
        ),
        (
            "2027",
            {
                "receiving_nz_super": True,
                "nz_superannuation": 0,
                "winter_energy_payment_qualifying_benefit_status": "PAYABLE",
            },
            450.12,
        ),
        ("2027", {"nz_superannuation": 1}, 450.01),
        (
            "2027",
            {"receiving_jobseeker_support": True, "is_sole_parent": True},
            700.04,
        ),
        (
            "2027",
            {
                "receiving_veterans_pension": True,
                "is_sole_parent": True,
                "winter_energy_payment_absent_days": 29,
            },
            695.49,
        ),
        (
            "2027",
            {
                "receiving_nz_super": True,
                "winter_energy_payment_disqualifying_absent_days": 10,
            },
            420.79,
        ),
        ("2020", {"receiving_nz_super": True}, 450.01),
        ("2021", {"receiving_jobseeker_support": True}, 900.02),
        ("2021", {"receiving_nz_super": True}, 900.02),
        (
            "2021",
            {"receiving_jobseeker_support": True, "is_sole_parent": True},
            1400.08,
        ),
        ("2021", {"receiving_veterans_pension": True, "is_sole_parent": True}, 1400.08),
    ],
)
def test_wep_instalment_totals(period, inputs, expected):
    adult = {key: {period: value} for key, value in inputs.items()}
    adult["age"] = {period: 67 if "receiving_nz_super" in inputs else 30}
    sim = _sim({"people": {"adult": adult}})
    assert sim.calculate("winter_energy_payment", period)[0] == pytest.approx(
        expected, abs=0.001
    )


@pytest.mark.parametrize("days, expected", [(29, 447.20), (35, 429.66), (182, 0)])
def test_wep_jobseeker_absences(days, expected):
    adult = {
        "age": {"2027": 30},
        "receiving_jobseeker_support": {"2027": True},
        "winter_energy_payment_absent_days": {"2027": days},
    }
    sim = _sim({"people": {"adult": adult}})
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(
        expected, abs=0.001
    )
