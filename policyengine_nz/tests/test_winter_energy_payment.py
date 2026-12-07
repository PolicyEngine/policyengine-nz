"""Tests for Winter Energy Payment (SSA 2018, ss 70-75, 220, Sch 4 Pt 8)."""

import pytest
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
        ("2018-11-26", 450, 700),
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
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.0)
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


def test_wep_sole_parent_with_child_gets_700_and_instalments():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "receiving_jobseeker_support": {"2027": True},
                    "is_sole_parent": {"2027": True},
                },
                "child": {"age": {"2027": 6}},
            },
            "benefit_units": {"bu": {"adults": ["parent"], "children": ["child"]}},
        }
    )
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(700.0)
    assert sim.calculate("winter_energy_payment_weekly_instalment", 2027)[
        0
    ] == pytest.approx(31.82)
    assert sim.calculate("winter_energy_payment_fortnightly_instalment", 2027)[
        0
    ] == pytest.approx(63.64)


def test_wep_partnered_nz_super_couple_paid_once_not_twice():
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
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
            "households": {"hh": {"members": ["p1", "p2"]}},
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert wep[0] == pytest.approx(700.0)
    assert wep[1] == pytest.approx(0.0)
    assert float(wep.sum()) == pytest.approx(700.0)


def test_wep_partner_determined_entitled_shifts_payment_to_other_partner():
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 70},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                    "winter_energy_payment_partner_determined_entitled": {"2027": True},
                },
                "p2": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "has_partner": {"2027": True},
                },
            },
            "benefit_units": {"bu": {"adults": ["p1", "p2"]}},
            "households": {"hh": {"members": ["p1", "p2"]}},
        }
    )
    wep = sim.calculate("winter_energy_payment", 2027)
    assert wep[0] == pytest.approx(0.0)
    assert wep[1] == pytest.approx(700.0)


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
    assert wep[0] == pytest.approx(450.0)
    assert wep[1] == pytest.approx(450.0)


def test_wep_opt_out_and_hospital_termination_block_entitlement():
    sim = _sim(
        {
            "people": {
                "opted_out": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "winter_energy_payment_opted_out": {"2027": True},
                },
                "hospital_term": {
                    "age": {"2027": 68},
                    "receiving_nz_super": {"2027": True},
                    "winter_energy_payment_hospital_terminated": {"2027": True},
                },
            }
        }
    )
    assert sim.calculate("winter_energy_payment", 2027)[0] == pytest.approx(0.0)
    assert sim.calculate("winter_energy_payment", 2027)[1] == pytest.approx(0.0)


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
    assert list(wep) == pytest.approx([0.0, 0.0, 450.0, 0.0])


def test_wep_absence_28_day_boundary_s220():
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
                "day_10_s72_broken": {
                    "age": {"2027": 67},
                    "receiving_veterans_pension": {"2027": True},
                    "winter_energy_payment_absent_days": {"2027": 10},
                    "winter_energy_payment_absence_disqualifies_s72": {"2027": True},
                },
            }
        }
    )
    assert list(sim.calculate("entitled_to_winter_energy_payment", 2027)) == [
        True,
        True,
        True,
    ]
    assert list(sim.calculate("winter_energy_payment_payable", 2027)) == [
        True,
        False,
        False,
    ]
    assert list(sim.calculate("winter_energy_payment", 2027)) == pytest.approx(
        [700.0, 0.0, 0.0]
    )


def test_wep_2020_covid_doubling_and_tax_exemption():
    sim = _sim(
        {
            "people": {
                "single": {
                    "age": {"2021": 67},
                    "receiving_nz_super": {"2021": True},
                },
                "couple_entitled": {
                    "age": {"2021": 67},
                    "receiving_veterans_pension": {"2021": True},
                    "has_partner": {"2021": True},
                },
            }
        }
    )
    assert list(sim.calculate("winter_energy_payment", 2021)) == pytest.approx(
        [900.0, 1400.0]
    )
    assert list(
        sim.calculate("winter_energy_payment_weekly_instalment", 2021)
    ) == pytest.approx([40.91, 63.64])
    assert list(
        sim.calculate("winter_energy_payment_fortnightly_instalment", 2021)
    ) == pytest.approx([81.82, 127.28])

    # Confirm WEP is exempt from taxable_income and family_scheme_income in 2027.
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
    assert sim_27.calculate("winter_energy_payment", 2027)[0] == pytest.approx(450.0)
    assert sim_27.calculate("taxable_income", 2027)[0] == pytest.approx(20_000.0)
    assert sim_27.calculate("family_scheme_income", 2027)[0] == pytest.approx(20_000.0)
