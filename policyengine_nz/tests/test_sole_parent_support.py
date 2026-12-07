"""Tests for Sole Parent Support (SSA 2018 ss 29-33, Sch 4 Pt 2) and cross-program links."""

import pytest
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem
from policyengine_nz.variables.gov.msd.jobseeker.jobseeker_support_tax import (
    grossed_up_tax,
)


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
    expected_net = 521.52 * 52.0
    schedule = NewZealandTaxBenefitSystem().parameters(2027).gov.ird.income_tax.schedule
    expected_tax = float(grossed_up_tax([expected_net], schedule)[0])

    assert sim.calculate("sole_parent_support", 2027)[0] == pytest.approx(
        expected_net, abs=0.05
    )
    assert sim.calculate("sole_parent_support_tax", 2027)[0] == pytest.approx(
        expected_tax, abs=0.05
    )
    assert sim.calculate("taxable_income", 2027)[0] == pytest.approx(
        expected_net + expected_tax, abs=0.10
    )
    assert sim.calculate("family_scheme_income", 2027)[0] == pytest.approx(
        expected_net + expected_tax, abs=0.10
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
        473.52 * 52.0, abs=0.05
    )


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
        494.52 * 52.0, abs=0.05
    )


def test_sps_age_and_partner_gates():
    sim = _sim(
        {
            "people": {
                "under_20": {
                    "age": {"2027": 19},
                    "receiving_sole_parent_support": {"2027": True},
                },
                "partnered_not_apart": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                },
                "partnered_living_apart": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "has_partner": {"2027": True},
                    "is_sole_parent": {"2027": True},
                },
            }
        }
    )
    sps = sim.calculate("sole_parent_support", 2027)
    assert sps[0] == pytest.approx(0.0)
    assert sps[1] == pytest.approx(0.0)
    assert sps[2] == pytest.approx(521.52 * 52.0, abs=0.05)


def test_sps_excludes_ietc_mftc_iwtc_and_links_accommodation_supplement():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 30},
                    "receiving_sole_parent_support": {"2027": True},
                    "employment_income": {"2027": 10_400},
                    "mftc_paye_hours_per_week": {"2027": 20},
                    "in_work_tax_credit_earner": {"2027": True},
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
    assert sim.calculate("sole_parent_support", 2027)[0] > 0.0
    assert sim.calculate("independent_earner_tax_credit", 2027)[0] == pytest.approx(0.0)
    assert sim.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(0.0)
    assert sim.calculate("in_work_tax_credit", 2027)[0] == pytest.approx(0.0)
    assert (
        bool(sim.calculate("accommodation_supplement_is_beneficiary", 2027)[0]) is True
    )
    assert sim.calculate("accommodation_supplement", 2027)[0] > 0.0


def test_sps_pre_2022_taxable_income_raises():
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
    with pytest.raises(ValueError, match="1 April 2022"):
        sim.calculate("taxable_income", 2022)
