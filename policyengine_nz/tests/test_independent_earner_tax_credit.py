"""Tests for the Independent Earner Tax Credit (s LC 13, ss LC 14-15, s LA 2)."""

import pytest
from policyengine_core.simulations import Simulation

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


def test_ietc_split_year_2025_exact_and_day_overrides():
    sim_45 = _sim({"people": {"p": {"employment_income": {"2025": 45_000}}}})
    assert sim_45.calculate("independent_earner_tax_credit", 2025)[0] == pytest.approx(
        390.0 * 121.0 / 365.0 + 520.0 * 244.0 / 365.0, abs=1e-4
    )

    sim_50 = _sim({"people": {"p": {"employment_income": {"2025": 50_000}}}})
    assert sim_50.calculate("independent_earner_tax_credit", 2025)[0] == pytest.approx(
        520.0 * 244.0 / 365.0, abs=1e-4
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


def test_ietc_before_modeled_start_raises():
    sim = _sim({"people": {"p": {"employment_income": {"2021": 30_000}}}})
    with pytest.raises(ValueError, match="2021-22 tax year"):
        sim.calculate("independent_earner_tax_credit", 2021)


def test_ietc_out_of_range_months_or_days_raise():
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
