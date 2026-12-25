"""Tests for Donation Tax Credit and Payroll Donation Credit (ITA 2007 Subpart LD)."""

import numpy as np
import pytest
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation, tbs=None):
    return Simulation(
        tax_benefit_system=tbs or NewZealandTaxBenefitSystem(),
        situation=situation,
    )


def test_donation_tax_credit_core_rules_and_2027_cap():
    # Pre-1 April 2027 (2026-27 tax year = bare 2027 or year:2026-04):
    # no $100,000 ceiling — capped only by taxable income.
    for period in (2027, "year:2026-04"):
        sim = _sim(
            {
                "people": {
                    # Standard gift: $300 -> $100 exact
                    "standard": {
                        "age": {period: 35},
                        "employment_income": {period: 60_000},
                        "charitable_donations": {period: 300},
                    },
                    # Below $5 minimum ($4.99) -> $0
                    "below_min": {
                        "age": {period: 35},
                        "employment_income": {period: 60_000},
                        "charitable_donations": {period: 4.99},
                    },
                    # Exactly $5.00 minimum -> $5 / 3
                    "at_min": {
                        "age": {period: 35},
                        "employment_income": {period: 60_000},
                        "charitable_donations": {period: 5.0},
                    },
                    # Capped at taxable income ($1,200 < $3,000 gifts) -> $400
                    "capped_by_income": {
                        "age": {period: 35},
                        "employment_income": {period: 1_200},
                        "charitable_donations": {period: 3_000},
                    },
                    # Zero/negative taxable income -> $0
                    "zero_income": {
                        "age": {period: 35},
                        "self_employment_income": {period: -5_000},
                        "charitable_donations": {period: 3_000},
                    },
                    # Large gift above $100k is NOT capped prior to 1 April 2027:
                    # $150,000 gift on $300,000 taxable income -> $50,000 credit.
                    "large_pre_cap": {
                        "age": {period: 45},
                        "employment_income": {period: 300_000},
                        "charitable_donations": {period: 150_000},
                    },
                    # Absentee excluded under s LD 2(a) -> $0
                    "absentee": {
                        "age": {period: 35},
                        "employment_income": {period: 60_000},
                        "charitable_donations": {period: 3_000},
                        "donation_tax_credit_is_absentee": {period: True},
                    },
                }
            }
        )
        qual = sim.calculate("donation_tax_credit_qualifying_donations", period)
        cred = sim.calculate("donation_tax_credit", period)
        assert qual == pytest.approx(
            [300.0, 0.0, 5.0, 1_200.0, 0.0, 150_000.0, 0.0], abs=0.01
        )
        assert cred == pytest.approx(
            [100.0, 0.0, 5.0 / 3.0, 400.0, 0.0, 50_000.0, 0.0], abs=0.01
        )

    # From 1 April 2027 (2027-28 tax year = bare 2028 or year:2027-04):
    # Taxation (Budget Measures) Act 2026 (2026 No 25), s 6 caps qualifying gifts
    # at min($100,000, taxable_income) -> max credit $33,333.33.
    for period in (2028, "year:2027-04"):
        sim = _sim(
            {
                "people": {
                    "capped_at_100k": {
                        "age": {period: 45},
                        "employment_income": {period: 300_000},
                        "charitable_donations": {period: 150_000},
                    },
                    "income_below_100k": {
                        "age": {period: 45},
                        "employment_income": {period: 45_000},
                        "charitable_donations": {period: 150_000},
                    },
                    "under_100k": {
                        "age": {period: 45},
                        "employment_income": {period: 300_000},
                        "charitable_donations": {period: 99_999},
                    },
                }
            }
        )
        qual = sim.calculate("donation_tax_credit_qualifying_donations", period)
        cred = sim.calculate("donation_tax_credit", period)
        assert qual == pytest.approx([100_000.0, 45_000.0, 99_999.0], abs=0.01)
        assert cred == pytest.approx([100_000.0 / 3.0, 15_000.0, 33_333.0], abs=0.01)


def test_payroll_donation_credit_and_combined_totals():
    # ITA 2007 ss LD 4-LD 8: 33 1/3% of payroll donations, no $5 minimum,
    # non-refundable cap at tax on pay or the supplied annual limit.
    sim = _sim(
        {
            "people": {
                # $3 payroll gift (below s LD 3's $5 min, still qualifies under s LD 4)
                "small_payroll": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 50_000},
                    "payroll_donations": {"2027": 3.0},
                },
                # Capped by tax on pay: $10,000 income -> $1,050 tax;
                # $6,000 payroll donation -> raw $2,000 capped at $1,050.
                "capped_by_pay_tax": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 10_000},
                    "payroll_donations": {"2027": 6_000},
                },
                # Explicit annual credit limit ($250 < $1,000 raw credit)
                "explicit_tax_cap": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 80_000},
                    "payroll_donations": {"2027": 3_000},
                    "payroll_donation_credit_limit": {"2027": 250},
                },
                # Explicit $0 annual credit limit -> $0 credit
                "explicit_zero_cap": {
                    "age": {"2027": 30},
                    "employment_income": {"2027": 80_000},
                    "payroll_donations": {"2027": 3_000},
                    "payroll_donation_credit_limit": {"2027": 0},
                },
                # Combined charitable + payroll donations (separate gifts)
                "both_programs": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 90_000},
                    "charitable_donations": {"2027": 600},
                    "payroll_donations": {"2027": 900},
                },
                # Absentee can still get payroll credit on NZ PAYE pay (s LD 4),
                # while s LD 1 charitable credit is $0 (s LD 2(a)).
                "absentee_payroll": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 50_000},
                    "charitable_donations": {"2027": 600},
                    "payroll_donations": {"2027": 900},
                    "donation_tax_credit_is_absentee": {"2027": True},
                },
            }
        }
    )
    dtc = sim.calculate("donation_tax_credit", 2027)
    pdc = sim.calculate("payroll_donation_credit", 2027)
    tot = sim.calculate("total_donation_tax_credits", 2027)
    assert dtc == pytest.approx([0.0, 0.0, 0.0, 0.0, 200.0, 0.0], abs=0.01)
    assert pdc == pytest.approx([1.0, 1_050.0, 250.0, 0.0, 300.0, 300.0], abs=0.01)
    assert tot == pytest.approx([1.0, 1_050.0, 250.0, 0.0, 500.0, 300.0], abs=0.01)


def test_donation_tax_credit_period_isolation_branch_and_reform():
    # Donations in 2026 must NOT silently carry over to 2027.
    sim = _sim(
        {
            "people": {
                "donor": {
                    "age": {"2026": 35, "2027": 36},
                    "employment_income": {"2026": 60_000, "2027": 60_000},
                    "charitable_donations": {"2026": 3_000},
                    "payroll_donations": {"2026": 900},
                    "donation_tax_credit_is_absentee": {"2026": True},
                }
            }
        }
    )
    assert sim.calculate("donation_tax_credit", 2026)[0] == pytest.approx(0.0)
    assert sim.calculate("payroll_donation_credit", 2026)[0] == pytest.approx(300.0)
    assert sim.calculate("donation_tax_credit", 2027)[0] == pytest.approx(0.0)
    assert sim.calculate("payroll_donation_credit", 2027)[0] == pytest.approx(0.0)

    # Warm-branch set_input invalidates cached credits properly.
    sim2 = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 60_000},
                    "charitable_donations": {"2027": 300},
                    "payroll_donations": {"2027": 300},
                }
            }
        }
    )
    assert sim2.calculate("total_donation_tax_credits", 2027)[0] == pytest.approx(200.0)
    branch = sim2.get_branch("updated")
    branch.set_input("charitable_donations", 2027, np.array([900.0]))
    branch.set_input("payroll_donation_credit_limit", 2027, np.array([40.0]))
    assert branch.calculate("donation_tax_credit", 2027)[0] == pytest.approx(300.0)
    assert branch.calculate("payroll_donation_credit", 2027)[0] == pytest.approx(40.0)
    assert branch.calculate("total_donation_tax_credits", 2027)[0] == pytest.approx(
        340.0
    )

    # Reform overrides credit_rate and max_qualifying_donations dynamically.
    reform = Reform.from_dict(
        {
            "gov.ird.income_tax.donation_tax_credit.credit_rate": {
                "2026-04-01.2030-03-31": 0.25
            },
            "gov.ird.income_tax.donation_tax_credit.max_qualifying_donations": {
                "2026-04-01.2030-03-31": 10_000
            },
        },
        country_id="nz",
    )
    reformed_sim = _sim(
        {
            "people": {
                "donor": {
                    "age": {"2027": 40},
                    "employment_income": {"2027": 100_000},
                    "charitable_donations": {"2027": 20_000},
                }
            }
        },
        tbs=reform(NewZealandTaxBenefitSystem()),
    )
    assert reformed_sim.calculate("donation_tax_credit", 2027)[0] == pytest.approx(
        2_500.0
    )


def test_donation_tax_credit_validation_and_mixed_batch_isolation():
    # Invalid tax-year periods raise ValueError.
    for bad_period in (2021, "year:2020-04", "year:2026-07"):
        sim = _sim(
            {
                "people": {
                    "p": {
                        "age": {bad_period: 30},
                        "charitable_donations": {bad_period: 300},
                    }
                }
            }
        )
        with pytest.raises(ValueError):
            sim.calculate("donation_tax_credit", bad_period)

    # Negative or non-finite donation inputs raise ValueError.
    for var, bad_val in [
        ("charitable_donations", -1.0),
        ("charitable_donations", float("inf")),
        ("charitable_donations", float("-inf")),
        ("payroll_donations", -1.0),
        ("payroll_donations", float("inf")),
        ("payroll_donation_credit_limit", -2.0),
        ("payroll_donation_credit_limit", float("inf")),
    ]:
        sim = _sim(
            {
                "people": {
                    "p": {
                        "age": {"2027": 30},
                        "employment_income": {"2027": 50_000},
                        var: {"2027": bad_val},
                    }
                }
            }
        )
        target = (
            "donation_tax_credit"
            if var == "charitable_donations"
            else "payroll_donation_credit"
        )
        with pytest.raises(ValueError, match=var):
            sim.calculate(target, 2027)

    # Mixed batch isolation: an unrelated person with +inf taxable_income
    # does not break a valid donor, and a claimant with -inf taxable_income gets $0.
    sim_mixed = _sim(
        {
            "people": {
                "valid_donor": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": 50_000},
                    "charitable_donations": {"2027": 300},
                    "payroll_donations": {"2027": 300},
                    "payroll_donation_credit_limit": {"2027": 500},
                },
                "unrelated_pos_inf": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": float("inf")},
                    "charitable_donations": {"2027": 0},
                    "payroll_donations": {"2027": 0},
                },
                "neg_inf_donor": {
                    "age": {"2027": 35},
                    "taxable_income": {"2027": float("-inf")},
                    "charitable_donations": {"2027": 300},
                },
            }
        }
    )
    assert sim_mixed.calculate("donation_tax_credit", 2027) == pytest.approx(
        [100.0, 0.0, 0.0], abs=0.01
    )
    assert sim_mixed.calculate("payroll_donation_credit", 2027) == pytest.approx(
        [100.0, 0.0, 0.0], abs=0.01
    )


def _donors(period, **people):
    return _sim(
        {
            "people": {
                name: {
                    key: {period: value} for key, value in {"age": 35, **data}.items()
                }
                for name, data in people.items()
            }
        }
    )


@pytest.mark.parametrize("period", [2027, "year:2026-04", 2028, "year:2027-04"])
def test_payroll_limit_uses_pay_alone(period):
    sim = _donors(
        period,
        investor=dict(
            employment_income=10_000, investment_income=100_000, payroll_donations=6_000
        ),
    )
    assert sim.calculate("payroll_donation_credit", period)[0] == pytest.approx(1_050)
    if isinstance(period, str):
        with pytest.raises(ValueError, match="Independent earner tax credit"):
            sim.calculate("income_tax_after_credits", period)
    else:
        assert sim.calculate("income_tax_after_credits", period)[0] == pytest.approx(
            25_127.50
        )


def test_unsupported_year_raises_independent_earner_error_first():
    # Neither credit covers this year. The independent earner credit is read
    # first, so its message is the one that the user sees.
    period = "year:2026-07"
    sim = _donors(period, donor=dict(employment_income=60_000, payroll_donations=300))
    with pytest.raises(ValueError, match="Independent earner tax credit"):
        sim.calculate("income_tax_after_credits", period)


def test_payroll_credit_excludes_other_income_and_losses():
    sim = _donors(
        2027,
        loss=dict(
            employment_income=10_000,
            self_employment_income=-9_000,
            payroll_donations=6_000,
        ),
        investor=dict(investment_income=100_000, payroll_donations=6_000),
        retiree=dict(
            age=70,
            receiving_nz_super=True,
            employment_income=10_000,
            payroll_donations=6_000,
        ),
    )
    assert sim.calculate("payroll_donation_credit", 2027) == pytest.approx(
        [1_050, 0, 1_050]
    )
    assert sim.calculate("income_tax_after_credits", 2027)[:2] == pytest.approx(
        [0, 22_877.50]
    )


@pytest.mark.parametrize(
    "pay, payroll, gifts, credit, tax",
    [
        (30_000, 12_000, 0, 4_000, 0),
        (30_000, 900, 0, 300, 3_338),
        (60_000, 0, 300, 0, 9_700.50),
    ],
)
def test_tax_after_nonrefundable_credits(pay, payroll, gifts, credit, tax):
    sim = _donors(
        2027,
        donor=dict(
            employment_income=pay, payroll_donations=payroll, charitable_donations=gifts
        ),
    )
    assert sim.calculate("independent_earner_tax_credit", 2027)[0] == 520
    assert sim.calculate("donation_tax_credit", 2027)[0] == gifts / 3
    assert sim.calculate("payroll_donation_credit", 2027)[0] == credit
    assert sim.calculate("income_tax_after_credits", 2027)[0] == tax


def test_payroll_limit_sums_pay_period_credits():
    sim = _donors(
        2027,
        donor=dict(
            employment_income=10_000,
            payroll_donations=300,
            payroll_donation_credit_limit=50,
        ),
    )
    assert sim.calculate("payroll_donation_credit", 2027)[0] == 50
    assert sim.calculate("income_tax_after_credits", 2027)[0] == 1_000


def test_payroll_pay_validation_only_for_estimates():
    sim = _donors(
        2027,
        investor=dict(
            employment_income=10_000, investment_income=100_000, payroll_donations=6_000
        ),
        unrelated=dict(employment_income=np.inf),
        capped=dict(
            employment_income=np.inf,
            payroll_donations=300,
            payroll_donation_credit_limit=50,
        ),
    )
    assert sim.calculate("payroll_donation_credit", 2027) == pytest.approx(
        [1_050, 0, 50]
    )
    for pay in (np.inf, -np.inf):
        sim = _donors(2027, donor=dict(employment_income=pay, payroll_donations=300))
        with pytest.raises(ValueError, match="employment_income"):
            sim.calculate("payroll_donation_credit", 2027)


def test_payroll_schedule_receives_nonnegative_pay(monkeypatch):
    # The ordinary scale itself clips negative bases, so check its input directly.
    from policyengine_core.taxscales.marginal_rate_tax_scale import MarginalRateTaxScale

    calc = MarginalRateTaxScale.calc

    def checked_calc(scale, base):
        assert base.tolist() == [0]
        return calc(scale, base)

    sim = _donors(2027, donor=dict(employment_income=-100, payroll_donations=300))
    monkeypatch.setattr(MarginalRateTaxScale, "calc", checked_calc)
    assert sim.calculate("payroll_donation_credit", 2027)[0] == 0


def test_shared_receipt_entered_per_partner():
    sim = _donors(
        2027,
        ethan=dict(taxable_income=1_000, charitable_donations=1_000),
        carly=dict(taxable_income=87_600, charitable_donations=500),
    )
    assert sim.calculate("donation_tax_credit", 2027) == pytest.approx(
        [333.33, 166.67], abs=0.01
    )
