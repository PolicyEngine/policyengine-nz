"""Tests for the Minimum Family Tax Credit (ITA subpart ME and s MA 7)."""

import numpy as np
import pytest
from policyengine_core.reforms import Reform
from policyengine_core.simulations import Simulation
from policyengine_core.variables import Variable

from policyengine_nz import NewZealandTaxBenefitSystem


def _sim(situation, system=None):
    return Simulation(
        tax_benefit_system=system or NewZealandTaxBenefitSystem(),
        situation=situation,
    )


@pytest.mark.parametrize(
    ("date_str", "expected"),
    [
        ("2021-04-01", 30_576),
        ("2021-06-30", 30_576),
        ("2021-07-01", 31_096),
        ("2022-03-31", 31_096),
        ("2022-04-01", 32_864),
        ("2023-03-31", 32_864),
        ("2023-04-01", 34_216),
        ("2024-03-31", 34_216),
        ("2024-04-01", 35_204),
        ("2024-07-30", 35_204),
        ("2024-07-31", 35_316),
        ("2026-03-31", 35_316),
        ("2026-04-01", 36_604),
        ("2027-03-31", 36_604),
        ("2027-04-01", 37_411),
    ],
)
def test_mftc_prescribed_amount_dates_and_day_before(date_str, expected):
    system = NewZealandTaxBenefitSystem()
    val = system.parameters(
        date_str
    ).gov.ird.working_for_families.minimum_family_tax_credit.prescribed_amount
    assert float(val) == pytest.approx(expected, abs=1e-6)


def test_mftc_defaults_to_work_hours_per_week_and_includes_nz_super():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 66},
                    "receiving_nz_super": {"2027": True},
                    "living_alone": {"2027": False},
                    "employment_income": {"2027": 5_000},
                    "work_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 12}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                }
            },
        }
    )
    nzs = float(sim.calculate("nz_superannuation", 2027)[0])
    assert nzs > 0
    gross = 5_000.0 + nzs
    tax = float(
        NewZealandTaxBenefitSystem()
        .parameters(2027)
        .gov.ird.income_tax.schedule.calc(np.array([gross]))[0]
    )
    expected_net = gross - tax
    expected_mftc = max(36_604.0 - expected_net, 0.0)
    assert sim.calculate("mftc_net_family_scheme_income", 2027)[0] == pytest.approx(
        expected_net, abs=0.05
    )
    assert sim.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        expected_mftc, abs=0.05
    )


def test_mftc_jobseeker_paid_bars_but_nil_rate_does_not():
    sim_paid = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_paid.calculate("jobseeker_support", 2027)[0] > 0
    assert sim_paid.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    sim_nil = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                    "receiving_jobseeker_support": {"2027": True},
                },
                "child": {"age": {"2027": 10}},
            },
            "benefit_units": {
                "bu": {
                    "adults": ["parent"],
                    "children": ["child"],
                    "jobseeker_weekly_assessable_income": {"2027": 1_000},
                }
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_nil.calculate("jobseeker_support", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert sim_nil.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )


def test_mftc_multi_family_vectorized_and_column_shaped_inputs():
    sim = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                },
                "c1": {"age": {"2027": 10}},
                "p2": {
                    "age": {"2027": 35},
                    "employment_income": {"2027": 28_000},
                },
                "c2": {"age": {"2027": 8}},
            },
            "families": {
                "f1": {"parents": ["p1"], "children": ["c1"]},
                "f2": {"parents": ["p2"], "children": ["c2"]},
            },
        }
    )
    sim.set_input(
        "mftc_paye_hours_per_week", 2027, np.array([[20.0], [0.0], [19.0], [0.0]])
    )
    vals = sim.calculate("minimum_family_tax_credit", 2027)
    assert vals.shape == (2,)
    assert vals[0] == pytest.approx(12_412.0, abs=0.01)
    assert vals[1] == pytest.approx(0.0, abs=1e-6)


def test_mftc_branch_override_and_reform_on_net_family_scheme_income():
    parent = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert parent.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )
    branch = parent.get_branch("override_net_fsi")
    branch.set_input("mftc_net_family_scheme_income", 2027, np.array([36_603.0]))
    assert branch.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        1.0, abs=1e-4
    )
    assert parent.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )

    class CapNetFSI(Reform):
        def apply(self):
            class mftc_net_family_scheme_income(Variable):
                def formula(family, period, parameters):
                    return np.full(family.count, 35_000.0)

            self.update_variable(mftc_net_family_scheme_income)

    sim_ref = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        },
        system=CapNetFSI(NewZealandTaxBenefitSystem()),
    )
    assert sim_ref.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        1_604.0, abs=0.01
    )


def test_mftc_excludes_parent_from_ietc_even_when_other_wff_zeroed():
    sim = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "family_tax_credit": {"2027": 0},
                    "in_work_tax_credit": {"2027": 0},
                    "best_start": {"2027": 0},
                }
            },
        }
    )
    assert sim.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )
    assert sim.calculate("independent_earner_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )


def test_mftc_rejects_invalid_periods_and_week_bounds():
    sim_2022 = _sim(
        {
            "people": {
                "p": {"age": {"2022": 32}, "mftc_paye_hours_per_week": {"2022": 20}},
                "c": {"age": {"2022": 5}},
            },
            "families": {"f": {"parents": ["p"], "children": ["c"]}},
        }
    )
    with pytest.raises(ValueError, match="2022-23 tax year"):
        sim_2022.calculate("minimum_family_tax_credit", 2022)

    sim_bad_weeks = _sim(
        {
            "people": {
                "p": {"age": {"2027": 32}, "mftc_full_time_weeks": {"2027": 53}},
                "c": {"age": {"2027": 5}},
            },
            "families": {"f": {"parents": ["p"], "children": ["c"]}},
        }
    )
    with pytest.raises(ValueError, match="must lie between 0 and 52"):
        sim_bad_weeks.calculate("minimum_family_tax_credit", 2027)

    sim_frac = _sim(
        {
            "people": {
                "p": {"age": {"2027": 32}, "mftc_paye_hours_per_week": {"2027": 20}},
                "c": {"age": {"2027": 5}},
            },
            "families": {
                "f": {
                    "parents": ["p"],
                    "children": ["c"],
                    "mftc_entitlement_weeks": {"2027": 26.5},
                }
            },
        }
    )
    with pytest.raises(ValueError, match="must be whole numbers"):
        sim_frac.calculate("minimum_family_tax_credit", 2027)


def test_mftc_non_overlapping_work_and_care_and_age_18_flag():
    # Works Apr 1 - Sep 29 (26 weeks), child born Oct 1 -> zero overlapping weeks.
    sim_no_overlap = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 13_500},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "baby": {"child_birth_date": {"ETERNITY": "2026-10-01"}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["baby"],
                    "mftc_work_first_day": {"2027": "2026-04-01"},
                    "mftc_work_last_day": {"2027": "2026-09-29"},
                }
            },
        }
    )
    assert sim_no_overlap.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(0.0, abs=1e-6)

    # 18-year-old with wff_qualifying_18_year_old=False cannot bypass eligibility
    # via explicit mftc_entitlement_weeks=26 (born May 1 -> only 30 days = 4 weeks).
    sim_unqual_18 = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 45},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {
                    "child_birth_date": {"ETERNITY": "2008-05-01"},
                    "wff_qualifying_18_year_old": {"2027": False},
                },
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "mftc_entitlement_weeks": {"2027": 26},
                }
            },
        }
    )
    assert sim_unqual_18.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(12_412.0 * 4.0 / 52.0, abs=0.01)


def test_mftc_work_hours_fallback_requires_wages_and_partnered_requires_30_hours():
    sim_se = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "self_employment_income": {"2027": 28_000},
                    "work_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_se.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    sim_lone_partnered = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "has_partner": {"2027": True},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_lone_partnered.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(0.0, abs=1e-6)


def test_mftc_part_year_annualisation_attributes_non_wage_income_by_days():
    # Derived part-year attribution from annual employment_income ($27,000 ->
    # $13,500 over 26/52 weeks) + annual investment_income ($10,000 ->
    # 182/365 = $4,986.30 under s MB 1(1)(c)): adjusted = $36,972.60;
    # tax = $5,378.21; net = $31,594.40; MFTC = $2,504.80.
    sim_derived = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 27_000},
                    "investment_income": {"2027": 10_000},
                    "mftc_full_time_weeks": {"2027": 26},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_derived.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        2_504.80, abs=0.05
    )

    # Explicit mftc_full_time_weeks_income ($18,486.30) is total attributable
    # income for the full-time weeks and must NOT double-count investment_income.
    sim_explicit = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "mftc_full_time_weeks_income": {"2027": 18_486.30},
                    "investment_income": {"2027": 10_000},
                    "mftc_full_time_weeks": {"2027": 26},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_explicit.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(2_504.80, abs=0.05)

    # Annual $28,000 wages earned evenly across 52 weeks with 26 qualifying weeks:
    # attributes $14,000 to the 26 weeks -> annualises to $28,000 -> MFTC $6,206.
    sim_even = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_full_time_weeks": {"2027": 26},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_even.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        6_206.0, abs=0.01
    )

    # Child passive income ($10,500) adds $10,000 over the $500 s MB 11 exemption
    # to the sole principal caregiver's adjusted income ($28,000 + $10,000 = $38,000;
    # tax $5,558; net $32,442; MFTC = $36,604 - $32,442 = $4,162).
    sim_child_inv = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child": {
                    "age": {"2027": 10},
                    "investment_income": {"2027": 10_500},
                },
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_child_inv.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(4_162.0, abs=0.01)

    # Two principal caregivers divide s MB 11 child passive income ($10,000 excess)
    # equally ($5,000 each) regardless of adult order in people:
    # earner ($20k + $5k = $25k, tax $3,283, net $21,717) + partner ($5k, tax $525,
    # net $4,475) -> family net $26,192 -> MFTC $36,604 - $26,192 = $10,412.
    sim_couple_ab = _sim(
        {
            "people": {
                "a": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 20_000},
                    "mftc_paye_hours_per_week": {"2027": 30},
                },
                "b": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 0},
                    "mftc_paye_hours_per_week": {"2027": 0},
                },
                "child": {
                    "age": {"2027": 10},
                    "investment_income": {"2027": 10_500},
                },
            },
            "families": {"f": {"parents": ["a", "b"], "children": ["child"]}},
        }
    )
    sim_couple_ba = _sim(
        {
            "people": {
                "b": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 0},
                    "mftc_paye_hours_per_week": {"2027": 0},
                },
                "a": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 20_000},
                    "mftc_paye_hours_per_week": {"2027": 30},
                },
                "child": {
                    "age": {"2027": 10},
                    "investment_income": {"2027": 10_500},
                },
            },
            "families": {"f": {"parents": ["b", "a"], "children": ["child"]}},
        }
    )
    mftc_ab = sim_couple_ab.calculate("minimum_family_tax_credit", 2027)[0]
    mftc_ba = sim_couple_ba.calculate("minimum_family_tax_credit", 2027)[0]
    assert mftc_ab == pytest.approx(10_412.0, abs=0.01)
    assert mftc_ba == pytest.approx(mftc_ab, abs=1e-6)

    # Sole principal caregiver marked via mftc_is_principal_caregiver receives
    # 100% of s MB 11 child passive income excess regardless of adult order:
    # - Earner is sole principal caregiver -> $10,762 in both [a, b] and [b, a].
    # - Partner is sole principal caregiver -> $10,062 in both [a, b] and [b, a].
    for earner_is_principal, expected in [(True, 10_762.0), (False, 10_062.0)]:
        a_spec = {
            "age": {"2027": 32},
            "employment_income": {"2027": 20_000},
            "mftc_paye_hours_per_week": {"2027": 30},
            "mftc_is_principal_caregiver": {"2027": earner_is_principal},
        }
        b_spec = {
            "age": {"2027": 32},
            "employment_income": {"2027": 0},
            "mftc_paye_hours_per_week": {"2027": 0},
            "mftc_is_principal_caregiver": {"2027": not earner_is_principal},
        }
        child_spec = {"age": {"2027": 10}, "investment_income": {"2027": 10_500}}
        sim_1 = _sim(
            {
                "people": {"a": a_spec, "b": b_spec, "child": child_spec},
                "families": {"f": {"parents": ["a", "b"], "children": ["child"]}},
            }
        )
        sim_2 = _sim(
            {
                "people": {"b": b_spec, "a": a_spec, "child": child_spec},
                "families": {"f": {"parents": ["b", "a"], "children": ["child"]}},
            }
        )
        assert sim_1.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
            expected, abs=0.01
        )
        assert sim_2.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
            expected, abs=0.01
        )


def test_mftc_mixed_paye_self_employment_separate_care_periods_and_family_weeks():
    # Mixed PAYE + self-employment with generic work_hours_per_week=20 must not
    # treat self-employed hours as PAYE hours.
    sim_mixed = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 1_000},
                    "self_employment_income": {"2027": 25_000},
                    "work_hours_per_week": {"2027": 20},
                },
                "child": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["parent"], "children": ["child"]}},
        }
    )
    assert sim_mixed.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    # Separate statutory entitlement periods: child1 leaves after 3 April (3 days)
    # and child2 enters on 4 April (4 days) -> 0 whole weeks across April 1-7.
    sim_split_care = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2027": 32},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "child1": {
                    "age": {"2027": 10},
                    "wff_child_last_day": {"2027": "2026-04-03"},
                },
                "child2": {
                    "child_birth_date": {"ETERNITY": "2026-04-04"},
                },
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child1", "child2"],
                    "mftc_work_first_day": {"2027": "2026-04-01"},
                    "mftc_work_last_day": {"2027": "2026-04-07"},
                    "mftc_net_family_scheme_income": {"2027": 20_000},
                }
            },
        }
    )
    assert sim_split_care.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx(0.0, abs=1e-6)

    # Family-level mftc_relationship_full_time_weeks=26 with matching work dates
    # agrees with person-level mftc_full_time_weeks=26.
    sim_fam_weeks = _sim(
        {
            "people": {
                "parent": {"age": {"2027": 32}},
                "child": {"age": {"2027": 10}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "mftc_relationship_full_time_weeks": {"2027": 26},
                    "mftc_work_first_day": {"2027": "2026-04-01"},
                    "mftc_work_last_day": {"2027": "2026-09-29"},
                    "mftc_net_family_scheme_income": {"2027": 23_367},
                }
            },
        }
    )
    assert sim_fam_weeks.calculate("minimum_family_tax_credit", 2027)[
        0
    ] == pytest.approx((36_604.0 - 23_367.0) * 26.0 / 52.0, abs=0.01)


def test_mftc_2024_25_split_year_weekly_prescribed_amount():
    # 17 whole weeks on/before 30 July 2024 use $35,204 -> at $35,250 net FSI, pays $0.
    sim_early = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2025": 32},
                    "mftc_paye_hours_per_week": {"2025": 20},
                },
                "child": {"age": {"2025": 10}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "mftc_work_first_day": {"2025": "2024-04-01"},
                    "mftc_work_last_day": {"2025": "2024-07-30"},
                    "mftc_net_family_scheme_income": {"2025": 35_250},
                }
            },
        }
    )
    assert sim_early.calculate("minimum_family_tax_credit", 2025)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    # 34 whole weeks from 31 July 2024 to 31 March 2025 use $35,316 -> ($35,316 - $35,250) * 34/52.
    sim_late = _sim(
        {
            "people": {
                "parent": {
                    "age": {"2025": 32},
                    "mftc_paye_hours_per_week": {"2025": 20},
                },
                "child": {"age": {"2025": 10}},
            },
            "families": {
                "f": {
                    "parents": ["parent"],
                    "children": ["child"],
                    "mftc_work_first_day": {"2025": "2024-07-31"},
                    "mftc_work_last_day": {"2025": "2025-03-31"},
                    "mftc_net_family_scheme_income": {"2025": 35_250},
                }
            },
        }
    )
    assert sim_late.calculate("minimum_family_tax_credit", 2025)[0] == pytest.approx(
        (35_316.0 - 35_250.0) * 34.0 / 52.0, abs=0.01
    )


def test_mftc_veterans_payment_bars_couple_and_branch_jobseeker_invalidates():
    sim_vet = _sim(
        {
            "people": {
                "p1": {
                    "age": {"2027": 34},
                    "employment_income": {"2027": 17_000},
                    "mftc_paye_hours_per_week": {"2027": 16},
                    "wff_veterans_payment": {"2027": True},
                },
                "p2": {
                    "age": {"2027": 33},
                    "employment_income": {"2027": 14_000},
                    "mftc_paye_hours_per_week": {"2027": 14},
                },
                "child": {"age": {"2027": 8}},
            },
            "families": {"f": {"parents": ["p1", "p2"], "children": ["child"]}},
        }
    )
    assert sim_vet.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )

    parent = _sim(
        {
            "people": {
                "p": {
                    "age": {"2027": 32},
                    "employment_income": {"2027": 28_000},
                    "mftc_paye_hours_per_week": {"2027": 20},
                },
                "c": {"age": {"2027": 10}},
            },
            "families": {"f": {"parents": ["p"], "children": ["c"]}},
        }
    )
    assert parent.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )
    branch = parent.get_branch("add_js")
    branch.set_input("jobseeker_support", 2027, np.array([10_000.0, 0.0]))
    assert branch.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        0.0, abs=1e-6
    )
    assert parent.calculate("minimum_family_tax_credit", 2027)[0] == pytest.approx(
        12_412.0, abs=0.01
    )
