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
        ("2027-01-01", 36_604),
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
    sim_2021 = _sim(
        {
            "people": {
                "p": {"age": {"2021": 32}, "mftc_paye_hours_per_week": {"2021": 20}},
                "c": {"age": {"2021": 5}},
            },
            "families": {"f": {"parents": ["p"], "children": ["c"]}},
        }
    )
    with pytest.raises(ValueError, match="2021-22 tax year"):
        sim_2021.calculate("minimum_family_tax_credit", 2021)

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
