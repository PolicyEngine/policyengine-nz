"""The policyengine-core behaviour that the model relies on.

pyproject.toml requires policyengine-core 3.38.0 or later. Each test below
fails on Core 3.20.0, the version the lock pinned before.
"""

import numpy as np
import pytest
from policyengine_core.experimental import MemoryConfig
from policyengine_core.simulations import Simulation
from policyengine_core.warnings import MemoryConfigWarning

from policyengine_nz import NewZealandTaxBenefitSystem


@pytest.fixture(scope="module")
def system():
    return NewZealandTaxBenefitSystem()


def _earner(system, period="2022", wages=50_000):
    situation = {
        "people": {"earner": {"age": {period: 40}}},
        "households": {"household": {"members": ["earner"]}},
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    if wages is not None:
        simulation.set_input("employment_income", period, np.array([wages]))
    return simulation


def test_an_input_for_a_year_from_april_leaves_other_periods_working(system):
    # Core 3.20.0 split each storage key at every colon, so with wages stored
    # only for year:2025-04, a calculation for 2022, which finds no wages
    # stored for that year, raised. Core 3.30.3 parses the whole key.
    simulation = _earner(system, wages=None)
    simulation.set_input("employment_income", "year:2025-04", np.array([10_000]))
    assert simulation.calculate("income_tax", "2022").tolist() == [0]
    assert simulation.calculate("employment_income", "year:2025-04").tolist() == [
        10_000
    ]


def test_a_situation_dict_accepts_a_year_from_april(system):
    situation = {
        "people": {
            "earner": {
                "age": {"2022": 40},
                "employment_income": {"2022": 50_000, "year:2025-04": 10_000},
            }
        },
        "households": {"household": {"members": ["earner"]}},
    }
    simulation = Simulation(tax_benefit_system=system, situation=situation)
    assert simulation.calculate("income_tax", "2022").tolist() == [8_020]


def test_a_branch_made_after_a_calculation_reads_its_own_input(system):
    # In Core 3.20.0, a branch made after its parent calculated kept the
    # parent's results after a new input. Core 3.33.0 drops the values that
    # depend on an input the branch replaces. On $60,000 in 2026-27, tax is
    # 1,638 + 4,830.50 + 3,752 = $10,220.50.
    parent = _earner(system, "2027")
    assert parent.calculate("income_tax", "2027").tolist() == [7_658]
    branch = parent.get_branch("raise")
    branch.set_input("employment_income", "2027", np.array([60_000]))
    assert branch.calculate("taxable_income", "2027").tolist() == [60_000]
    assert branch.calculate("income_tax", "2027").tolist() == [10_220.5]
    assert parent.calculate("income_tax", "2027").tolist() == [7_658]


def test_a_value_kept_on_disk_gives_the_same_tax(system):
    # Under a memory limit, Core keeps an input on disk. Core 3.20.0 recursed
    # without end on a value stored only on disk.
    simulation = _earner(system, wages=None)
    with pytest.warns(MemoryConfigWarning):
        simulation.memory_config = MemoryConfig(0.0, priority_variables=["age"])
    simulation.set_input("employment_income", "2022", np.array([50_000]))
    holder = simulation.get_holder("employment_income")
    assert holder._disk_storage is not None
    assert simulation.calculate("income_tax", "2022").tolist() == [8_020]


def test_core_refuses_a_nan_input(system):
    # From Core 3.26.6. NaN reaches the formulas only from a calculation, and
    # tests store it with tests/calculated.py.
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="contains NaN"):
        simulation.set_input("employment_income", "2022", np.array([np.nan]))


def test_core_refuses_a_year_that_starts_mid_month(system):
    # From Core 3.30.3. A year must start on the first day of a month.
    simulation = _earner(system, wages=None)
    with pytest.raises(ValueError, match="anchored mid-month"):
        simulation.set_input("receiving_nz_super", "year:2025-03-31", np.array([True]))
